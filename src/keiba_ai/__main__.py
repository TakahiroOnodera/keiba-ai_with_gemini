"""コマンドラインからKaggle取込・学習・バックテスト・HTML取込・合成オッズ配分・Webサーバーを実行する統合CLI。

サブコマンド:
- predict      : 出馬表 CSV / DB から定量EV + Harville連勝式確率 + Gemini 推論を実行
- train        : 過去レース確定結果から LightGBM モデルを時系列分割で学習・評価・保存
- backtest     : 確定結果に対して単勝期待値投資（定額 / ケリー基準・未知検証分割）の回収率を検証
- import-kaggle: Kaggle JRA 公開データを自動取得し、リーク防止過去走特徴量へ変換して高速登録
- import-html  : 保存済み出馬表 HTML または URL（レート制限付き）をパースして DuckDB へ取込
- dutching     : 複数買い目のオッズから合成オッズと100円単位の均等払戻配分を算出
- serve        : ローカル Web クオンツダッシュボードを起動
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from keiba_ai.alpha import parse_alpha_overrides, run_ablation_study
from keiba_ai.backtest.simulator import (
    DEFAULT_EXOTIC_BET_TYPES,
    BetSizingStrategy,
    run_backtest,
    run_exotic_backtest,
)
from keiba_ai.backtest.walk_forward import run_walk_forward_backtest
from keiba_ai.config import (
    PROJECT_ROOT,
    Settings,
    normalize_gemini_model,
    resolve_default_model_path,
)
from keiba_ai.data.crawler import (
    HistoricalJraCrawler,
    crawl_pedigrees_greedy,
    ingest_single_result_html,
)
from keiba_ai.data.feature_store import DuckDBFeatureStore
from keiba_ai.data.kaggle_importer import (
    backfill_kaggle_last3f_ranks_in_db,
    download_kaggle_jra_csv,
    prepare_kaggle_jra_dataset,
)
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import (
    RateLimitedHtmlFetcher,
    decode_race_html,
    parse_exotic_odds_html,
    parse_exotic_odds_spec,
    parse_live_day_race_items,
    parse_shutuba_html_file,
)
from keiba_ai.gemini.analyzer import GeminiRaceAnalyzer
from keiba_ai.ml.exotic import build_ticket_portfolio_sheet, compute_dutching_allocation
from keiba_ai.ml.place_ev import format_place_ev_report_table
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.ml.trainer import select_validation_races, train_and_evaluate_from_races
from keiba_ai.pipeline import (
    HybridKeibaPipeline,
    execute_live_race_pipeline,
    execute_place_ev_pipeline,
    run_place_ev_for_stored_race,
    scan_live_day_races,
    sync_intraday_prior_results,
)
from keiba_ai.review.engine import run_race_review
from keiba_ai.schemas import ScoreMode, Win5StrategyMode
from keiba_ai.web.server import DashboardApp, serve_dashboard
from keiba_ai.win5 import compare_win5_days, run_win5_simulation

_SUBCOMMANDS = {
    "predict",
    "train",
    "backtest",
    "backtest-exotic",
    "ablation",
    "walk-forward",
    "import-kaggle",
    "import-html",
    "import-result-html",
    "import-odds",
    "crawl-history",
    "crawl-pedigrees",
    "crawl-status",
    "live-races",
    "live-race",
    "place-ev",
    "scan-day",
    "sync-intraday",
    "win5",
    "ledger-record",
    "ledger-status",
    "review-race",
    "review-status",
    "enrich",
    "rebuild-features",
    "dutching",
    "feature-importance",
    "serve",
}


def _add_alpha_cli_args(target_parser: argparse.ArgumentParser) -> None:
    """市場ハック施策群の個別無効化・単体抽出テスト用オプションをサブパーサーへ追加する。"""
    target_parser.add_argument(
        "--disable-alpha",
        type=str,
        default="",
        help=(
            "無効化(廃止テスト)する市場ハック施策のカンマ区切り指定 "
            "(intraday_bias,crowd_shield,trouble_notes,odds_momentum,pace_exotics,selectivity_gate,all)"
        ),
    )
    target_parser.add_argument(
        "--only-alpha",
        type=str,
        default="",
        help="指定した市場ハック施策のみをONにして単体検証する（none 指定で全施策OFF）",
    )


def _add_sync_intraday_cli_args(target_parser: argparse.ArgumentParser) -> None:
    """推論前の当日先行確定R自動同期トグル (--sync-intraday) を追加する。"""
    target_parser.add_argument(
        "--sync-intraday",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="予想前に同日の未取込・確定済み先行R結果を自動取得し馬場バイアス・台帳を更新",
    )


def build_parser() -> argparse.ArgumentParser:
    """サブコマンド対応の CLI パーサーを構築する。"""
    parser = argparse.ArgumentParser(
        prog="keiba_ai",
        description="ハイブリッド競馬AI（Kaggle JRA 学習・Harville連勝式・Gemini 推論基盤）",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="使用する DuckDB ファイルパス（省略時は環境変数または data/keiba.duckdb）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # predict サブコマンド
    predict_parser = subparsers.add_parser(
        "predict",
        help="対象レースの定量EVスコアリング・連勝式理論確率および Gemini 買い目推論を実行する",
    )
    predict_parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_entries.csv",
        help="取り込む出馬表 CSV ファイルパス（--skip-ingest 指定時は既存 DB を参照）",
    )
    predict_parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="CSV 取込をスキップし、すでに DuckDB に登録済みのレースデータを推論する",
    )
    predict_parser.add_argument(
        "--race-id",
        type=str,
        default="202612270611",
        help="推論対象のレースID",
    )
    predict_parser.add_argument(
        "--model-file",
        type=Path,
        default=resolve_default_model_path(),
        help="学習済み LightGBM モデルファイルパス（未存在時はベースライン推論）",
    )
    predict_parser.add_argument(
        "--gemini-model",
        type=str,
        default=None,
        help="Interactions API モデルの上書き指定（例: gemini-4-carbon, gemini-3.5-flash-lite）",
    )
    predict_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Gemini API を呼び出さずローカル定量EV・連勝式理論確率計算のみを実行する",
    )
    predict_parser.add_argument(
        "--enrich",
        action="store_true",
        help="最小CSV取込・DuckDB過去走履歴による30特徴量の自動補完を実行してから推論する",
    )
    predict_parser.add_argument(
        "--score-mode",
        choices=["benter", "pure"],
        default="benter",
        help="勝率推論モード（benter: 市場オッズ統合 / pure: オッズ完全非参照・純粋ML単独）",
    )
    predict_parser.add_argument(
        "--no-feedback-ev",
        action="store_true",
        help="過去回顧シグナルによる定量勝率・EVへの微小補正をOFFにする（プロンプト注入のみ維持）",
    )
    _add_alpha_cli_args(predict_parser)

    # train サブコマンド
    train_parser = subparsers.add_parser(
        "train",
        help="確定着順データから LightGBM 二値分類モデルを時系列分割で学習・保存する",
    )
    train_parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_historical_results.csv",
        help="確定着順を含む過去レース CSV パス（--skip-ingest 指定時は既存 DB を使用）",
    )
    train_parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="CSV 取込をスキップし、すでに DuckDB に格納済みの確定レースで学習する",
    )
    train_parser.add_argument(
        "--model-out",
        type=Path,
        default=resolve_default_model_path(),
        help="学習済み LightGBM モデルの出力先パス",
    )
    train_parser.add_argument(
        "--rounds",
        type=int,
        default=100,
        help="LightGBM のブースティング反復回数",
    )
    train_parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.25,
        help="未知ホールドアウト検証に割り当てる後半レース比率（デフォルト 0.25）",
    )

    # backtest サブコマンド
    bt_parser = subparsers.add_parser(
        "backtest",
        help="確定着順データに対して期待値投資バックテスト（ROI・ドローダウン算出）を実行する",
    )
    bt_parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_historical_results.csv",
        help="バックテスト対象の過去レース CSV パス（--skip-ingest 指定時は既存 DB を使用）",
    )
    bt_parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="CSV 取込をスキップし、すでに DuckDB に格納済みの確定レースで検証する",
    )
    bt_parser.add_argument(
        "--model-file",
        type=Path,
        default=resolve_default_model_path(),
        help="使用する学習済み LightGBM モデルパス（未存在時はベースライン推論）",
    )
    bt_parser.add_argument(
        "--strategy",
        choices=["flat", "kelly"],
        default="kelly",
        help="資金配分戦略（flat: 定額 / kelly: フラクショナル・ケリー基準）",
    )
    bt_parser.add_argument(
        "--split",
        choices=["all", "val"],
        default="all",
        help="評価対象範囲（all: 全確定レース / val: 学習未使用の後半25%%未知検証レースのみ）",
    )
    bt_parser.add_argument(
        "--min-ev",
        type=float,
        default=None,
        help="投資対象とする最小期待値（未指定時は設定値 KEIBA_MIN_EXPECTED_VALUE）",
    )
    bt_parser.add_argument(
        "--score-mode",
        choices=["benter", "pure"],
        default="benter",
        help="勝率推論モード（benter: 市場オッズ統合 / pure: オッズ完全非参照・純粋ML単独）",
    )
    _add_alpha_cli_args(bt_parser)

    # backtest-exotic サブコマンド
    bte_parser = subparsers.add_parser(
        "backtest-exotic",
        help="確定払戻金データと Stern 補正連勝式確率を用いた複合馬券バックテストを実行する",
    )
    bte_parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_historical_results.csv",
        help="バックテスト対象の過去レース CSV パス（--skip-ingest 指定時は既存 DB を使用）",
    )
    bte_parser.add_argument(
        "--payouts-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_historical_payouts.csv",
        help="確定払戻金 CSV パス（--skip-ingest 指定時は既存 DB を使用）",
    )
    bte_parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="CSV 取込をスキップし、すでに DuckDB に格納済みの確定レース・払戻金で検証する",
    )
    bte_parser.add_argument(
        "--model-file",
        type=Path,
        default=resolve_default_model_path(),
        help="使用する学習済み LightGBM モデルパス",
    )
    bte_parser.add_argument(
        "--strategy",
        choices=["flat", "kelly"],
        default="kelly",
        help="資金配分戦略（flat: 定額 / kelly: フラクショナル・ケリー基準）",
    )
    bte_parser.add_argument(
        "--split",
        choices=["all", "val"],
        default="val",
        help="評価対象範囲（all: 全確定レース / val: 学習未使用の後半25%%未知検証レースのみ）",
    )
    bte_parser.add_argument(
        "--bet-types",
        type=str,
        default=",".join(DEFAULT_EXOTIC_BET_TYPES),
        help="カンマ区切りの対象券種（例: 単勝,複勝,ワイド,馬連,三連複）",
    )
    bte_parser.add_argument(
        "--min-ev",
        type=float,
        default=None,
        help="投資対象とする最小期待値（未指定時は設定値 KEIBA_MIN_EXPECTED_VALUE）",
    )
    bte_parser.add_argument(
        "--stern-gamma",
        type=float,
        default=None,
        help="Stern ガンマ減衰係数の上書き（省略時はモデル較正値、1.0 指定で Harville）",
    )
    bte_parser.add_argument(
        "--max-bets-per-race",
        type=int,
        default=2,
        help="1レースあたりの最大購入点数",
    )
    bte_parser.add_argument(
        "--score-mode",
        choices=["benter", "pure"],
        default="benter",
        help="勝率推論モード（benter: 市場オッズ統合 / pure: オッズ完全非参照・純粋ML単独）",
    )
    _add_alpha_cli_args(bte_parser)

    # ablation サブコマンド
    ab_parser = subparsers.add_parser(
        "ablation",
        help="市場ハック6施策の単体ON・全ON・Leave-One-Out比較を実行し、不要施策の廃止判定を行う",
    )
    ab_parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_historical_results.csv",
        help="対象過去レース CSV パス（--skip-ingest 指定時は既存 DB を使用）",
    )
    ab_parser.add_argument(
        "--payouts-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_historical_payouts.csv",
        help="確定払戻金 CSV パス（--skip-ingest 指定時は既存 DB を使用）",
    )
    ab_parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="CSV 取込をスキップし、すでに DuckDB に格納済みの確定レース・払戻金で検証する",
    )
    ab_parser.add_argument(
        "--model-file",
        type=Path,
        default=resolve_default_model_path(),
        help="使用する学習済み LightGBM モデルパス",
    )
    ab_parser.add_argument(
        "--split",
        choices=["all", "val"],
        default="val",
        help="評価対象範囲（all: 全確定レース / val: 未知検証レースのみ・デフォルト）",
    )
    ab_parser.add_argument(
        "--strategy",
        choices=["flat", "kelly"],
        default="flat",
        help="資金配分戦略（効果比較の分散を抑えるためデフォルト flat）",
    )
    ab_parser.add_argument(
        "--min-ev",
        type=float,
        default=None,
        help="基準最小期待値閾値（未指定時は設定値 KEIBA_MIN_EXPECTED_VALUE）",
    )
    ab_parser.add_argument(
        "--score-mode",
        choices=["benter", "pure"],
        default="benter",
        help="勝率推論モード（benter / pure）",
    )
    ab_parser.add_argument(
        "--no-loo",
        action="store_true",
        help="Leave-One-Out（1施策ずつの除外比較）を省略し単体ON比較のみ高速実行する",
    )

    # walk-forward サブコマンド
    wf_parser = subparsers.add_parser(
        "walk-forward",
        help="複数期間の Expanding-Window ウォークフォワード時系列バックテストを実行する",
    )
    wf_parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_historical_results.csv",
        help="対象過去レース CSV パス（--skip-ingest 指定時は既存 DB を使用）",
    )
    wf_parser.add_argument(
        "--payouts-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_historical_payouts.csv",
        help="確定払戻 CSV パス（--skip-ingest 指定時は既存 DB を使用）",
    )
    wf_parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="CSV 取込をスキップし、すでに DuckDB に格納済みの確定レース・払戻金で検証する",
    )
    wf_parser.add_argument(
        "--folds",
        type=int,
        default=4,
        help="検証期間の時系列分割ウィンドウ数 (2以上)",
    )
    wf_parser.add_argument(
        "--initial-train-ratio",
        type=float,
        default=0.40,
        help="初回Foldの初期学習ウィンドウ比率 (0.20〜0.85)",
    )
    wf_parser.add_argument(
        "--rounds",
        type=int,
        default=80,
        help="各Foldにおける LightGBM ブースティング反復回数",
    )
    wf_parser.add_argument(
        "--strategy",
        choices=["flat", "kelly"],
        default="kelly",
        help="資金配分戦略（flat / kelly）",
    )
    wf_parser.add_argument(
        "--min-ev",
        type=float,
        default=None,
        help="投資対象とする最小期待値",
    )
    wf_parser.add_argument(
        "--cache-out",
        type=Path,
        default=None,
        help="ダッシュボード高速描画用のウォークフォワード結果 JSON 保存先パス",
    )

    # import-kaggle サブコマンド
    kg_parser = subparsers.add_parser(
        "import-kaggle",
        help="Kaggle JRA 公開データを取得し、リーク防止特徴量を生成して DuckDB に一括登録する",
    )
    kg_parser.add_argument(
        "--raw-csv",
        type=Path,
        default=None,
        help="既存の生 JRA CSV パス（省略時は kagglehub で自動ダウンロード）",
    )
    kg_parser.add_argument(
        "--odds-csv",
        type=Path,
        default=None,
        help="確定払戻 odds CSV パス（省略時は生 CSV と同一フォルダから自動検出）",
    )
    kg_parser.add_argument(
        "--laptime-csv",
        type=Path,
        default=None,
        help="ラップタイム CSV パス（省略時は生 CSV と同一フォルダから自動検出）",
    )
    kg_parser.add_argument(
        "--corner-csv",
        type=Path,
        default=None,
        help="コーナー通過順隊列 CSV パス（省略時は生 CSV と同一フォルダから自動検出）",
    )
    kg_parser.add_argument(
        "--out-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "jra_kaggle_prepared.csv",
        help="変換後の正規化 CSV 保存先パス",
    )
    kg_parser.add_argument(
        "--out-payouts-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "jra_kaggle_payouts.csv",
        help="変換後の正規化済み確定払戻 CSV 保存先パス",
    )
    kg_parser.add_argument(
        "--lookback-date",
        type=str,
        default="2018-01-01",
        help="各馬の過去5走履歴を集計する参照開始日 (YYYY-MM-DD)",
    )
    kg_parser.add_argument(
        "--since-date",
        type=str,
        default="2020-01-01",
        help="学習・検証用に抽出する対象レース開始日 (YYYY-MM-DD)",
    )
    kg_parser.add_argument(
        "--max-races",
        type=int,
        default=2500,
        help="抽出する直近レースの上限数",
    )

    # import-html サブコマンド
    html_parser = subparsers.add_parser(
        "import-html",
        help="ローカル出馬表 HTML または公開 URL からレースデータを抽出して DuckDB に登録する",
    )
    source_group = html_parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--html",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_shutuba.html",
        help="取り込むローカル HTML ファイルパス",
    )
    source_group.add_argument(
        "--url",
        type=str,
        default=None,
        help="レート制限付きで取得する出馬表ページの URL",
    )
    html_parser.add_argument(
        "--race-id",
        type=str,
        default="202612280611",
        help="登録するレースID",
    )
    html_parser.add_argument(
        "--no-enrich",
        action="store_true",
        help="DuckDB 過去走 Feature Store による26特徴量の自動補完を無効化する",
    )

    # import-result-html サブコマンド
    res_html_parser = subparsers.add_parser(
        "import-result-html",
        help="確定済み結果 HTML（着順・タイム・上り・通過）を取込み履歴を更新する",
    )
    res_src_group = res_html_parser.add_mutually_exclusive_group()
    res_src_group.add_argument(
        "--html",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_race_result.html",
        help="取り込むローカル確定結果 HTML ファイルパス",
    )
    res_src_group.add_argument(
        "--url",
        type=str,
        default=None,
        help="レート制限付きで取得する確定レース結果ページの URL",
    )
    res_html_parser.add_argument(
        "--race-id",
        type=str,
        default="202602150511",
        help="登録する時系列正規化レースID（例: YYYYMMDD+場コード2桁+R番号2桁）",
    )

    # crawl-history サブコマンド
    crawl_parser = subparsers.add_parser(
        "crawl-history",
        help="2021年8月以降の JRA 過去全レース結果・払戻・ラップを再開対応で段階取得する",
    )
    crawl_parser.add_argument(
        "--start-date",
        type=str,
        default="2021-08-01",
        help="クロール開始日 (YYYY-MM-DD)",
    )
    crawl_parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="クロール終了日 (YYYY-MM-DD、省略時は本日)",
    )
    crawl_parser.add_argument(
        "--max-races",
        type=int,
        default=100,
        help="1回の実行で新規取得する最大レース数（0 以下で無制限連続実行）",
    )
    crawl_parser.add_argument(
        "--interval",
        type=float,
        default=2.5,
        help="HTTP リクエスト間の最小待機秒数（1.5秒以上）",
    )

    # crawl-status サブコマンド
    subparsers.add_parser(
        "crawl-status",
        help="DuckDB 内の年別確定レース数とクローラーのチェックポイント進捗を表示する",
    )

    # live-races サブコマンド
    lr_list_parser = subparsers.add_parser(
        "live-races",
        help="指定開催日の当日 JRA レース一覧（site_race_id・正規化ID・場名・R番号）を取得する",
    )
    lr_list_parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="開催日 (YYYY-MM-DD または YYYYMMDD、省略時は日本時間の本日)",
    )
    lr_list_parser.add_argument(
        "--interval",
        type=float,
        default=1.2,
        help="HTTP リクエスト最小間隔（1.0秒以上）",
    )

    # live-race サブコマンド
    live_parser = subparsers.add_parser(
        "live-race",
        help="当日 race_id/URL 1つで出馬表+実オッズ取得〜34特徴量補完〜購入シート生成を一括実行",
    )
    live_parser.add_argument(
        "--race",
        type=str,
        required=True,
        help="12桁の site_race_id（例: 202609050311）または出馬表 URL",
    )
    live_parser.add_argument(
        "--race-id",
        type=str,
        default=None,
        help="時系列正規化 race_id の手動上書き（省略時は HTML タイトルの開催日から自動算出）",
    )
    live_parser.add_argument("--budget", type=int, default=5_000, help="総投資予算（円）")
    live_parser.add_argument(
        "--mode",
        choices=["formation", "kelly", "dutching"],
        default="formation",
        help="購入シート配分方式",
    )
    live_parser.add_argument(
        "--score-mode",
        choices=["benter", "pure"],
        default="benter",
        help="勝率推論モード（benter / pure）",
    )
    live_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Gemini API を呼び出さず高速定量推論 + 100円購入シート算出のみを実行する",
    )
    live_parser.add_argument(
        "--no-exotic-odds",
        action="store_true",
        help="連勝式実オッズ API (馬連・ワイド・馬単・三連複) の取得をスキップし単複のみ取得する",
    )
    live_parser.add_argument(
        "--record-ledger",
        action="store_true",
        help="算出した 100円単位購入シートをそのまま実戦ベット台帳へ記録する",
    )
    live_parser.add_argument(
        "--interval",
        type=float,
        default=1.2,
        help="HTTP リクエスト最小間隔（1.0秒以上）",
    )
    live_parser.add_argument(
        "--model-file",
        type=Path,
        default=resolve_default_model_path(),
        help="学習済み LightGBM モデルファイルパス",
    )
    live_parser.add_argument(
        "--no-feedback-ev",
        action="store_true",
        help="過去回顧シグナルによる定量勝率・EVへの微小補正をOFFにする（プロンプト注入のみ維持）",
    )
    _add_sync_intraday_cli_args(live_parser)
    _add_alpha_cli_args(live_parser)

    # place-ev サブコマンド
    place_ev_parser = subparsers.add_parser(
        "place-ev",
        help="Pureアンカー×コース過去実データ ベイズ補正による馬券内期待値ランキングを算出",
    )
    place_ev_parser.add_argument(
        "--race",
        type=str,
        default=None,
        help="12桁の site_race_id（例: 202606050511）または netkeiba 出馬表 URL",
    )
    place_ev_parser.add_argument(
        "--race-id",
        type=str,
        default=None,
        help="正規化 12桁 race_id（DB既登録レース指定、または --race 指定時の上書き）",
    )
    place_ev_parser.add_argument(
        "--pure-weight",
        type=float,
        default=0.75,
        help="Pureモデル対数オッズ混合重み (0.0〜1.0、均一ダミーオッズ時は自動 1.0)",
    )
    place_ev_parser.add_argument(
        "--course-weight",
        type=float,
        default=0.55,
        help="コース過去実データの Empirical Bayes 補正強度 (0.0〜1.5)",
    )
    place_ev_parser.add_argument(
        "--no-exotic-odds",
        action="store_true",
        help="連勝式オッズ取得をスキップし単複オッズのみで高速化する",
    )
    place_ev_parser.add_argument(
        "--sync-intraday",
        action="store_true",
        help="当日先行確定レースの自動同期を有効化する",
    )
    place_ev_parser.add_argument(
        "--no-predraw",
        action="store_true",
        help="木曜枠順未確定（仮馬番）出馬表の自動フォールバックを無効化する",
    )
    place_ev_parser.add_argument(
        "--interval",
        type=float,
        default=1.2,
        help="HTTP リクエスト最小間隔（1.0秒以上）",
    )
    place_ev_parser.add_argument(
        "--model-file",
        type=Path,
        default=resolve_default_model_path(),
        help="学習済み LightGBM モデルファイルパス",
    )
    place_ev_parser.add_argument(
        "--table",
        action="store_true",
        help="JSON ではなく日本語 Markdown ランキング表を標準出力に表示する",
    )

    # scan-day サブコマンド
    scan_parser = subparsers.add_parser(
        "scan-day",
        help="開催日の対象レースを一括スキャンし、高期待値・オッズ歪みレースをランキング抽出する",
    )
    scan_parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="対象開催日 (YYYY-MM-DD または YYYYMMDD、省略時は日本時間の本日)",
    )
    scan_parser.add_argument("--min-race", type=int, default=9, help="開始レース番号 (1〜12)")
    scan_parser.add_argument("--max-race", type=int, default=12, help="終了レース番号 (1〜12)")
    scan_parser.add_argument("--venue", type=str, default="", help="開催場フィルタ（例: 阪神）")
    scan_parser.add_argument("--budget", type=int, default=5_000, help="想定予算（円）")
    scan_parser.add_argument(
        "--score-mode",
        choices=["benter", "pure"],
        default="benter",
        help="勝率推論モード（benter / pure）",
    )
    scan_parser.add_argument(
        "--no-exotic-odds",
        action="store_true",
        help="連勝式実オッズ API を省略し単複オッズのみで高速スキャンする",
    )
    scan_parser.add_argument(
        "--interval",
        type=float,
        default=1.2,
        help="HTTP リクエスト最小間隔（1.0秒以上）",
    )
    scan_parser.add_argument(
        "--model-file",
        type=Path,
        default=resolve_default_model_path(),
        help="学習済み LightGBM モデルファイルパス",
    )
    _add_sync_intraday_cli_args(scan_parser)
    _add_alpha_cli_args(scan_parser)

    # sync-intraday サブコマンド
    sync_parser = subparsers.add_parser(
        "sync-intraday",
        help="指定開催日の未取込・確定済み先行レース結果を一括同期し馬場バイアス・台帳・回顧を更新",
    )
    sync_parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="対象開催日 (YYYY-MM-DD または YYYYMMDD、省略時は日本時間の本日)",
    )
    sync_parser.add_argument(
        "--before-race",
        type=int,
        default=12,
        help="この番号未満の先行レースを同期する (例: 11 指定で 1R〜10R を同期、13 で全12R)",
    )
    sync_parser.add_argument("--venue", type=str, default="", help="開催場フィルタ（例: 阪神）")
    sync_parser.add_argument(
        "--interval",
        type=float,
        default=1.2,
        help="HTTP リクエスト最小間隔（1.0秒以上）",
    )

    # win5 サブコマンド
    win5_parser = subparsers.add_parser(
        "win5",
        help="WIN5 専用期待値シミュレーション・大衆AI逆張りフォーメーション生成・土日比較を実行",
    )
    win5_parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="対象開催日 (YYYY-MM-DD または YYYYMMDD、省略時は日本時間の本日)",
    )
    win5_parser.add_argument(
        "--compare-date",
        type=str,
        default=None,
        help="比較開催日 (指定時は土曜 vs 日曜など2開催日の定量WIN5期待値比較レポートを出力)",
    )
    win5_parser.add_argument(
        "--races",
        type=str,
        default="",
        help="対象5レースのカンマ区切り明示指定 (省略時は開催日一覧から自動特定)",
    )
    win5_parser.add_argument("--budget", type=int, default=5_000, help="WIN5 上限予算（円）")
    win5_parser.add_argument(
        "--pool-yen",
        type=int,
        default=600_000_000,
        help="想定WIN5総発売金額（円・デフォルト 6億円）",
    )
    win5_parser.add_argument(
        "--carryover-yen",
        type=int,
        default=0,
        help="対象日のキャリーオーバー金額（円）",
    )
    win5_parser.add_argument(
        "--compare-carryover-yen",
        type=int,
        default=0,
        help="--compare-date 側のキャリーオーバー金額（円）",
    )
    win5_parser.add_argument(
        "--strategy-mode",
        choices=["ev_anti_crowd", "balanced", "hit_prob"],
        default="ev_anti_crowd",
        help="最適化方針 (ev_anti_crowd: 大衆AI逆張りEV最適 / balanced / hit_prob)",
    )
    win5_parser.add_argument(
        "--score-mode",
        choices=["benter", "pure"],
        default="benter",
        help="勝率推論モード（benter / pure）",
    )
    win5_parser.add_argument(
        "--max-per-leg",
        type=int,
        default=6,
        help="1レースあたりの最大採用候補頭数 (1〜8)",
    )
    win5_parser.add_argument(
        "--offline",
        action="store_true",
        help="外部通信を行わず DuckDB 内の登録済みレースデータのみでシミュレーションする",
    )
    win5_parser.add_argument(
        "--interval",
        type=float,
        default=1.2,
        help="HTTP リクエスト最小間隔（1.0秒以上）",
    )
    win5_parser.add_argument(
        "--model-file",
        type=Path,
        default=resolve_default_model_path(),
        help="学習済み LightGBM モデルファイルパス",
    )
    _add_sync_intraday_cli_args(win5_parser)
    _add_alpha_cli_args(win5_parser)

    # import-odds サブコマンド
    odds_parser = subparsers.add_parser(
        "import-odds",
        help="発走前の連勝式・複勝実オッズを登録し、券種間オッズ歪み評価を有効化する",
    )
    odds_parser.add_argument("--race-id", type=str, required=True, help="対象レースID")
    odds_src = odds_parser.add_mutually_exclusive_group(required=True)
    odds_src.add_argument(
        "--odds",
        type=str,
        default=None,
        help="実オッズ指定（例: 馬連1-4=9.8,ワイド1-4=3.9-4.5,複勝4=2.1-2.8）",
    )
    odds_src.add_argument(
        "--html",
        type=Path,
        default=None,
        help="保存済みオッズ表 HTML ファイルパス",
    )
    odds_parser.add_argument(
        "--bet-type",
        type=str,
        default="馬連",
        help="--html 指定時のデフォルト券種名",
    )

    # ledger-record サブコマンド
    lrec_parser = subparsers.add_parser(
        "ledger-record",
        help="指定レースの100円単位推奨購入シートを算出し実戦ベット台帳へ記録する",
    )
    lrec_parser.add_argument("--race-id", type=str, required=True, help="対象レースID")
    lrec_parser.add_argument("--budget", type=int, default=5_000, help="総予算（円）")
    lrec_parser.add_argument(
        "--mode",
        choices=["formation", "kelly", "dutching"],
        default="formation",
        help="配分方式",
    )
    lrec_parser.add_argument(
        "--score-mode",
        choices=["benter", "pure"],
        default="benter",
        help="勝率推論モード",
    )

    # ledger-status サブコマンド
    subparsers.add_parser(
        "ledger-status",
        help="実戦ベット台帳の自動精算を実行し、通算ROI・資産推移・モード別成績を表示する",
    )

    # review-race サブコマンド
    rev_parser = subparsers.add_parser(
        "review-race",
        help="確定レースのAI自動回顧（敗因分類・次走妙味馬/危険人気馬抽出・反省ルール生成）を実行する",
    )
    rev_parser.add_argument("--race-id", type=str, required=True, help="回顧対象の確定レースID")
    rev_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Gemini API を呼び出さず API コスト 0 の定量自動回顧のみを実行する",
    )
    rev_parser.add_argument(
        "--auto",
        action="store_true",
        help="通常レースは定量回顧・実戦台帳参戦レースのみ Gemini 深掘り回顧へ自動昇格する",
    )
    rev_parser.add_argument(
        "--gemini-model",
        type=str,
        default=None,
        help="Interactions API モデルの上書き指定",
    )
    rev_parser.add_argument(
        "--model-file",
        type=Path,
        default=resolve_default_model_path(),
        help="事前スナップショット未存在時のフォールバック推論モデルパス",
    )

    # review-status サブコマンド
    rev_stat_parser = subparsers.add_parser(
        "review-status",
        help="蓄積された自動回顧レポート・勝敗要因内訳・直近の次走妙味特注馬リストを表示する",
    )
    rev_stat_parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="表示する直近回顧および次走特注馬の最大件数",
    )

    # enrich サブコマンド
    enrich_parser = subparsers.add_parser(
        "enrich",
        help="最小構成CSVまたは登録済みレースに対し DuckDB 過去走履歴から41特徴量を自動補完する",
    )
    enrich_parser.add_argument(
        "--race-id",
        type=str,
        required=True,
        help="補完対象のレースID（例: 202612280611）",
    )
    enrich_parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="事前に取り込む最小構成（race_id,馬番,馬名,オッズ等）の出馬表 CSV パス",
    )
    enrich_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="既存のスピード指数・上がり3F・脚質も DB 過去走実績から再合成して上書きする",
    )

    # rebuild-features サブコマンド
    rb_parser = subparsers.add_parser(
        "rebuild-features",
        help="DB内の登録済みレースを時系列昇順で走査し、ゼロリークPIT特徴量を一括再構築する",
    )
    rb_parser.add_argument(
        "--since",
        type=str,
        default="",
        help="再構築を開始する race_id プレフィックス（例: 20240101、省略時は全期間）",
    )
    rb_parser.add_argument(
        "--kaggle-raw-csv",
        type=Path,
        default=None,
        help="生 Kaggle CSV（上りカラム）から過去上がり3F順位2特徴量を事前パッチするパス",
    )

    # crawl-pedigrees サブコマンド
    ped_parser = subparsers.add_parser(
        "crawl-pedigrees",
        help="貪欲集合被覆により shutuba_past.html から最小HTTP負荷で血統マスタを一括収集する",
    )
    ped_parser.add_argument(
        "--since-date",
        type=str,
        default="2024-01-01",
        help="カバー対象の最小開催日 (YYYY-MM-DD)",
    )
    ped_parser.add_argument(
        "--max-races",
        type=int,
        default=1200,
        help="今回フェッチする最大レース数（0 以下で制限なし）",
    )
    ped_parser.add_argument(
        "--min-uncovered",
        type=int,
        default=3,
        help="1レースあたりの新規獲得未登録馬数がこの値を下回ったら終了する閾値",
    )
    ped_parser.add_argument(
        "--interval",
        type=float,
        default=1.5,
        help="HTTP リクエスト最小間隔（1.5秒以上）",
    )

    # dutching サブコマンド
    dutch_parser = subparsers.add_parser(
        "dutching",
        help="複数買い目のオッズから合成オッズと100円単位の均等払戻配分を計算する",
    )
    dutch_parser.add_argument(
        "--budget",
        type=int,
        default=10_000,
        help="総投資予算（円・100円以上）",
    )
    dutch_parser.add_argument(
        "--odds",
        type=str,
        required=True,
        help="買い目=オッズのカンマ区切り指定（例: 単勝5=11.2,馬連3-5=7.5,ワイド5-6=4.8）",
    )

    # feature-importance サブコマンド
    fi_parser = subparsers.add_parser(
        "feature-importance",
        help="学習済み LightGBM モデルの41次元ドメイン特徴量重要度（Gain %%）を表示する",
    )
    fi_parser.add_argument(
        "--model-file",
        type=Path,
        default=resolve_default_model_path(),
        help="学習済み LightGBM モデルファイルパス",
    )

    # serve サブコマンド
    serve_parser = subparsers.add_parser(
        "serve",
        help="ローカル Web クオンツダッシュボードを起動する",
    )
    serve_parser.add_argument("--host", type=str, default="127.0.0.1", help="バインドホスト")
    serve_parser.add_argument("--port", type=int, default=8000, help="待受ポート番号")

    return parser


def _parse_odds_spec(spec: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for part in spec.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"--odds は '買い目=オッズ' 形式で指定してください: {item}")
        key, raw_val = item.split("=", 1)
        result[key.strip()] = float(raw_val.strip())
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """引数を解析する。サブコマンド省略時は後方互換のため predict を補完する。"""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    has_subcmd = any(tok in _SUBCOMMANDS for tok in raw_args)
    if not raw_args or (not has_subcmd and raw_args[0] not in ("-h", "--help")):
        raw_args = ["predict", *raw_args]
    return build_parser().parse_args(raw_args)


def run_cli(argv: list[str] | None = None) -> str:
    """CLI コマンドを実行し、JSON 文字列を返却する（serve のみサーバー起動）。"""
    args = parse_args(argv)
    settings = Settings.from_env()
    if getattr(args, "db", None) is not None:
        settings = settings.model_copy(update={"duckdb_path": args.db})

    if args.command == "dutching":
        odds_map = _parse_odds_spec(args.odds)
        plan = compute_dutching_allocation(ticket_odds=odds_map, total_budget=args.budget)
        return plan.model_dump_json(indent=2)

    if args.command == "feature-importance":
        predictor = QuantitativePredictor(model_path=args.model_file)
        fi_payload = {
            "is_trained": predictor.is_trained,
            "calibration": predictor.calibration_params,
            "features": [item.model_dump() for item in predictor.get_feature_importances()],
        }
        return json.dumps(fi_payload, ensure_ascii=False, indent=2)

    if args.command == "serve":
        app = DashboardApp(settings=settings)
        try:
            serve_dashboard(app=app, host=args.host, port=args.port)
        finally:
            app.close()
        return ""

    repo = RaceDataRepository(db_path=settings.duckdb_path)
    try:
        if args.command == "import-kaggle":
            raw_csv = args.raw_csv if args.raw_csv is not None else download_kaggle_jra_csv()
            summary = prepare_kaggle_jra_dataset(
                raw_csv_path=raw_csv,
                output_csv_path=args.out_csv,
                lookback_date=args.lookback_date,
                target_since_date=args.since_date,
                max_races=args.max_races,
                odds_csv_path=args.odds_csv,
                output_payout_csv_path=args.out_payouts_csv,
                laptime_csv_path=args.laptime_csv,
                corner_csv_path=args.corner_csv,
            )
            repo.ingest_bulk_normalized_csv(args.out_csv)
            if summary.imported_payout_rows > 0:
                repo.ingest_bulk_payouts_csv(args.out_payouts_csv)
            return summary.model_dump_json(indent=2)

        if args.command == "import-html":
            if args.url:
                fetcher = RateLimitedHtmlFetcher()
                entries = fetcher.fetch_and_parse(url=args.url, race_id=args.race_id)
            else:
                entries = parse_shutuba_html_file(html_path=args.html, race_id=args.race_id)

            matched_horses = 0
            matched_jockeys = 0
            if not args.no_enrich:
                store = DuckDBFeatureStore(repo)
                entries, enrich_sum = store.enrich_entries(entries)
                matched_horses = enrich_sum.matched_horses
                matched_jockeys = enrich_sum.matched_jockeys

            ingested = repo.ingest_entries(entries)
            html_summary = {
                "race_id": args.race_id,
                "race_name": entries[0].race_name,
                "course": entries[0].course,
                "ingested_horses": ingested,
                "matched_horses": matched_horses,
                "matched_jockeys": matched_jockeys,
            }
            return json.dumps(html_summary, ensure_ascii=False, indent=2)

        if args.command == "import-result-html":
            if args.url:
                fetcher = RateLimitedHtmlFetcher()
                raw_html = fetcher.fetch_html_text(args.url)
            else:
                raw_html = decode_race_html(args.html.read_bytes())
            parsed_res = ingest_single_result_html(
                repository=repo,
                feature_store=DuckDBFeatureStore(repo),
                html_text=raw_html,
                norm_race_id=args.race_id,
                settings=settings,
            )
            saved_rev = repo.get_race_review(args.race_id)
            res_summary = {
                "race_id": args.race_id,
                "race_name": parsed_res.race_name,
                "course": parsed_res.course,
                "ingested_completed_horses": len(parsed_res.pre_race_entries),
                "ingested_payouts": len(parsed_res.payouts),
                "race_class_code": parsed_res.race_class_code,
                "review_mode": saved_rev.review_mode if saved_rev else None,
                "review_failure_category": saved_rev.failure_category if saved_rev else None,
                "extracted_horse_signals": len(saved_rev.horse_signals) if saved_rev else 0,
            }
            return json.dumps(res_summary, ensure_ascii=False, indent=2)

        if args.command == "crawl-status":
            return repo.get_crawl_progress_summary().model_dump_json(indent=2)

        if args.command == "live-races":
            jst_today = (datetime.now(UTC) + timedelta(hours=9)).strftime("%Y%m%d")
            kdt = (args.date or jst_today).strip().replace("-", "")
            fetcher = RateLimitedHtmlFetcher(min_interval_sec=args.interval)
            list_url = f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={kdt}"
            list_html = fetcher.fetch_html_text(list_url)
            items = parse_live_day_race_items(list_html, kaisai_date=kdt)
            return json.dumps(
                {
                    "kaisai_date": kdt,
                    "races": [it.model_dump() for it in items],
                },
                ensure_ascii=False,
                indent=2,
            )

        if args.command == "live-race":
            fetcher = RateLimitedHtmlFetcher(min_interval_sec=args.interval)
            predictor = QuantitativePredictor(model_path=args.model_file)
            analyzer = GeminiRaceAnalyzer(settings=settings)
            pipeline = HybridKeibaPipeline(
                repository=repo,
                predictor=predictor,
                analyzer=analyzer,
                settings=settings,
            )
            store = DuckDBFeatureStore(repo)
            lr_sm: ScoreMode = "pure" if args.score_mode == "pure" else "benter"
            lr_fb_ev = False if args.no_feedback_ev else None
            lr_alpha = parse_alpha_overrides(
                settings.to_alpha_config(),
                disable_csv=args.disable_alpha,
                only_csv=args.only_alpha,
            )
            live_resp = execute_live_race_pipeline(
                repository=repo,
                feature_store=store,
                pipeline=pipeline,
                predictor=predictor,
                settings=settings,
                fetcher=fetcher,
                race_or_url=args.race,
                norm_race_id_override=args.race_id,
                score_mode=lr_sm,
                dry_run=bool(args.dry_run),
                total_budget=args.budget,
                portfolio_mode=args.mode,
                include_exotic_odds=not bool(args.no_exotic_odds),
                enable_feedback_ev=lr_fb_ev,
                alpha_config=lr_alpha,
                sync_intraday=bool(args.sync_intraday),
            )
            if args.record_ledger:
                rec_mode = (
                    "gemini"
                    if (not args.dry_run and live_resp.prediction.strategy is not None)
                    else lr_sm
                )
                repo.record_portfolio_to_ledger(
                    sheet=live_resp.portfolio,
                    score_mode=rec_mode,
                )
            return live_resp.model_dump_json(indent=2)

        if args.command == "place-ev":
            predictor = QuantitativePredictor(model_path=args.model_file)
            store = DuckDBFeatureStore(repo)
            if args.race:
                fetcher = RateLimitedHtmlFetcher(min_interval_sec=args.interval)
                pe_report = execute_place_ev_pipeline(
                    repository=repo,
                    feature_store=store,
                    predictor=predictor,
                    settings=settings,
                    fetcher=fetcher,
                    race_or_url=args.race,
                    norm_race_id_override=args.race_id,
                    pure_weight=float(args.pure_weight),
                    course_weight=float(args.course_weight),
                    include_exotic_odds=not bool(args.no_exotic_odds),
                    sync_intraday=bool(args.sync_intraday),
                    allow_unnumbered_predraw=not bool(args.no_predraw),
                )
            elif args.race_id:
                pe_report = run_place_ev_for_stored_race(
                    repository=repo,
                    predictor=predictor,
                    race_id=str(args.race_id).strip(),
                    pure_weight=float(args.pure_weight),
                    course_weight=float(args.course_weight),
                )
            else:
                raise ValueError("--race または --race-id のいずれかを指定してください。")

            if args.table:
                return format_place_ev_report_table(pe_report)
            return pe_report.model_dump_json(indent=2)

        if args.command == "scan-day":
            jst_today = (datetime.now(UTC) + timedelta(hours=9)).strftime("%Y%m%d")
            kdt = (args.date or jst_today).strip().replace("-", "")
            fetcher = RateLimitedHtmlFetcher(min_interval_sec=args.interval)
            predictor = QuantitativePredictor(model_path=args.model_file)
            analyzer = GeminiRaceAnalyzer(settings=settings)
            pipeline = HybridKeibaPipeline(
                repository=repo,
                predictor=predictor,
                analyzer=analyzer,
                settings=settings,
            )
            store = DuckDBFeatureStore(repo)
            sc_sm: ScoreMode = "pure" if args.score_mode == "pure" else "benter"
            sc_alpha = parse_alpha_overrides(
                settings.to_alpha_config(),
                disable_csv=args.disable_alpha,
                only_csv=args.only_alpha,
            )
            scan_rep = scan_live_day_races(
                repository=repo,
                feature_store=store,
                pipeline=pipeline,
                predictor=predictor,
                settings=settings,
                fetcher=fetcher,
                kaisai_date=kdt,
                min_race_no=max(1, min(12, args.min_race)),
                max_race_no=max(1, min(12, args.max_race)),
                venue_filter=args.venue,
                score_mode=sc_sm,
                total_budget=args.budget,
                include_exotic_odds=not bool(args.no_exotic_odds),
                alpha_config=sc_alpha,
                sync_intraday=bool(args.sync_intraday),
            )
            return scan_rep.model_dump_json(indent=2)

        if args.command == "sync-intraday":
            jst_today = (datetime.now(UTC) + timedelta(hours=9)).strftime("%Y%m%d")
            kdt = (args.date or jst_today).strip().replace("-", "")
            fetcher = RateLimitedHtmlFetcher(min_interval_sec=args.interval)
            analyzer = GeminiRaceAnalyzer(settings=settings)
            store = DuckDBFeatureStore(repo)
            sync_res = sync_intraday_prior_results(
                repository=repo,
                feature_store=store,
                fetcher=fetcher,
                kaisai_date=kdt,
                before_race_number=max(1, min(13, args.before_race)),
                venue_filter=args.venue,
                settings=settings,
                analyzer=analyzer,
            )
            return sync_res.model_dump_json(indent=2)

        if args.command == "win5":
            jst_today = (datetime.now(UTC) + timedelta(hours=9)).strftime("%Y%m%d")
            kdt = (args.date or jst_today).strip().replace("-", "")
            w5_fetcher = (
                None if args.offline else RateLimitedHtmlFetcher(min_interval_sec=args.interval)
            )
            predictor = QuantitativePredictor(model_path=args.model_file)
            analyzer = GeminiRaceAnalyzer(settings=settings)
            pipeline = HybridKeibaPipeline(
                repository=repo,
                predictor=predictor,
                analyzer=analyzer,
                settings=settings,
            )
            store = DuckDBFeatureStore(repo)
            w5_sm: ScoreMode = "pure" if args.score_mode == "pure" else "benter"
            raw_strat_m = str(args.strategy_mode)
            w5_strat: Win5StrategyMode = (
                "hit_prob"
                if raw_strat_m == "hit_prob"
                else ("balanced" if raw_strat_m == "balanced" else "ev_anti_crowd")
            )
            w5_alpha = parse_alpha_overrides(
                settings.to_alpha_config(),
                disable_csv=args.disable_alpha,
                only_csv=args.only_alpha,
            )
            explicit_r = [s.strip() for s in str(args.races).split(",") if s.strip()] or None
            if args.compare_date:
                cmp_rep = compare_win5_days(
                    repository=repo,
                    feature_store=store,
                    pipeline=pipeline,
                    predictor=predictor,
                    settings=settings,
                    fetcher=w5_fetcher,
                    primary_date=kdt,
                    compare_date=str(args.compare_date).strip(),
                    budget_yen=args.budget,
                    pool_yen=args.pool_yen,
                    primary_carryover_yen=args.carryover_yen,
                    compare_carryover_yen=args.compare_carryover_yen,
                    strategy_mode=w5_strat,
                    score_mode=w5_sm,
                    max_per_leg=args.max_per_leg,
                    alpha_config=w5_alpha,
                    sync_intraday=bool(args.sync_intraday) and not bool(args.offline),
                    offline=bool(args.offline),
                )
                return cmp_rep.model_dump_json(indent=2)

            w5_rep = run_win5_simulation(
                repository=repo,
                feature_store=store,
                pipeline=pipeline,
                predictor=predictor,
                settings=settings,
                fetcher=w5_fetcher,
                kaisai_date=kdt,
                explicit_races=explicit_r,
                budget_yen=args.budget,
                pool_yen=args.pool_yen,
                carryover_yen=args.carryover_yen,
                strategy_mode=w5_strat,
                score_mode=w5_sm,
                max_per_leg=args.max_per_leg,
                alpha_config=w5_alpha,
                sync_intraday=bool(args.sync_intraday) and not bool(args.offline),
                offline=bool(args.offline),
            )
            return w5_rep.model_dump_json(indent=2)

        if args.command == "import-odds":
            if args.odds is not None:
                odds_recs = parse_exotic_odds_spec(race_id=args.race_id, spec=args.odds)
            else:
                raw_o_html = decode_race_html(args.html.read_bytes())
                odds_recs = parse_exotic_odds_html(
                    html_text=raw_o_html,
                    race_id=args.race_id,
                    default_bet_type=args.bet_type,
                )
            saved_cnt = repo.ingest_market_odds(odds_recs)
            return json.dumps(
                {"race_id": args.race_id, "ingested_market_odds": saved_cnt},
                ensure_ascii=False,
                indent=2,
            )

        if args.command == "ledger-record":
            predictor = QuantitativePredictor(model_path=settings.model_path)
            analyzer = GeminiRaceAnalyzer(settings=settings)
            pipeline = HybridKeibaPipeline(
                repository=repo,
                predictor=predictor,
                analyzer=analyzer,
                settings=settings,
            )
            l_sm: ScoreMode = "pure" if args.score_mode == "pure" else "benter"
            pipe_res = pipeline.run_race(race_id=args.race_id, dry_run=True, score_mode=l_sm)
            r_entries = repo.get_race_entries(args.race_id)
            mkt_map = repo.get_race_market_odds_map(args.race_id)
            sheet = build_ticket_portfolio_sheet(
                pipeline_result=pipe_res,
                total_budget=args.budget,
                mode=args.mode,
                min_expected_value=settings.min_expected_value,
                stern_gamma=predictor.stern_gamma_for_mode(l_sm),
                entries=r_entries or None,
                market_odds_map=mkt_map or None,
            )
            recorded = repo.record_portfolio_to_ledger(sheet=sheet, score_mode=l_sm)
            return json.dumps(
                {
                    "race_id": args.race_id,
                    "recorded_tickets": recorded,
                    "allocated_total": sheet.allocated_total,
                    "formation_label": sheet.formation_label,
                },
                ensure_ascii=False,
                indent=2,
            )

        if args.command == "ledger-status":
            return repo.get_bet_ledger_summary().model_dump_json(indent=2)

        if args.command == "review-race":
            if args.gemini_model:
                settings = settings.model_copy(
                    update={"gemini_model": normalize_gemini_model(args.gemini_model)}
                )
            predictor = QuantitativePredictor(model_path=args.model_file)
            analyzer = GeminiRaceAnalyzer(settings=settings)
            prefer_gem: bool | None
            if args.dry_run:
                prefer_gem = False
            elif args.auto:
                prefer_gem = None
            else:
                prefer_gem = True
            rev_rep = run_race_review(
                repository=repo,
                race_id=args.race_id,
                predictor=predictor,
                analyzer=analyzer,
                settings=settings,
                prefer_gemini=prefer_gem,
            )
            return rev_rep.model_dump_json(indent=2)

        if args.command == "review-status":
            lim = max(1, min(100, int(args.limit)))
            return repo.get_review_loop_summary(limit_recent=lim).model_dump_json(indent=2)

        if args.command == "crawl-history":
            crawler = HistoricalJraCrawler(
                repository=repo,
                min_interval_sec=args.interval,
                settings=settings,
            )
            batch_sum = crawler.crawl_period(
                start_date=args.start_date,
                end_date=args.end_date,
                max_races=args.max_races,
            )
            return batch_sum.model_dump_json(indent=2)

        if args.command == "crawl-pedigrees":
            ped_sum = crawl_pedigrees_greedy(
                repository=repo,
                since_date=args.since_date,
                max_races=args.max_races,
                min_uncovered=args.min_uncovered,
                min_interval_sec=args.interval,
            )
            return ped_sum.model_dump_json(indent=2)

        if args.command == "enrich":
            if args.csv is not None:
                repo.ingest_csv(args.csv, allow_minimal=True)
            store = DuckDBFeatureStore(repo)
            enrich_summary = store.enrich_race_in_db(
                race_id=args.race_id,
                overwrite_core_stats=args.overwrite,
            )
            return enrich_summary.model_dump_json(indent=2)

        if args.command == "rebuild-features":
            kag_patched = 0
            if args.kaggle_raw_csv is not None:
                kag_patched = backfill_kaggle_last3f_ranks_in_db(
                    repository=repo,
                    raw_csv_path=args.kaggle_raw_csv,
                )
            store = DuckDBFeatureStore(repo)
            rb_out = store.rebuild_chronological_features(since_race_id=args.since)
            if args.kaggle_raw_csv is not None:
                rb_out["kaggle_last3f_patched_rows"] = kag_patched
            return json.dumps(rb_out, ensure_ascii=False, indent=2)

        if args.command == "predict":
            if args.gemini_model:
                settings = settings.model_copy(
                    update={"gemini_model": normalize_gemini_model(args.gemini_model)}
                )
            predictor = QuantitativePredictor(model_path=args.model_file)
            analyzer = GeminiRaceAnalyzer(settings=settings)
            pipeline = HybridKeibaPipeline(
                repository=repo,
                predictor=predictor,
                analyzer=analyzer,
                settings=settings,
            )
            if not args.skip_ingest:
                repo.ingest_csv(args.csv, allow_minimal=bool(args.enrich))
            if args.enrich:
                DuckDBFeatureStore(repo).enrich_race_in_db(race_id=args.race_id)
            pred_mode: ScoreMode = "pure" if args.score_mode == "pure" else "benter"
            fb_ev_flag = False if args.no_feedback_ev else None
            pred_alpha = parse_alpha_overrides(
                settings.to_alpha_config(),
                disable_csv=args.disable_alpha,
                only_csv=args.only_alpha,
            )
            pred_result = pipeline.run_race(
                race_id=args.race_id,
                dry_run=args.dry_run,
                score_mode=pred_mode,
                enable_feedback_ev=fb_ev_flag,
                alpha_config=pred_alpha,
            )
            return pred_result.model_dump_json(indent=2)

        if args.command == "train":
            if not args.skip_ingest:
                repo.ingest_csv(args.csv)
            completed = repo.get_completed_races()
            _, metrics = train_and_evaluate_from_races(
                completed_races=completed,
                val_ratio=args.val_ratio,
                num_boost_round=args.rounds,
                model_out_path=args.model_out,
            )
            return metrics.model_dump_json(indent=2)

        if args.command == "backtest":
            if not args.skip_ingest:
                repo.ingest_csv(args.csv)
            completed = repo.get_completed_races()
            predictor = QuantitativePredictor(model_path=args.model_file)
            if args.split == "val":
                completed = select_validation_races(completed, val_ratio=predictor.val_ratio)
            min_ev = args.min_ev if args.min_ev is not None else settings.min_expected_value
            strategy_mode: BetSizingStrategy = "kelly" if args.strategy == "kelly" else "flat"
            bt_score_mode: ScoreMode = "pure" if args.score_mode == "pure" else "benter"
            has_bt_override = bool(args.disable_alpha.strip() or args.only_alpha.strip())
            bt_alpha = (
                parse_alpha_overrides(
                    settings.to_alpha_config(),
                    disable_csv=args.disable_alpha,
                    only_csv=args.only_alpha,
                )
                if has_bt_override
                else None
            )
            report = run_backtest(
                completed_races=completed,
                predictor=predictor,
                min_expected_value=min_ev,
                strategy=strategy_mode,
                score_mode=bt_score_mode,
                alpha_config=bt_alpha,
                repository=repo,
            )
            return report.model_dump_json(indent=2)

        if args.command == "backtest-exotic":
            if not args.skip_ingest:
                repo.ingest_csv(args.csv)
                repo.ingest_bulk_payouts_csv(args.payouts_csv)
            completed = repo.get_completed_races()
            predictor = QuantitativePredictor(model_path=args.model_file)
            if args.split == "val":
                completed = select_validation_races(completed, val_ratio=predictor.val_ratio)
            payout_lookup = repo.get_payout_lookup(completed.keys())
            min_ev = args.min_ev if args.min_ev is not None else settings.min_expected_value
            exotic_strat: BetSizingStrategy = "kelly" if args.strategy == "kelly" else "flat"
            bte_score_mode: ScoreMode = "pure" if args.score_mode == "pure" else "benter"
            bet_types = [s.strip() for s in str(args.bet_types).split(",") if s.strip()]
            has_bte_override = bool(args.disable_alpha.strip() or args.only_alpha.strip())
            bte_alpha = (
                parse_alpha_overrides(
                    settings.to_alpha_config(),
                    disable_csv=args.disable_alpha,
                    only_csv=args.only_alpha,
                )
                if has_bte_override
                else None
            )
            exotic_report = run_exotic_backtest(
                completed_races=completed,
                payout_lookup=payout_lookup,
                predictor=predictor,
                bet_types=bet_types,
                min_expected_value=min_ev,
                strategy=exotic_strat,
                max_bets_per_race=args.max_bets_per_race,
                stern_gamma=args.stern_gamma,
                score_mode=bte_score_mode,
                alpha_config=bte_alpha,
                repository=repo,
            )
            return exotic_report.model_dump_json(indent=2)

        if args.command == "ablation":
            if not args.skip_ingest:
                repo.ingest_csv(args.csv)
                if args.payouts_csv.exists():
                    repo.ingest_bulk_payouts_csv(args.payouts_csv)
            completed = repo.get_completed_races()
            predictor = QuantitativePredictor(model_path=args.model_file)
            if args.split == "val":
                completed = select_validation_races(completed, val_ratio=predictor.val_ratio)
            payout_lookup = repo.get_payout_lookup(completed.keys())
            min_ev = args.min_ev if args.min_ev is not None else settings.min_expected_value
            ab_strat: BetSizingStrategy = "kelly" if args.strategy == "kelly" else "flat"
            ab_sm: ScoreMode = "pure" if args.score_mode == "pure" else "benter"
            ab_report = run_ablation_study(
                completed_races=completed,
                payout_lookup=payout_lookup,
                predictor=predictor,
                min_expected_value=min_ev,
                strategy=ab_strat,
                score_mode=ab_sm,
                max_alpha_logit_delta=settings.max_alpha_total_logit_delta,
                include_leave_one_out=not bool(args.no_loo),
                repository=repo,
            )
            return ab_report.model_dump_json(indent=2)

        if args.command == "walk-forward":
            if not args.skip_ingest:
                repo.ingest_csv(args.csv)
                repo.ingest_bulk_payouts_csv(args.payouts_csv)
            completed = repo.get_completed_races()
            payout_lookup = repo.get_payout_lookup(completed.keys())
            min_ev = args.min_ev if args.min_ev is not None else settings.min_expected_value
            wf_strat: BetSizingStrategy = "kelly" if args.strategy == "kelly" else "flat"
            wf_report = run_walk_forward_backtest(
                completed_races=completed,
                payout_lookup=payout_lookup,
                num_folds=args.folds,
                initial_train_ratio=args.initial_train_ratio,
                num_boost_round=args.rounds,
                min_expected_value=min_ev,
                strategy=wf_strat,
            )
            wf_json = wf_report.model_dump_json(indent=2)
            if args.cache_out is not None:
                args.cache_out.parent.mkdir(parents=True, exist_ok=True)
                args.cache_out.write_text(wf_json, encoding="utf-8")
            return wf_json

        raise ValueError(f"未対応のコマンドです: {args.command}")
    finally:
        repo.close()


def main() -> None:
    """標準出力へ CLI 実行結果の JSON を出力する。"""
    out = run_cli()
    if out:
        print(out)


if __name__ == "__main__":
    main()
