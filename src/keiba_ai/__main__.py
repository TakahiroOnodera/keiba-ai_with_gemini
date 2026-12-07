"""コマンドラインから学習・バックテスト・ハイブリッド推論を実行する統合エントリポイント。

サブコマンド:
- predict : 出馬表 CSV から定量EV + Gemini (Decisions / Interactions API) 推論を実行
- train   : 過去レース確定結果 CSV から LightGBM モデルを学習・評価・保存
- backtest: 確定結果 CSV に対して単勝期待値投資（定額 / ケリー基準）の回収率を検証
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from keiba_ai.backtest.simulator import BetSizingStrategy, run_backtest
from keiba_ai.config import PROJECT_ROOT, Settings, normalize_gemini_model
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.gemini.analyzer import GeminiRaceAnalyzer
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.ml.trainer import train_and_evaluate_from_races
from keiba_ai.pipeline import HybridKeibaPipeline

_SUBCOMMANDS = {"predict", "train", "backtest"}


def build_parser() -> argparse.ArgumentParser:
    """サブコマンド対応の CLI パーサーを構築する。"""
    parser = argparse.ArgumentParser(
        prog="keiba_ai",
        description="ハイブリッド競馬AI（LightGBM 定量学習・バックテスト + Gemini 推論基盤）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # predict サブコマンド
    predict_parser = subparsers.add_parser(
        "predict",
        help="対象レースの定量EVスコアリングおよび Gemini 買い目推論を実行する",
    )
    predict_parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_entries.csv",
        help="取り込む出馬表 CSV ファイルパス",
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
        default=PROJECT_ROOT / "models" / "lgbm_win.txt",
        help="学習済み LightGBM モデルファイルパス（存在しない場合はベースライン推論）",
    )
    predict_parser.add_argument(
        "--gemini-model",
        type=str,
        default=None,
        help="Interactions API モデルの上書き指定（例: gemini-4-carbon, gemini-4-hydrogen）",
    )
    predict_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Gemini API を呼び出さずローカル定量EV計算のみを実行する",
    )

    # train サブコマンド
    train_parser = subparsers.add_parser(
        "train",
        help="確定着順付き CSV から LightGBM 二値分類モデルを時系列分割で学習・保存する",
    )
    train_parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_historical_results.csv",
        help="確定着順を含む過去レース CSV ファイルパス",
    )
    train_parser.add_argument(
        "--model-out",
        type=Path,
        default=PROJECT_ROOT / "models" / "lgbm_win.txt",
        help="学習済み LightGBM モデルの出力先パス",
    )
    train_parser.add_argument(
        "--rounds",
        type=int,
        default=60,
        help="LightGBM のブースティング反復回数",
    )

    # backtest サブコマンド
    bt_parser = subparsers.add_parser(
        "backtest",
        help="確定着順付き CSV に対して期待値投資バックテスト（ROI・ドローダウン算出）を実行する",
    )
    bt_parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "sample" / "sample_historical_results.csv",
        help="バックテスト対象の過去レース CSV ファイルパス",
    )
    bt_parser.add_argument(
        "--model-file",
        type=Path,
        default=PROJECT_ROOT / "models" / "lgbm_win.txt",
        help="使用する学習済み LightGBM モデルパス（未存在時はベースライン推論）",
    )
    bt_parser.add_argument(
        "--strategy",
        choices=["flat", "kelly"],
        default="kelly",
        help="資金配分戦略（flat: 定額 / kelly: フラクショナル・ケリー基準）",
    )
    bt_parser.add_argument(
        "--min-ev",
        type=float,
        default=None,
        help="投資対象とする最小期待値（未指定時は設定値 KEIBA_MIN_EXPECTED_VALUE）",
    )

    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """引数を解析する。サブコマンド省略時は後方互換のため predict を補完する。"""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if not raw_args or (raw_args[0] not in _SUBCOMMANDS and raw_args[0] not in ("-h", "--help")):
        raw_args = ["predict", *raw_args]
    return build_parser().parse_args(raw_args)


def run_cli(argv: list[str] | None = None) -> str:
    """CLI コマンドを実行し、JSON 文字列を返却する。"""
    args = parse_args(argv)
    settings = Settings.from_env()
    repo = RaceDataRepository(db_path=settings.duckdb_path)

    try:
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
            pipeline.ingest_csv(args.csv)
            pred_result = pipeline.run_race(race_id=args.race_id, dry_run=args.dry_run)
            return pred_result.model_dump_json(indent=2)

        if args.command == "train":
            repo.ingest_csv(args.csv)
            completed = repo.get_completed_races()
            _, metrics = train_and_evaluate_from_races(
                completed_races=completed,
                num_boost_round=args.rounds,
                model_out_path=args.model_out,
            )
            return metrics.model_dump_json(indent=2)

        if args.command == "backtest":
            repo.ingest_csv(args.csv)
            completed = repo.get_completed_races()
            predictor = QuantitativePredictor(model_path=args.model_file)
            min_ev = args.min_ev if args.min_ev is not None else settings.min_expected_value
            strategy_mode: BetSizingStrategy = "kelly" if args.strategy == "kelly" else "flat"
            report = run_backtest(
                completed_races=completed,
                predictor=predictor,
                min_expected_value=min_ev,
                strategy=strategy_mode,
            )
            return report.model_dump_json(indent=2)

        raise ValueError(f"未対応のコマンドです: {args.command}")
    finally:
        repo.close()


def main() -> None:
    """標準出力へ CLI 実行結果の JSON を出力する。"""
    print(run_cli())


if __name__ == "__main__":
    main()
