# keiba-ai_with_gemini

**41次元ドメイン特徴量（父/母父の芝ダ距離別ゼロリーク血統勝率＆上がり優位・前走上がり3Fレース内順位率＆直近3走2位内率・競走格クラス補正指数・調教師/騎手PIT勝率・馬齢/牝馬・鞍上強化/距離短縮ショック・展開ペース・コーナー隊列・開催場形状×馬場含水×枠順バイアス）**を用いた **時代減衰重み付き LightGBM 二値分類 × LambdaMART 着順ランキング学習アンサンブル**・**Pureアンカー×コース過去実データベイズ補正 馬券内（複勝圏）EVランキングエンジン (`place-ev`)**・**デュアル推論モード（オッズ完全非参照 Pure ML ⇄ 履歴充実度連動・条件付き Benter 市場統合）**・**脱コモディティAI・市場ハック6施策スイート（当日馬場バイアス / 大衆AI逆張り / 制裁・不利備考PIT / 時系列オッズ防衛 / 展開相関MC連勝式 / 超効率市場選別ゲート + 個別ON/OFF・Ablation廃止判定基盤）**・**当日先行確定レース自動同期 (`--sync-intraday`) & WIN5専用期待値シミュレーター（大衆AI逆張り5次元厳密フォーメーション最適化 & 土日比較）**・**2021年8月以降のJRA過去全レース再開対応クローラー & 貪欲集合被覆スマート血統クローラー (`crawl-pedigrees`) & 高速インメモリ PIT 特徴量ストア**・**当日全レース高EV歪みスクリーナー (`scan-day`) & 連勝式実オッズ歪み検知 & 混戦度別自動フォーメーション**・**実戦ベット台帳（自動精算スコアボード）**・**2段階 AI 自動レース回顧 & ゼロリーク次走反省フィードバック閉ループ**と **Gemini Interactions API / Decisions API** を統合したハイブリッド競馬予測・投資意思決定 AI システム（`v1.12.0`）。

## アーキテクチャ概要

本プロジェクトは「市場オッズから独立した30次元ファンダメンタル勝率・期待値（EV）算出」「Stern (1990) ガンマ減衰補正付き連勝式確率・合成市場オッズ評価・ダッチング配分」と「Gemini による定性展開推論・投資可否ゲート・買えるオッズ帯（Playable EV）ガードレール」を統合するハイブリッド構成を採用しています。

1. **データ基盤・Kaggle 4テーブル統合 / HTML 取得層 (`src/keiba_ai/data/`)**
   - **Kaggle JRA 4テーブル統合 & ゼロリーク特徴量 ETL (`kaggle_importer.py`)**: `kagglehub` を用いて公開 JRA データセット（`takamotoki/jra-horse-racing-dataset`）の **①レース結果 (`race_result.csv`)・②公式確定払戻 (`odds.csv`)・③ラップタイム (`laptime.csv`)・④コーナー通過順隊列 (`corner_passing_order.csv`)** を時系列正規化 `race_id` で自動突合。奇数100m距離（1700m/2500m等）の初手1F補正による600m換算ペース差や JRA 隊列記号 `(*a,b,c)` からの外回し並走ロス深度を抽出し、DuckDB ウィンドウ関数（`PRECEDING` / `LAG`）により当該レース情報を一切リークさせず26次元相当の過去走特徴量を高速生成
   - **日本語・英語 CSV 自動正規化 & スレッドセーフ DuckDB (`repository.py`)**: 出走表（`race_entries`）および公式確定払戻（`race_payouts`）を **Pydantic v2** で検証し、`RLock` + カーソル分離によりマルチスレッド環境でも安全に **DuckDB** へ冪等格納
   - **2021年8月以降の JRA 過去全レース再開対応クローラー & 当日先行確定R自動同期 (`crawler.py`, `scraper.py`, `feature_store.py`, `pipeline.py`)**: `EUC-JP` / `CP932` / `UTF-8` 自動判定および `<br>` / `<ul><li>` 複数行払戻（複勝・ワイド・同着を含む全7券種）・ラップ・コーナー外回し深度・制裁/不利備考（`realized_incident_note`）抽出に対応。さらに `live-race` / `scan-day` / `win5` 実行時に当日の未取込・確定済み先行レースを自動同期（`sync_intraday_prior_results`）し、当日馬場バイアス・台帳精算・自動回顧をワンクリック更新
2. **定量予測・デュアル推論（Pure ML / Benter）・脱コモディティAI市場ハック & WIN5最適化層 (`src/keiba_ai/ml/`, `src/keiba_ai/alpha/`, `src/keiba_ai/win5/`)**
   - **41次元 LightGBM Binary × LambdaMART アンサンブル + デュアル確率較正 (`predictor.py`, `trainer.py`)**: オッズを特徴量から完全除外した **41次元特徴量**（スピード・上がり・前走上がり3F順位率・直近3走上がり2位内率・父/母父条件別経験ベイズ勝率・父上がり優位指数・対レース上がり優位・ハイ/スローペース耐性・3角進出度・前走外回しロス・芝/ダ区分・馬場含水悪化度・小回り/大箱コース形状・小回り内枠×先行バイアス・調教師勝率・馬齢・牝馬フラグ等）を用い、①1着特化の二値分類モデルと ②全着順序列から学習する **LambdaMART (`lambdarank`) モデル** を並列学習（旧36次元モデルとのスライス後方互換も維持）。前日オッズ未確定時や穴馬発掘に強い **Pure ML モード (`--score-mode pure`)** と確定オッズ統合 **Benter モード (`--score-mode benter`)** を自在に切替でき、`市場人気順 - 純粋ML順位`（`rank_divergence`）から大衆過小評価の穴馬シグナルを自動抽出
   - **脱コモディティAI・市場ハック6施策 & 個別ON/OFF・Ablation廃止判定基盤 (`alpha/engine.py`, `alpha/ablation.py`)**: ①当日リアルタイム馬場バイアス適応（`intraday_bias`）・②大衆AIプロキシ過剰人気トラップ排除＆非混雑アルファ抽出（`crowd_shield`・1,087R Ablation検証に基づき既定OFF）・③前走制裁/不利備考PIT＆条件替わり触媒（`trouble_notes`）・④時系列オッズ履歴スマートマネー検知＆直前AIボット縮小保守補正（`odds_momentum`）・⑤先行圧×当日脚質ドリフト連動モンテカルロ連勝式（`pace_exotics`）・⑥超効率市場ケン＆カオス選別ゲート（`selectivity_gate`）を実装。全6施策を `.env`・CLI・Web UI で個別に ON/OFF でき、`keiba-ai ablation` により貢献度の低い施策を定量判定していつでも廃止可能（有効5施策構成で未知1,087R複合ROI **`167.89%`** を達成）
   - **WIN5 専用期待値シミュレーター & 大衆AI逆張りフォーメーション最適化 (`win5/engine.py`)**: JRA WIN5 対象5鞍を発走時刻順に自動特定し、70%還元率（+キャリーオーバー）および法定6億円上限のもとで5次元累積テンソルから予算内最適フォーメーションを厳密探索。土曜 vs 日曜の2開催日定量期待値比較（`--compare-date`）にも対応
   - **Stern × 展開連動モンテカルロ連勝式テンソルエンジン & 混戦度別フォーメーション配分 (`exotic.py`)**: 解析的 Stern テンソルと潜在ペース乱数・構造的ペースドリフトによる 5,000 回モンテカルロ模擬レースを統合し、ハイペース崩壊時の差し・追込セット台頭（展開共分散）を捕捉。さらに勝率シャノン・エントロピー（混戦度）と純粋ML市場乖離から「1強・軸固定流し」「穴妙味・複勝&ワイド狙撃」「大混戦・ワイド&馬連BOX」を自動分岐し、JRA 100円単位の購入シートを算出
3. **単勝・複合馬券・ウォークフォワード時系列バックテスト層 (`src/keiba_ai/backtest/`)**
   - JRA **100円単位購入ルール・公式確定払戻金テーブル** に準拠した単勝バックテスト（`run_backtest`）、複合馬券マルチチケット・バックテスト（`run_exotic_backtest`）、Expanding-Window ウォークフォワード検証（`run_walk_forward_backtest`）、および6施策別の単体ON / Leave-One-Out 比較（`run_ablation_study`）を実装
4. **定性推論・意思決定層 & 2段階 AI 自動回顧・反省フィードバック層 (`src/keiba_ai/gemini/`, `src/keiba_ai/review/`)**
   - **参戦判定ゲート (`gemini-decision-1` / Decisions API `v1beta`)**: 0出力トークンで参戦推奨確率（`noul`）と想定ペース（`choice`）を較正判定。超人気薄外れ値の単勝ノイズを除外する **Playable EV フィルタ（`odds <= 40.0` かつ `win_prob >= 4%`）** および **超効率市場選別ゲート（`effective_min_ev`）** と組み合わせ、期待値の薄いレースを自動見送り（「ケン」判定）
   - **買い目ポートフォリオ合成 (Interactions API `v1` Structured Output + 自動サニタイズ & フェイルオーバー)**: 36次元特徴量・単勝EV・Stern 補正合成EV・市場ハックタグを入力コンテキストに統合し、`gemini-4-carbon` から無料枠制限（429）や高負荷（503）時は `gemini-4-hydrogen` → `gemini-3.5-flash-lite` / `gemini-3.5-flash` へ自動切替。幻覚馬番の自動サニタイズと配分比率100%正規化バリデータを備えた推奨買い目を生成
   - **2段階 AI 自動レース回顧 & ゼロリーク次走フィードバックループ (`review/engine.py`)**: 事前予想スナップショット（`prediction_snapshots`）と確定実績テレメトリ（前後半ペース差・3〜4角外回しロス・上がり優位度・枠順/脚質バイアス・物理的不利備考）を結果取込時に即時突合し、APIコスト0で敗因分類・**次走妙味馬 (`next_out_value`)**・**次走過剰人気警戒馬 (`overbet_trap`)** を抽出。実戦台帳登録レースでは自動で Gemini Interactions API 深掘り回顧とコース別反省ルール（`course_lesson`）へ昇格し、次回出走時（`source_race_id < target_race_id`・2走以内）の Gemini プロンプト自動注入と上限付き微小EV補正（ON/OFF可）へ循環反映
5. **ローカル Web クオンツダッシュボード & 実戦自動精算ベット台帳 (`src/keiba_ai/web/`, `bet_ledger`) & Pureアンカー馬券内EV (`ml/place_ev.py`)**
   - 外部フレームワーク依存なしの軽量 HTTP/JSON サーバー（`/`, `/api/races`, `/api/predict`, `/api/place-ev`, `/api/win5`, `/api/sync-intraday`, `/api/ablation`, `/api/portfolio`, `/api/market-odds`, `/api/ledger`, `/api/reviews`, `/api/review-race`, `/api/walk-forward`, `/api/crawl-status`, `/api/crawl-batch` 等）により、**馬券内EVランキング & コース傾向ベイズ可視化**・**先行確定R自動同期**・**WIN5逆張り最適化&土日比較パネル**・**市場ハック6施策のリアルタイムON/OFF切替**・**総予算からの JRA 100円単位購入シート自動配分**・**ワンクリック台帳記録 & 自動払戻精算・自動回顧** をブラウザ上で一括運用可能

## 大規模 JRA 実データ・ウォークフォワード検証実績 (`v1.0.0`)

Kaggle JRA 公式データセット（`2018-01`〜`2021-07` 平地競走 **11,929 レース / 165,896 出走 / 確定払戻 131,346 件**）に対し、初期40%を学習起点として半年単位で学習ウィンドウを段階拡大する **4-Fold Expanding-Window ウォークフォワード検証（未知テスト計 7,157 レース）** を実施した実績値（`EV >= 1.05`・フラクショナル・ケリー基準）は以下の通りです。

| 検証指標 | 単勝 (Single-Win) | 5券種複合 (単・複・ワイド・馬連・三連複) |
| :--- | :---: | :---: |
| **未知評価レース総数** | 7,157 R (4期間合計) | 7,157 R (4期間合計) |
| **通算回収率 (Overall Kelly ROI)** | **`142.04%`** (`+¥8,660`) | **`108.41%`** (`+¥5,840`) |
| **黒字達成期間数 (Profitable Folds)** | **3 / 4 期間** | **3 / 4 期間** |

## ディレクトリ構成

```text
keiba-ai_with_gemini/
├── .env.example                          # 環境変数テンプレート（市場ハック6施策個別ON/OFFフラグ含む）
├── .github/workflows/
│   ├── ci.yml                            # CI & 作業ブランチ→develop 自動PR作成・自動マージ
│   └── release.yml                       # develop→main 自動昇格 & GitHub Release 自動発行
├── CHANGELOG.md                          # バージョン別変更履歴・定量検証エビデンス
├── LICENSE                               # MIT License
├── data/sample/
│   ├── sample_entries.csv                # 予想用サンプル出馬表 CSV
│   ├── sample_historical_results.csv     # 学習・バックテスト用サンプル過去確定結果 CSV
│   ├── sample_historical_payouts.csv     # 複合馬券精算検証用サンプル確定払戻 CSV
│   ├── sample_shutuba.html               # HTML インポート検証用サンプル出馬表
│   └── sample_race_result.html           # 確定レース結果・払戻金 HTML インポート検証用サンプル
├── pyproject.toml                        # パッケージ依存関係・CLI エントリ・Ruff(S)・Mypy・Pytest 設定
├── src/keiba_ai/
│   ├── __main__.py                       # 統合 CLI (keiba-ai: predict / win5 / sync-intraday / ablation / train / backtest / live-race / scan-day / review-race / serve 等)
│   ├── config.py                         # 環境変数ローダー（SecretStr APIキー保護 & Alpha 6施策個別フラグ）
│   ├── schemas.py                        # Pydantic v2 ドメインモデル定義（配分比率100%自動正規化）
│   ├── pipeline.py                       # ハイブリッド推論オーケストレーター（先行R自動同期・市場ハック6施策・回顧FB反映）
│   ├── alpha/
│   │   ├── engine.py                     # 脱コモディティAI・市場ハック6施策エンジン（ゼロリークPIT設計）
│   │   └── ablation.py                   # 施策別単体ON / Leave-One-Out ROI検証 & 自動廃止候補判定
│   ├── win5/
│   │   └── engine.py                     # WIN5期待値シミュレーター・5次元厳密フォーメーション最適化・土日比較
│   ├── data/
│   │   ├── crawler.py                    # 2021年8月〜現在 JRA過去全レース再開対応・レート制限クローラー
│   │   ├── feature_store.py              # DuckDB ポイント・イン・タイム特徴量自動補完ストア
│   │   ├── kaggle_importer.py            # Kaggle JRA 4テーブル統合（結果・払戻・ラップ・通過順）ETL
│   │   ├── repository.py                 # DuckDB 出走表・払戻・時系列オッズ履歴・テレメトリ・回顧リポジトリ
│   │   └── scraper.py                    # 出馬表 & 全券種払戻・ラップ・隊列・制裁不利 HTML パーサー
│   ├── ml/
│   │   ├── predictor.py                  # 41次元展開・開催場統合特徴量生成・アンサンブル推論器
│   │   ├── trainer.py                    # 時系列分割 + Plackett-Luce / Benter / Stern 3段階最尤較正トレーナー
│   │   ├── place_ev.py                   # Pureアンカー×コース過去実データ ベイズ補正 馬券内EVランキングエンジン
│   │   └── exotic.py                     # Stern/展開相関MC 連勝式確率テンソル・合成EV・ダッチング計算
│   ├── backtest/
│   │   ├── simulator.py                  # 単勝 & 公式払戻マルチ券種 ROI バックテスター
│   │   └── walk_forward.py               # Expanding-Window ウォークフォワード時系列検証
│   ├── review/engine.py                  # 2段階AI自動回顧（定量テレメトリ突合 + Gemini深掘り）& 次走FB注入エンジン
│   ├── gemini/analyzer.py                # Gemini Decisions / Interactions API アナライザー & サニタイザー
│   └── web/server.py                     # ローカル Web クオンツダッシュボード & REST API
└── tests/                                # ユニット・統合テストスイート (57 tests)
```

## セットアップ手順

```powershell
Copy-Item .env.example .env
# .env 内の GEMINI_API_KEY を設定（Git追跡対象外）

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## CLI 実行方法

### 1. Web クオンツダッシュボードの起動 (`serve`)

```powershell
.\.venv\Scripts\python.exe -m keiba_ai serve --port 8000
# ブラウザで http://127.0.0.1:8000 を開く
```

### 2. Kaggle JRA 4テーブル自動統合・26次元モデル学習・未知レース検証

```powershell
# Kaggle JRA 4テーブル（結果 + odds.csv + laptime.csv + corner_passing_order.csv）を 12,000 レース規模で一括登録
.\.venv\Scripts\python.exe -m keiba_ai import-kaggle --lookback-date 2016-01-01 --since-date 2018-01-01 --max-races 12000

# 前半75%（9,000レース）で 30次元 LightGBM Binary × LambdaMART アンサンブルを時系列学習・保存
.\.venv\Scripts\python.exe -m keiba_ai train --skip-ingest --rounds 120

# 学習未使用の後半25%未知レース (--split val: 3,000レース) で単勝 / 5券種複合バックテスト
.\.venv\Scripts\python.exe -m keiba_ai backtest --skip-ingest --split val --strategy kelly
.\.venv\Scripts\python.exe -m keiba_ai backtest-exotic --skip-ingest --split val --strategy kelly --bet-types "単勝,複勝,ワイド,馬連,三連複"

# 複数期間（例: 4期間 Expanding-Window）にわたるウォークフォワード時系列検証
.\.venv\Scripts\python.exe -m keiba_ai walk-forward --skip-ingest --folds 4 --strategy kelly

# 学習済み LightGBM の26次元ドメイン特徴量重要度（Gain %）と較正パラメータを確認
.\.venv\Scripts\python.exe -m keiba_ai feature-importance
```

### 3. 出馬表・確定結果 HTML / 最小 CSV の取込 (`import-html` / `import-result-html` / `enrich`)・レース推論 (`predict`)

```powershell
# 【レース当日ワンクリック運用】開催日レース一覧確認 / 後半戦お宝高EV一括スキャン / 1レース直結予想 & 100円シート生成
.\.venv\Scripts\python.exe -m keiba_ai live-races --date 2026-12-12
.\.venv\Scripts\python.exe -m keiba_ai scan-day --date 2026-12-12 --min-race 9 --max-race 12
.\.venv\Scripts\python.exe -m keiba_ai live-race --race 202609050311 --budget 5000 --mode formation --dry-run

# 生出馬表 HTML（または --url）を DuckDB 過去走履歴で30特徴量自動補完しながら取込
.\.venv\Scripts\python.exe -m keiba_ai import-html --html data/sample/sample_shutuba.html --race-id 202612280611

# 2021年8月以降の JRA 過去全レースをレート制限・チェックポイント再開対応で段階取得（逆順バックフィル後は rebuild-features でPIT再構築可能）
.\.venv\Scripts\python.exe -m keiba_ai crawl-history --start-date 2026-10-01 --max-races 100 --interval 2.0
# 貪欲集合被覆により shutuba_past.html から最小HTTP負荷で血統マスタを一括収集 -> 全レース高速PIT再構築
.\.venv\Scripts\python.exe -m keiba_ai crawl-pedigrees --since-date 2024-01-01 --min-uncovered 4 --interval 1.5
.\.venv\Scripts\python.exe -m keiba_ai rebuild-features --since 2024
.\.venv\Scripts\python.exe -m keiba_ai crawl-status

# レース確定後の結果・払戻金 HTML（または --url）を単発で DuckDB へ還流
.\.venv\Scripts\python.exe -m keiba_ai import-result-html --html data/sample/sample_race_result.html --race-id 202612280611

# 馬番・馬名・騎手・オッズのみの最小 CSV でも過去走30特徴量を自動補完して即推論（--score-mode pure でオッズ完全非参照推論）
.\.venv\Scripts\python.exe -m keiba_ai predict --race-id 202612280611 --skip-ingest --dry-run
.\.venv\Scripts\python.exe -m keiba_ai predict --race-id 202612280611 --skip-ingest --dry-run --score-mode pure
.\.venv\Scripts\python.exe -m keiba_ai enrich --race-id 202612280611
# 発走前の連勝式実オッズ登録 -> 100円単位購入シートの実戦台帳記録 -> 確定結果取込で自動精算
.\.venv\Scripts\python.exe -m keiba_ai import-odds --race-id 202612280611 --odds "馬連1-4=9.8,ワイド1-4=3.9-4.5"
.\.venv\Scripts\python.exe -m keiba_ai ledger-record --race-id 202612280611 --budget 5000 --mode formation
.\.venv\Scripts\python.exe -m keiba_ai ledger-status
```

### 4. 市場ハック6施策の効果検証・廃止候補判定 (`ablation`) & 個別ON/OFF

```powershell
# 未知ホールドアウト期間 (--split val) で全6施策の単体ON・全ON・1施策ずつ除外(Leave-One-Out)を一括比較し、継続推奨/廃止候補を自動判定
.\.venv\Scripts\python.exe -m keiba_ai ablation --skip-ingest --split val --strategy kelly

# 特定施策のみ一時無効化、または特定施策のみ有効化して推論・バックテストを実行
.\.venv\Scripts\python.exe -m keiba_ai predict --race-id 202612280611 --skip-ingest --dry-run --disable-alpha odds_momentum,selectivity_gate
.\.venv\Scripts\python.exe -m keiba_ai backtest --skip-ingest --split val --only-alpha intraday_bias,crowd_shield,trouble_notes

# 一定期間試して効果がない施策を恒久廃止する場合は .env の該当フラグを false に変更するだけ
# 例: KEIBA_ALPHA_ODDS_MOMENTUM=false
```

### 5. WIN5 専用期待値シミュレーター・土日比較 (`win5`) & 当日先行確定R自動同期 (`sync-intraday`)

```powershell
# 単日の WIN5 対象5鞍自動特定 + 先行確定R自動同期 + 予算内5次元厳密フォーメーション算出
.\.venv\Scripts\python.exe -m keiba_ai win5 --date 2026-12-20 --budget 6000 --strategy-mode ev_anti_crowd

# 土曜 vs 日曜の WIN5 構造的期待値・魅力度スコアを定量比較（どちらに資金集中すべきか自動判定）
.\.venv\Scripts\python.exe -m keiba_ai win5 --date 2026-12-19 --compare-date 2026-12-20 --budget 6000

# live-race / scan-day / win5 は既定で当日の確定済み先行R結果を自動同期 (--no-sync-intraday で省略可)
.\.venv\Scripts\python.exe -m keiba_ai sync-intraday --date 2026-12-20 --before-race 11
```

## 品質検証（Lint / Type Check / Test）

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m mypy src tests
.\.venv\Scripts\python.exe -m pytest -v
```

## ブランチ運用ルール & 自動マージ CI/CD・ライセンス

- `main`: 安定版リリースブランチ（直接コミット禁止・GitHub Branch Protection 適用済み）
- `develop`: 開発統合ブランチ（直接コミット禁止・GitHub Branch Protection 適用済み）
- **自動 PR 作成 & 自動マージ運用**:
  - `feat/*`、`fix/*`、`chore/*` ブランチを `git push` すると、`ci.yml` が `ruff`・`mypy`・`pytest`（`lint-and-test`）通過後に **`develop` への Pull Request 自動作成・自動マージ・リモートブランチ自動削除**まで無人実行します。
  - 本番 `main` への昇格および `CHANGELOG.md` 連動の GitHub Release 発行は `gh workflow run release.yml --repo TakahiroOnodera/keiba-ai_with_gemini --ref develop` 1コマンドで自動完結します。
- ライセンス: [MIT License](LICENSE) (`Copyright (c) 2026 TakahiroOnodera`)
