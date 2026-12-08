# keiba-ai_with_gemini

LightGBM 定量予測・Harville 連勝式理論確率・ROIバックテスト基盤と **Gemini Interactions API / Decisions API** を統合したハイブリッド競馬予測・投資意思決定 AI システム。

## アーキテクチャ概要

本プロジェクトは「市場オッズから独立したファンダメンタル勝率・期待値（EV）算出」「Harville 公式による連勝式理論確率・合成オッズ配分」と「Gemini による定性展開推論および投資可否ゲート」を統合するハイブリッド構成を採用しています。

1. **データ基盤・Kaggle / HTML 取得層 (`src/keiba_ai/data/`)**
   - **Kaggle JRA 大規模データ自動取得 & リーク防止特徴量変換 (`kaggle_importer.py`)**: `kagglehub` を用いて公開 JRA データセット（`takamotoki/jra-horse-racing-dataset`）を自動取得し、DuckDB ウィンドウ関数（`ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING`）により当該レースのタイム・上がりを一切リークさせず過去5走履歴のみからスピード指数・平均上がり3F・脚質を高速生成
   - **日本語・英語 CSV 自動正規化 (`repository.py`)**: 標準英語カラムに加え、日本語ヘッダー（`レースID`, `馬番`, `単勝オッズ`, `上がり3F`, `スピード指数`, `脚質`, `着順` 等）を自動マッピングし **Pydantic v2** で検証して **DuckDB** に冪等格納
   - **出馬表 HTML パーサー & レート制限フェッチャー (`scraper.py`)**: `EUC-JP` / `CP932` / `UTF-8` 自動判定に対応し、保存済み HTML または URL から出走表を抽出
2. **定量予測・連勝式理論確率層 (`src/keiba_ai/ml/`)**
   - **19次元ドメイン特徴量 & 時系列分割 LightGBM + Benter 較正 (`predictor.py`, `trainer.py`)**: オッズを特徴量から除外し、レース内相対Zスコア（指数・上がり3F）、斤量対馬体重比、枠順位置、当日馬体重・増減変動幅、前走からの休養日数・好ローテフラグ、芝/ダート別適性、距離帯別適性、騎手直近勝率、調教師直近勝率の **19次元特徴量** で市場独立の勝率を推定し、Benter (1994) 条件付きロジット最尤推定で較正。Gain 寄与率（%）による特徴量重要度出力にも対応
   - **Harville 連勝式エンジン & ダッチング配分 (`exotic.py`)**: 単勝勝率ベクトルから馬単・馬連・ワイド・三連複・三連単の理論的中確率と目標EV達成オッズを導出し、合成オッズおよび100円単位の均等払戻配分を計算
3. **バックテスト・資金管理層 (`src/keiba_ai/backtest/`)**
   - JRA **100円単位購入・払戻ルール** 準拠の単勝バリュー投資シミュレーター（定額 `flat` ／上限キャップ付きフラクショナル・ケリー基準 `kelly`）
4. **定性推論・意思決定層 (`src/keiba_ai/gemini/`)**
   - **参戦判定ゲート (`gemini-decision-1` / Decisions API `v1beta`)**: 0出力トークンで参戦推奨確率（`noul`）と想定ペース（`choice`）を較正判定し、期待値の薄いレースを自動見送り（「ケン」判定）
   - **買い目ポートフォリオ合成 (Interactions API `v1` Structured Output + 自動フェイルオーバー)**: 単勝EVおよび Harville 連勝式理論確率を入力コンテキストに統合し、`gemini-4-carbon`（有料枠有効時）から無料枠制限（429）や高負荷（503）時は `gemini-4-hydrogen` → `gemini-3.5-flash-lite` / `gemini-3.5-flash` へ自動切替して資金配分合計100%の推奨買い目を生成
5. **ローカル Web クオンツダッシュボード (`src/keiba_ai/web/`)**
   - 外部フレームワーク依存なしの軽量 HTTP/JSON サーバーにより、単勝EV・Harville連勝式確率表・Gemini買い目推論・ケリー基準バックテスト結果をブラウザ上でインタラクティブに操作・可視化

## ディレクトリ構成

```text
keiba-ai_with_gemini/
├── .env.example                          # 環境変数テンプレート
├── .github/workflows/ci.yml              # GitHub Actions CI (uv + ruff + pytest)
├── data/sample/
│   ├── sample_entries.csv                # 予想用サンプル出馬表 CSV
│   ├── sample_historical_results.csv     # 学習・バックテスト用サンプル過去確定結果 CSV
│   └── sample_shutuba.html               # HTML インポート検証用サンプル出馬表
├── pyproject.toml                        # パッケージ依存関係・Ruff・Pytest 設定
├── src/keiba_ai/
│   ├── __main__.py                       # 統合 CLI (predict / train / backtest / import-html / dutching / serve)
│   ├── config.py                         # 環境変数ローダー（SecretStr による API キー保護）
│   ├── schemas.py                        # Pydantic ドメインモデル定義
│   ├── pipeline.py                       # ハイブリッド推論オーケストレーター
│   ├── data/
│   │   ├── repository.py                 # DuckDB + 日本語/英語 CSV 正規化リポジトリ
│   │   └── scraper.py                    # EUC-JP/UTF-8 対応 HTML パーサー & レート制限フェッチャー
│   ├── ml/
│   │   ├── predictor.py                  # 相対特徴量生成・LightGBM 推論器
│   │   ├── trainer.py                    # レース単位時系列分割トレーナー
│   │   └── exotic.py                     # Harville 連勝式確率・合成オッズ・ダッチング計算
│   ├── backtest/simulator.py             # 定額・ケリー基準 ROI バックテスター
│   ├── gemini/analyzer.py                # Gemini Decisions / Interactions API アナライザー
│   └── web/server.py                     # ローカル Web クオンツダッシュボード & REST API
└── tests/                                # ユニット・統合テストスイート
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

### 2. 出馬表 HTML のインポート (`import-html`) とレース推論 (`predict`)

```powershell
# ローカル保存 HTML（または --url）を DuckDB に取込
.\.venv\Scripts\python.exe -m keiba_ai import-html --html data/sample/sample_shutuba.html --race-id 202612280611

# 取り込んだレースに対してハイブリッド推論を実行（--dry-run で API 呼び出しなしの高速定量・連勝式分析）
.\.venv\Scripts\python.exe -m keiba_ai predict --race-id 202612280611 --skip-ingest
```

### 3. 合成オッズ・ダッチング資金配分計算 (`dutching`)

```powershell
.\.venv\Scripts\python.exe -m keiba_ai dutching --budget 10000 --odds "単勝5=11.2,馬連3-5=7.5,ワイド5-6=4.8"
```

### 4. Kaggle JRA 実データの自動取得・本格 LightGBM 学習・未知データ検証 (`import-kaggle` / `train` / `backtest`)

```powershell
# Kaggle JRA データセットを自動取得し、直近 3,000 レース分のリーク防止特徴量を生成して DuckDB に一括登録
.\.venv\Scripts\python.exe -m keiba_ai import-kaggle --since-date 2020-01-01 --max-races 3000

# 登録された実レース（前半75%）で LightGBM モデルを学習・保存
.\.venv\Scripts\python.exe -m keiba_ai train --skip-ingest --rounds 120

# 学習に一切使用していない未知の後半25%レース (--split val) で回収率を検証
.\.venv\Scripts\python.exe -m keiba_ai backtest --skip-ingest --split val --strategy kelly

# 学習済み LightGBM の19次元ドメイン特徴量重要度（Gain %）を確認
.\.venv\Scripts\python.exe -m keiba_ai feature-importance
```

## 品質検証（Lint / Test）

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest -v
```

## ブランチ運用ルール

- `main`: 安定版リリースブランチ（直接コミット禁止）
- `develop`: 開発統合ブランチ（直接コミット禁止）
- 作業時は `feat/*`、`fix/*`、`chore/*` 等の作業ブランチを作成し、Lint・テスト通過後に Pull Request 経由でマージしてください。
