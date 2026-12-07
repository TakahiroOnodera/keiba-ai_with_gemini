# keiba-ai_with_gemini

LightGBM 定量予測モデル・ROIバックテスト基盤と **Gemini Interactions API / Decisions API** を統合したハイブリッド競馬予測・投資意思決定 AI システム。

## アーキテクチャ概要

本プロジェクトは「市場オッズから独立したファンダメンタル勝率・期待値（EV）算出」と「定性的な展開・馬場推論および投資可否ゲート」を分離・統合するハイブリッド構成を採用しています。

1. **データ基盤層 (`src/keiba_ai/data/`)**
   - **日本語・英語 CSV 自動正規化**: 標準英語カラムに加え、国内競馬データで一般的な日本語ヘッダー（`レースID`, `馬番`, `単勝オッズ`, `上がり3F`, `スピード指数`, `脚質` (`逃げ`/`先行`/`差し`/`追込`), `着順` 等）を自動マッピングし **Pydantic v2** で厳密検証
   - **DuckDB** によるローカルカラムナ分析データベースへの冪等（Idempotent）格納・高速クエリ
2. **定量予測・学習層 (`src/keiba_ai/ml/`)**
   - **レース内相対特徴量エンジニアリング**: オッズによる市場追従（過学習）を防ぐためオッズを説明変数から除外し、レース内相対Zスコア（スピード指数・上がり3F）、平均斤量差、逃げ・先行馬比率（ペース負荷指標）の8次元特徴量を生成
   - **時系列分割 LightGBM 学習 (`trainer.py`)**: 同一レース内のデータリークを防ぐレース単位の時系列ホールドアウト分割により LightGBM 二値分類モデルを学習・評価（LogLoss / Brier Score / Top-1 的中率）
3. **バックテスト・資金管理層 (`src/keiba_ai/backtest/`)**
   - JRA の **100円単位購入・払戻計算ルール** に準拠した単勝バリュー投資シミュレーター
   - 定額投資（`flat`）および上限キャップ付き **フラクショナル・ケリー基準（`kelly`）** による回収率（ROI）・純損益・最大ドローダウンを算出
4. **定性推論・意思決定層 (`src/keiba_ai/gemini/`)**
   - **参戦判定ゲート (`gemini-decision-1` / Decisions API `v1beta`)**: 0出力トークンで参戦推奨確率（`noul`）と想定ペース（`choice`）を較正判定し、期待値の薄いレースを自動見送り（「ケン」判定による資金・トークン保護）
   - **買い目ポートフォリオ合成 (Interactions API `v1` Structured Output + 自動フェイルオーバー)**: プライマリモデル `gemini-4-carbon`（有料枠有効時に自動使用）から、無料枠制限（429）や一時的高負荷（503）発生時には `gemini-4-hydrogen` → `gemini-3.5-flash-lite` 群へ自動フェイルオーバーし、Pydantic JSON Schema に厳密準拠した展開分析と資金配分（合計100%）付き推奨買い目を出力

## ディレクトリ構成

```text
keiba-ai_with_gemini/
├── .env.example                          # 環境変数テンプレート
├── .github/workflows/ci.yml              # GitHub Actions CI (uv + ruff + pytest)
├── data/sample/
│   ├── sample_entries.csv                # 予想用サンプル出馬表 CSV
│   └── sample_historical_results.csv     # 学習・バックテスト用サンプル過去確定結果 CSV
├── pyproject.toml                        # パッケージ依存関係・Ruff・Pytest 設定
├── src/keiba_ai/
│   ├── __main__.py                       # 統合 CLI (predict / train / backtest)
│   ├── config.py                         # 環境変数ローダー（SecretStr による API キー保護）
│   ├── schemas.py                        # Pydantic ドメインモデル定義
│   ├── pipeline.py                       # ハイブリッド推論オーケストレーター
│   ├── data/repository.py                # DuckDB + 日本語/英語 CSV 正規化リポジトリ
│   ├── ml/
│   │   ├── predictor.py                  # 相対特徴量生成・LightGBM 推論器
│   │   └── trainer.py                    # レース単位時系列分割トレーナー
│   ├── backtest/simulator.py             # 定額・ケリー基準 ROI バックテスター
│   └── gemini/analyzer.py                # Gemini Decisions / Interactions API アナライザー
└── tests/                                # ユニット・統合テストスイート
```

## セットアップ手順

### 1. 環境変数の設定

`.env.example` を `.env` にコピーし、Google AI Studio で取得した `GEMINI_API_KEY` を設定します（`.env` は Git 管理対象外です）。

```powershell
Copy-Item .env.example .env
# .env 内の GEMINI_API_KEY を設定
```

### 2. 仮想環境の構築と依存パッケージのインストール

`uv` を使用する場合:

```powershell
uv sync --all-extras --dev
```

標準の `venv` + `pip` を使用する場合:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## CLI 実行方法

### 1. LightGBM モデルの学習 (`train`)

```powershell
.\.venv\Scripts\python.exe -m keiba_ai train --csv data/sample/sample_historical_results.csv --model-out models/lgbm_win.txt
```

### 2. 回収率・ドローダウンのバックテスト (`backtest`)

```powershell
# フラクショナル・ケリー基準でのシミュレーション
.\.venv\Scripts\python.exe -m keiba_ai backtest --csv data/sample/sample_historical_results.csv --model-file models/lgbm_win.txt --strategy kelly
```

### 3. レース予想・買い目生成 (`predict`)

```powershell
# ドライラン（API キー不要・ローカル定量 EV スコアリングのみ）
.\.venv\Scripts\python.exe -m keiba_ai predict --csv data/sample/sample_entries.csv --race-id 202612270611 --dry-run

# フル推論（Gemini Decision 1 参戦ゲート + Gemini 4 Hydrogen / Carbon 構造化買い目生成）
.\.venv\Scripts\python.exe -m keiba_ai predict --csv data/sample/sample_entries.csv --race-id 202612270611 --gemini-model gemini-4-carbon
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
