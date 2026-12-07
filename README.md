# keiba-ai_with_gemini

LightGBM 等の定量機械学習モデルと **Gemini Interactions API / Decisions API** を統合したハイブリッド競馬予測・投資意思決定 AI 基盤。

## アーキテクチャ概要

本プロジェクトは「定量的な期待値（Expected Value）算出」と「定性的な展開・馬場推論および投資可否ゲート」を分離・統合する3層ハイブリッド構成を採用しています。

1. **データ基盤層 (`src/keiba_ai/data/`)**
   - **Pydantic v2** による出馬表・過去走 CSV データの厳密なスキーマ検証・正規化
   - **DuckDB** によるローカルカラムナ分析データベースへの冪等（Idempotent）格納・高速クエリ
2. **定量予測層 (`src/keiba_ai/ml/`)**
   - **LightGBM** 二値分類モデル（および初期コールドスタート用標準化ロジットベースライン）による各馬の推定勝率算出
   - 単勝オッズとの積による単勝期待値（`EV = 推定勝率 × オッズ`）の定量評価
3. **定性推論・意思決定層 (`src/keiba_ai/gemini/`)**
   - **参戦判定ゲート (`gemini-decision-1` / Decisions API `v1beta`)**: 0出力トークンで参戦推奨確率（`noul`）と想定ペース（`choice`）を較正判定し、期待値の薄いレースを自動見送り（「ケン」判定による資金・トークン保護）
   - **買い目ポートフォリオ合成 (`gemini-4-hydrogen` / Interactions API `v1` Structured Output)**: 定量EVと脚質・馬場・陣営コメントを統合し、Pydantic スキーマに厳密準拠した展開分析と資金配分（合計100%）付き推奨買い目を出力

## ディレクトリ構成

```text
keiba-ai_with_gemini/
├── .env.example                  # 環境変数テンプレート
├── .github/workflows/ci.yml      # GitHub Actions CI (uv + ruff + pytest)
├── data/sample/                  # 動作確認・テスト用サンプル出馬表 CSV
├── pyproject.toml                # パッケージ依存関係・Ruff・Pytest 設定
├── src/keiba_ai/
│   ├── __main__.py               # CLI エントリポイント
│   ├── config.py                 # 環境変数ローダー（SecretStr による API キー保護）
│   ├── schemas.py                # Pydantic ドメインモデル定義
│   ├── pipeline.py               # ハイブリッド推論オーケストレーター
│   ├── data/repository.py        # DuckDB + Pydantic v2 リポジトリ
│   ├── ml/predictor.py           # LightGBM 定量スコアリング・学習基盤
│   └── gemini/analyzer.py        # Gemini Decisions / Interactions API アナライザー
└── tests/                        # ユニット・統合テストスイート
```

## セットアップ手順

### 1. 環境変数の設定

`.env.example` を `.env` にコピーし、Google AI Studio で取得した `GEMINI_API_KEY` を設定します（`.env` は Git 管理対象外です）。

```powershell
Copy-Item .env.example .env
# .env 内の GEMINI_API_KEY を編集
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

## 実行方法

### ドライラン（API キー不要・ローカル定量 EV スコアリングのみ確認）

```powershell
.\.venv\Scripts\python.exe -m keiba_ai --csv data/sample/sample_entries.csv --race-id 202612270611 --dry-run
```

### フル推論（LightGBM 定量 EV + Gemini Decision 1 参戦ゲート + Gemini 4 Hydrogen 買い目生成）

```powershell
.\.venv\Scripts\python.exe -m keiba_ai --csv data/sample/sample_entries.csv --race-id 202612270611
```

## 品質検証（Lint / Test）

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest
```

## ブランチ運用ルール

- `main`: 安定版リリースブランチ（直接コミット禁止）
- `develop`: 開発統合ブランチ（直接コミット禁止）
- 作業時は `feat/*`、`fix/*`、`chore/*` 等の作業ブランチを作成し、Lint・テスト通過後に Pull Request 経由でマージしてください。
