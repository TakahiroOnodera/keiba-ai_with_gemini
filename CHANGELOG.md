# Changelog

本プロジェクトにおける主要なアーキテクチャ刷新・機能追加・定量検証結果の履歴を記録します。

---

## [1.0.0] - 2026-12-11

### 追加 (Added)
- **Web クオンツダッシュボード v1.0 拡張 (`src/keiba_ai/web/server.py`, `src/keiba_ai/ml/exotic.py`)**
  - **ワンクリック予算別・推奨馬券購入シート自動配分 (`POST /api/portfolio`)**: 総予算（例: `¥5,000`）と配分方式（フラクショナル・ケリー / 均等払戻ダッチング）を指定するだけで、対象レースのプラス期待値（単勝 + Stern 連勝式）または Gemini 推奨チケットを JRA 100円単位の即購入可能な金額シートへ自動変換するエンジンおよび UI パネルを追加
  - **ウォークフォワード時系列検証ビジュアライザ (`GET /api/walk-forward`)**: 複数期間 Expanding-Window 検証結果（期間別 単勝ROI / 5券種複合ROI / 1位的中率）を SVG チャートおよび期間別テーブルとしてダッシュボード上で即時描画（`models/*.wf.json` キャッシュ連携対応）
- **オープンソース公開整備**: MIT ライセンス (`LICENSE`) および `CHANGELOG.md` を追加

---

## [0.9.5] - 2026-12-11

### 追加・強化 (Added & Hardened)
- **Gemini プロンプト 30特徴量化 & ガードレール強化 (`analyzer.py`, `pipeline.py`, `schemas.py`)**
  - 開催場形状・馬場含水・内枠バイアス・展開耐性・外回しロスおよび Stern ($\gamma$) 合成EVを Gemini 推論コンテキストへ統合
  - 超人気薄外れ値による誤参戦を防ぐ **Playable EV フィルタ**（`odds <= 40.0` かつ `win_prob >= 4%`）を導入
  - 存在しない馬番を含む買い目の自動サニタイズ、および `allocation_pct` 合計 100% 自動正規化バリデータを実装
- **確定レース結果 HTML インポーター (`scraper.py`, `import-result-html`, `POST /api/import-result-url`)**
  - 2021年8月以降の最新レース確定結果 HTML から実績スピード指数・上がり優位・脚質・確定着順を抽出し、DuckDB 特徴量ストアへ自動還流するパイプラインを追加
- **静的型検査・セキュリティ Lint (`pyproject.toml`, `.github/workflows/ci.yml`)**
  - `mypy src tests`、Ruff Bandit セキュリティ検査 (`S`)、および `[project.scripts]` (`keiba-ai`) を導入

---

## [0.9.0] - 2026-12-11

### 追加 (Added)
- **30次元ドメイン特徴量への拡張 (`predictor.py`)**
  - 開催場×馬場×枠順相互作用（`is_turf`, `track_moisture_code`, `course_tightness`, `inside_rail_advantage`）を追加し、26次元から30次元へ拡張
- **Expanding-Window ウォークフォワード時系列検証基盤 (`backtest/walk_forward.py`, `walk-forward` CLI)**
  - **JRA 実データ 11,929 レース（2018-01〜2021-07）・未知評価 7,157 レース（4期間）検証結果**:
    - 単勝通算 Kelly ROI: **`142.04%`**（純利益 `+¥8,660`、4期間中3期間で黒字）
    - 5券種複合（単勝・複勝・ワイド・馬連・三連複）通算 Kelly ROI: **`108.41%`**（純利益 `+¥5,840`、4期間中3期間で黒字）

---

## [0.8.0] - 2026-12-11

### 追加 (Added)
- **DuckDB ローカル特徴量ストア (`data/feature_store.py`, `enrich` CLI, `POST /api/enrich`)**
  - 当該レースより前（`race_id < target`）の過去走履歴・騎手成績（経験ベイズ縮小推定）から特徴量を手作業ゼロで自動補完する Point-in-Time Feature Store を実装

---

## [0.7.0] - 2026-12-11

### 追加 (Added)
- **LightGBM Binary × LambdaMART (`lambdarank`) デュアル・アンサンブル & 3段階最尤較正 (`trainer.py`, `predictor.py`)**
  - 1着二値分類モデルと全着順序列学習モデルを並列学習し、較正分割上で (1) Plackett-Luce 上位3着順序尤度重み、(2) Bill Benter $(\alpha, \beta)$、(3) Stern $\gamma$ を3段階最尤推定

---

## [0.6.0] - 2026-12-11

### 追加 (Added)
- **ラップタイム & コーナー通過順隊列 ETL (`kaggle_importer.py`)**
  - 奇数100m距離（1700m/2100m/2500m等）の初手1F補正による600m換算ペース差、および JRA 隊列記号 `(*1,2)4(3,7)` からの外回し距離ロス深度パーサーを実装（19次元→26次元へ拡張）

---

## [0.5.0] - 2026-12-11

### 追加 (Added)
- **JRA 公式確定払戻テーブル統合 & Stern (1990) 3次元連勝式確率テンソルエンジン (`exotic.py`, `simulator.py`)**
  - `odds.csv` 全7券種・同着対応払戻取込と Stern ($\hat{\gamma} \approx 0.77$) 減衰補正により、Harville ($\gamma=1.0$) の人気馬2・3着過大評価バイアスを解消するマルチ券種バックテスターを実装

---

## [0.1.0 - 0.4.0] - 2026-12-10

### 追加 (Added)
- 初期コアアーキテクチャ構築: DuckDB リポジトリ、出馬表 HTML スクレイパー、Kaggle JRA ゼロリーク ETL、Bill Benter ロジット較正、Gemini Decisions API (`gemini-decision-1`) + Interactions API (`gemini-4-carbon` 等自動フェイルオーバー)、ローカル Web クオンツダッシュボード、GitHub Actions CI & ブランチ保護設定
