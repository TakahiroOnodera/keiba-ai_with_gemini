# Changelog

本プロジェクトにおける主要なアーキテクチャ刷新・機能追加・定量検証結果の履歴を記録します。

---

## [1.12.1] - 2026-12-18

### 修正・改善 (Fixed & Improved)
- **前走上がり3F順位率符号反転バグ修正・枠番5区分バイアス強化・大穴複勝配当較正 (`ml/place_ev.py`)**
  - `prev_last3f_rank_pct`（`1.0=最速1位〜0.0=最下位`）の分類判定が逆転していた不具合を修正し、`>= 0.75` を「前走上がり上位25%」、`< 0.30` を「前走上がり下位」として正しく評価・表示するよう修正
  - 枠番軸を `内枠(1-2枠) / 中内枠(3-4枠) / 中外枠(5-6枠) / 7枠 / 大外8枠` の 5 区分に細分化し、重賞少標本ブレンドから枠番を分離・フルゲート頭数差補正・枠番感応度引上げ (`0.72 * course_weight`) を導入
  - 複勝未発売時の JRA パリミュチュエル複勝票シェア指数 (`p^0.68`) および単勝50倍〜80倍以上の段階的テールガード (`1.65x / 1.45x`) を導入し、大穴の想定複勝オッズ上振れを抑制

---

## [1.12.0] - 2026-12-18

### 追加 (Added)
- **Pureアンカー × コース過去実データ ベイズ補正 馬券内期待値ランキングエンジン (`ml/place_ev.py`, `repository.py`, `schemas.py`)**
  - 標準 Benter 較正による市場予想オッズ追従を回避するため、オッズ完全非参照の Pure ML 単勝確率と市場暗示勝率を対数オッズ空間で混合（`pure_weight=0.75`、均一ダミーオッズ時は自動 `1.0`）した上、JRA 実証複勝上限に基づく大穴テールガード（単勝 70 倍以上を `<= 1.85 * p_mkt` へ抑制）を組み込んだ新エンジンを実装
  - `RaceDataRepository.fetch_prior_course_empirical_stats` により PIT リーク防止境界 (`race_id < target_race_id`) 内で対象コース（標本 60 走未満時は芝/ダ×距離帯フォールバック）と同名重賞（15 走以上でブレンド）の 5 軸（枠帯・季節ブレンド・距離変化・前走上がり順位率・脚質・馬齢）および各馬の厳密同コース成績を集計し Empirical Bayes 平滑化でコース傾向倍率 (`course_fit_multiplier`) を算出
  - Harville + 展開相関 MC による真の 3 着内率と Gumbel-max 8,000 回試行の JRA パリミュチュエル複勝配分シミュレーション（実複勝下限オッズ取得時は加重ブレンド）から `place_expected_value`・推奨 Tier (`S / A / 穴 / B / 見送り / 危険人気`) を決定
- **木曜枠順未確定出馬表の仮馬番非永続サポート & CLI/API/ダッシュボード統合 (`scraper.py`, `pipeline.py`, `__main__.py`, `web/server.py`)**
  - `parse_shutuba_html` / `fetch_live_jra_race_bundle` に `allow_unnumbered_predraw` オプションを追加し、枠順発表前の未確定出馬表 HTML を仮馬番で推論しつつ `race_entries` テーブルを汚さない `execute_place_ev_pipeline` を追加
  - `HybridKeibaPipeline.run_race` で全 `ScoredHorse` へ馬券内 EV 各項目および `HybridPipelineResult.course_profile` を自動付与
  - CLI サブコマンド `keiba-ai place-ev` (`--race`, `--race-id`, `--table` 等) および Web ダッシュボード `POST /api/place-ev`・コース傾向バー (`#courseProfileBar`)・ソート可能な馬券内 EV テーブル・`⚠️危険人気` バッジを追加

---

## [1.11.0] - 2026-12-16

### 追加 (Added)
- **41次元特徴量拡張（上がり3F順位2特徴量 ＋ ゼロリーク血統3特徴量） (`schemas.py`, `predictor.py`, `feature_store.py`, `kaggle_importer.py`)**
  - **上がり3Fレース内相対順位特徴量（2次元・追加HTTP不要）**: `prev_last3f_rank_pct`（前走レース内上がり3F順位パーセンタイル `1.0`=最速1位〜`0.0`=最下位）および `recent3_top2_last3f_rate`（直近最大3走におけるレース内上がり3F・2位以内率を経験ベイズ平滑化 `(k + 0.15) / (n + 1.0)` で算出）を追加
  - **ゼロリーク Point-in-Time 血統特徴量（3次元）**: `sire_cond_win_rate`（父産駒の同一馬場×距離帯における過去勝率・`strength=25.0` 縮小）、`bms_cond_win_rate`（母父産駒の同一馬場×距離帯における過去勝率・`strength=30.0` 縮小）、`sire_closing_kick_avg`（父産駒の同一馬場における過去対レース上がり優位平均・`strength=20.0` 縮小）を追加。全集計を `race_id < target_race_id` に厳密制限し同一レース内産駒の結果リークを完全遮断
- **1R一括血統パーサー & 貪欲集合被覆バックフィルクローラー (`scraper.py`, `crawler.py`, `repository.py`, `pipeline.py`, `__main__.py`)**
  - `parse_shutuba_past_pedigrees` を実装し、`shutuba_past.html` 1ページから出走全頭の（父・馬名・母・母父・馬ID）を1リクエストで一括抽出して DuckDB `horse_pedigrees` テーブルへ保存
  - `crawl-pedigrees` CLI コマンド（`crawl_pedigrees_greedy`）を追加し、既取得レース×出走馬名集合に対して遅延更新マックスヒープによる貪欲集合被覆を実行することで、全レース総当たりの数分の一のリクエスト数で大部分の出走延べ頭数をカバー
  - `execute_live_race_pipeline` にて血統マスタ未登録馬を含む当日レース推論時に自動で `shutuba_past.html` を1回取得・保存して41次元推論を即時実行
- **高速インメモリ1パス PIT 特徴量再構築 & Kaggle `上り` パッチ (`feature_store.py`, `kaggle_importer.py`, `repository.py`)**
  - `rebuild_chronological_features` を従来のレース毎SQL反復から単一パス・インメモリ時系列アキュムレータ＋CSV一括置換（`bulk_replace_entries`）へ刷新し、2万レース規模の再構築を数秒〜十数秒へ高速化
  - `QuantitativePredictor` にて旧36次元 LightGBM ブースターのスライス後方互換推論をサポート

### 定量検証エビデンス (Verified Metrics)
- **血統バックフィル & 高速 PIT 再構築**: `crawl-pedigrees` 901 リクエスト（サーキットブレーカー停止 0）により `2024〜2026` 年の **`12,524` 頭 / 延べ `91,831` 出走 (`68.09%`)** を取得。Kaggle CSV (`165,896` 行) 上がり3F順位パッチ ＋ `2024〜2026` 年 `9,813` レース (`134,872` 出走) 1パス PIT 再構築を 93 秒で完了
- **41次元再学習 & 同一ホールドアウト `1,087` R 対決 (`20,654` 学習R / `1,087` 未知検証R)**:
  - **Benter 勝率1位的中率**: `35.33%` (36D) → **`35.42%`** (41D, `+0.09pt`) / **Pure LogLoss**: `0.2304` (vs 旧 `v1.7.0` `0.2306`) / **NDCG@3**: `0.5300`
  - **新規特徴量 Gain 寄与**: `prev_last3f_rank_pct` が全41特徴量中 **第8位 (`Gain 1.24%`, 144 splits)**、`recent3_top2_last3f_rate` が **第16位 (`0.24%`, 37 splits)**、`sire_cond_win_rate` `0.07%` (25 splits)、`bms_cond_win_rate` `0.01%` (5 splits)、`sire_closing_kick_avg` `0.01%` (4 splits)
  - **5施策有効・複合馬券バックテスト ROI (`1,087`R 未知期間)**:
    - `flat` (定額 1,000円): **`164.07%`** (`+¥37,800`, 56R / 59点 / 的中率 `18.64%` [+1.10pt vs 36D `17.54%`], 馬連 ROI `510.91%`)
    - `kelly` (ケリー基準): **`83.35%`** (41D, 的中率 `61.54%`) vs `81.38%` (36D, 的中率 `58.33%`)

---

## [1.10.2] - 2026-12-15

### 変更 (Changed)
- **実データ 1,087R アブレーション検証に基づく `crowd_shield` デフォルト無効化 & 5施策最適化 (`config.py`, `schemas.py`, `alpha/ablation.py`, `web/server.py`, `.env.example`)**
  - 21,741R 学習モデル・未知ホールドアウト 1,087R 上の Leave-One-Out 検証（`all_enabled` 複合ROI `95.14%` → `without_crowd_shield` 複合ROI **`167.89%`** / 純利益 `+¥38,700`）に基づき、`KEIBA_ALPHA_CROWD_SHIELD`（`enable_crowd_ai_shield`）および Web ダッシュボードの `②大衆AI逆張り` チェックボックスをデフォルト `OFF` に変更（UI・`--only-alpha`・環境変数でいつでも再有効化可能）
  - `run_ablation_study` の廃止推奨判定（`recommended_disable_modules`）にて、複合馬券払戻が存在する場合に複合ROIの単体/LOOマイナス寄与が単勝 delta `0.0` でマスクされないよう判定精度を改善

---

## [1.10.1] - 2026-12-15

### 修正 (Fixed)
- **実学習モデル較正下における WIN5 過剰人気トラップ検知アンカー補正 & モデルパス環境分離 (`win5/engine.py`, `config.py`, `__main__.py`, `web/server.py`)**
  - 単レース LogLoss 最小化で較正された本番 Benter 重み（例：`fund_alpha=0.12`, `market_beta=0.97`）使用時に市場オッズ追従度が強まり、WIN5 エンジンで危険な過剰人気1番人気の期待値乖離が圧縮される事象を修正。`score_mode="benter"` かつ実オッズ存在時に戦略モード（`ev_anti_crowd` / `balanced`）に応じて `pure_win_prob`（オッズ非参照実力値）をアンカー統合し、強市場重み下でも AI・大衆過剰人気トラップを確実に抽出するよう改善
  - `Settings.model_path` および環境変数 `KEIBA_MODEL_PATH` によるモデルパス解決を CLI・Web サーバー全体へ統一し、ローカル学習済みモデル有無に依存しない決定論的テスト分離と高 `market_beta` 回帰テストを追加

---

## [1.10.0] - 2026-12-15

### 追加 (Added)
- **当日先行確定レース結果・ワンクリック自動同期 (`sync_intraday_prior_results`, `--sync-intraday`, `sync-intraday` CLI, `POST /api/sync-intraday`, Web Dashboard)**
  - `live-race`・`scan-day`・`win5` 実行時に、同開催日の未取込・確定済み先行レース結果（タイム・ラップ・4角外回し深度・制裁/不利備考・全7券種払戻）を自動検出し、予想実行前に一括同期する機能を実装（CLI 既定 ON・`--no-sync-intraday` でスキップ可、Web UI チェックボックス既定 ON）
  - 取得済みレースの通信ゼロスキップ、一覧 HTML 上の `result.html` 確定リンク判定および開催場別番号順の早期打切りにより、未発走レースへの無駄なリクエストを排除。同期と同時に **①当日リアルタイム馬場バイアス (`intraday_bias`) 更新・実戦ベット台帳 (`bet_ledger`) 自動精算・2段階AI自動回顧 (`race_reviews`)** までワンクリックで全自動完結
- **WIN5 専用期待値シミュレーター & 大衆AI逆張りフォーメーション最適化・土日比較エンジン (`src/keiba_ai/win5/engine.py`, `win5` CLI, `POST /api/win5`, Web Dashboard)**
  - **WIN5 対象5レース自動特定 (`discover_win5_target_races`)**: 開催日一覧 HTML から発走時刻（`HH:MM`）および WIN5 バッジを抽出し、2場/3場開催を問わず JRA WIN5 対象5鞍（Leg 1〜5）を時系列順で自動特定
  - **大衆 WIN5 支持シェア推定 & 5次元累積テンソル厳密最適化 (`estimate_public_win5_shares`, `optimize_win5_formation`)**: JRA WIN5 還元率（`70.0% + キャリーオーバー加算`）と法定払戻上限（100円あたり `6億円`）を反映し、WIN5特有の1番人気シングル偏重（$m^{1.08}$）と大衆AIプロキシ（`crowd_ai_prob`）から大衆シェアを推定（前日オッズ発売前でも稼働）。5次元累積和テンソルにより予算上限内の全フォーメーション構成（$\prod_{l=1}^5 k_l \le \lfloor \text{Budget}/100 \rfloor$）を近似なしで厳密全探索し、**「抜ける軸は1頭シングル突破・大衆AI過剰人気トラップ/ハンデ荒れ戦は多点網」** を自動構築
  - **2開催日（土曜 vs 日曜）定量 WIN5 期待値比較 (`compare_win5_days`, `--compare-date`)**: 土曜・日曜双方の最適フォーメーションEV・突破率・波乱鞍数・AI人気トラップ数・総合魅力度スコア（0〜100）を横並び比較し、資金を集中すべき開催日（または両日見送り）を定量判定

---

## [1.9.0] - 2026-12-15

### 追加 (Added)
- **脱コモディティAI・市場ハック 6施策スイート (`src/keiba_ai/alpha/engine.py`, `ml/exotic.py`, `data/scraper.py`, `data/repository.py`, `gemini/analyzer.py`, `pipeline.py`)**
  - **① 当日リアルタイム馬場バイアス適応 (`intraday_bias` / `KEIBA_ALPHA_INTRADAY_BIAS`)**: 同開催日・同開催場・同馬場（芝/ダ）で `race_id < target_race_id` の確定済み先行レースのみから内外枠バイアス（`rail_bias_index`）と先行/差しバイアス（`style_bias_index`）を経験ベイズ縮小（`k / (k + 3.0)`）付きでゼロリーク抽出し、後半レースの勝率・EV・展開ドリフトへ動的反映
  - **② 大衆コモディティAIプロキシ逆張りシールド (`crowd_shield` / `KEIBA_ALPHA_CROWD_SHIELD`)**: 一般的な機械学習予想が偏重する表層5指標（スピード指数・上がり3F・騎手勝率・調教師勝率・斤量）のみから「大衆AI想定勝率 (`crowd_ai_prob`)」を構築し、大衆AI上位かつオッズが売れているのに深層36特徴量モデル評価が低い **`🤖AI過剰人気警戒`** トラップ馬を減点・非混雑領域で浮上する **`💎非混雑アルファ`** 馬を加点
  - **③ 前走制裁・物理的不利備考（PIT）＆条件替わり触媒 (`trouble_notes` / `KEIBA_ALPHA_TROUBLE_NOTES`)**: レース結果HTMLの備考・制裁・出来事欄から加害馬（`斜行癖注意`）と被害馬（`進路狭不利` / `道中接触不利` / `落鉄` / `出遅れ` / `発馬躓き`）を識別して `race_telemetry.realized_incident_note` に分離保存（当該走の事前シェルには一切混入させないゼロリーク設計）。次走推論時に直近1走前の不利巻き返しと出馬表メモ触媒（`初ブリンカー`・`去勢明け`・`初ダート`・外回しロス激減等）を統合補正
  - **④ 時系列オッズモメンタム＆直前AIボット縮小ガード (`odds_momentum` / `KEIBA_ALPHA_ODDS_MOMENTUM`)**: 単勝オッズ取得のたびにタイムスタンプ付き履歴（`market_odds_snapshots`）を蓄積し、非人気馬への急激な資金流入（`🔥スマートマネー`）や異常なオッズ急騰（`📉オッズ急騰`）を検知するとともに、締切直前の自動投票ボット集中でオッズ急落しやすい大衆AI人気馬に保守的実効オッズ係数（`effective_odds_factor`）を適用
  - **⑤ 展開相関ドリフト適応型モンテカルロ連勝式 (`pace_exotics` / `KEIBA_ALPHA_PACE_EXOTICS`)**: 出走メンバーの逃げ・先行馬比率と当日脚質バイアスから潜在ペースショックの期待ドリフト（`_infer_structural_pace_drift`）を推定し、「前崩れ時の差し・追込ワンツー」「スロー前残り粘り込み」の連勝式同時突入確率を `generate_top_exotic_candidates` および複合馬券バックテストへ統合
  - **⑥ 超効率市場スルー＆カオス優位選別ゲート (`selectivity_gate` / `KEIBA_ALPHA_SELECTIVITY_GATE`)**: 大衆AI・市場オッズ・純粋MLが1番人気で一致しKL情報量が極小な超効率レースを `hyper_efficient_skip` と判定して要求最小EVを自動引上げ（`+0.08`）し、逆に履歴未成熟・距離ショック・強馬場バイアス等の大衆AI盲点レース（`chaos_alpha_edge`）へ資金を集中
- **全施策の個別 ON/OFF 切替 & 効果検証・廃止判定アブレーション基盤 (`src/keiba_ai/alpha/ablation.py`, `ablation` CLI, `GET /api/ablation`, Web Dashboard)**
  - `.env`（`KEIBA_ALPHA_*=true/false`）、CLI（`--disable-alpha` / `--only-alpha`）、Web ダッシュボードの6施策個別チェックボックスにより、一定期間試して効果がない施策をコード無修正・1設定で即時廃止（無効化）可能
  - `keiba-ai ablation` サブコマンド（および `GET /api/ablation`）を追加し、Baseline（全OFF）・単一施策のみON（6通り）・全施策ON・1施策ずつ除外（Leave-One-Out 6通り）の計14構成を同一ホールドアウト上で一括比較し、`recommended_keep_modules`（継続推奨）と `recommended_disable_modules`（廃止候補）を自動出力

---

## [1.8.0] - 2026-12-14

### 追加 (Added)
- **2段階 AI 自動レース回顧 & 次走反省フィードバック閉ループ (`src/keiba_ai/review/engine.py`, `pipeline.py`, `crawler.py`, `gemini/analyzer.py`, `repository.py`)**
  - **事前予測スナップショット自動保存 (`prediction_snapshots`)**: `predict` / `live-race` / `scan-day` 実行時に推定勝率・純粋ML乖離・想定ペース・Gemini `RaceStrategyReport` を冪等保存（確定後の事後上書きやフル戦略に対する Dry-Run 上書きを自動防止）
  - **APIコスト0の定量自動回顧 & 台帳参戦レース自動 Gemini 深掘り回顧 (`race_reviews`, `horse_review_signals`)**: `import-result-html` / `crawl-history` / Web 結果回収時に全レースで実績テレメトリ（前後半ペース差・3〜4角外回しロス・対レース上がり優位度・枠順/脚質バイアス）と事前予測を即時突合し、勝因・敗因分類（`pace_misread` / `track_frame_bias` / `market_overtrust` / `missed_opportunity` 等）および **次走妙味馬 (`next_out_value`)**・**次走過剰人気警戒馬 (`overbet_trap`)** を自動抽出。さらに `bet_ledger` 記録レース（または明示指定レース）では Gemini Interactions API 構造化出力による深掘り回顧とコース別反省ルール（`course_lesson`）へ自動昇格
  - **ゼロリーク Point-in-Time 次走自動フィードバック注入 & 上限付き微小EV補正**: 次回推論時に `source_race_id < target_race_id` かつ直近2走以内の有効シグナル（3走目以降は自動失効）と同コース距離帯の反省ルールを検索し、`GeminiRaceAnalyzer` の推論コンテキストへ自動注入するとともに、過学習防止ガードレール付き（デフォルト最大ロジット幅 `±0.10`・ON/OFF切替対応）の微小勝率・EV補正を統合
- **CLI サブコマンド & Web ダッシュボード拡張 (`review-race`, `review-status`, `--no-feedback-ev`, `GET /api/reviews`, `POST /api/review-race`)**
  - CLI に `review-race`（`--dry-run` / `--auto` 対応）・`review-status`・`--no-feedback-ev` を追加し、Web クオンツダッシュボードに「AI自動回顧 & 次走反省ループ」パネル、回顧実行ボタン、微小EV補正トグル、出馬表・スクリーナー上の `★次走特注` / `⚠恵まれ警戒` バッジを追加

---

## [1.7.0] - 2026-12-12

### 追加・モデル刷新 (Added & 36-Feature 3-Season Retrained)
- **直近3シーズン連続（`2024-01`〜`2026-12` 計 9,742 R / 総計 21,671 R）データ統合 & 36特徴量再学習**
  - `2024-01-01`〜`2025-12-31` の平地 **6,662 レース（91,597 出走・確定払戻 79,556 件・エラー 0 件）** を調教師名・性齢付きで追加収集し、`2024〜2026` 通算 **9,742 レース（133,940 出走）** の PIT 一括再構築（馬過去走一致 **114,058 頭 [85.2%]** / 騎手一致 **99.93%**）および **21,671 レース** での 36次元アンサンブル再学習を完了
  - **過去最高精度を達成（2026年後半 未知ホールドアウト `1,084 R`）**:
    - オッズ完全非参照 **`Pure ML` 1着的中率**: **`27.21%`**（`v1.5.0` の `19.75%` → `v1.6.0` の `25.56%` からさらに向上し過去最高を更新、`NDCG@3 = 0.5279`, `Pure LogLoss = 0.2306`）
    - **Benter 統合モード 1着的中率**: **`35.15%`**（過去最高を更新）
    - 新規追加の `horse_age`（馬齢）が特徴量重要度 **第4位（Gain `3.00%` / 314 分割）**、`trainer_win_rate`（調教師勝率）が **第5位（Gain `2.74%` / 349 分割）** にランクイン
- **36次元特徴量拡張（調教師名・性齢 HTML 抽出 & Point-in-Time 調教師勝率算出）(`scraper.py`, `repository.py`, `feature_store.py`, `predictor.py`)**
  - 出馬表・確定結果 HTML から厩舎（`[西]中内田充正` / `栗東 池添` 等の略称前方一致解決対応）および性齢（`牡3`・`牝4`・`セ5`）を自動抽出し、経験ベイズ `trainer_win_rate` に加えて `horse_age`（3歳成長力・高齢減衰）・`is_female`（牝馬フラグ）を追加した **36次元ドメイン特徴量** へ拡張
- **履歴充実度連動・条件付き Benter 較正 & 時代減衰サンプル重み学習 (`trainer.py`, `predictor.py`)**
  - レース内の過去走保有馬比率 `maturity` に応じて古馬・特別戦用の $(\alpha_{\text{mature}}, \beta_{\text{mature}})$ と新馬・未勝利戦用の $(\alpha_{\text{cold}}, \beta_{\text{cold}})$ を分離最尤推定・線形補間し、新馬戦ノイズによる $\alpha$ の下限張り付きを解消。さらに学習年度に応じた指数減衰サンプル重み（Time-Decay Weight）を導入
- **開催日全レース高期待値・オッズ歪み自動スクリーナー & 当日確定結果一括精算 (`scan-day` CLI, `POST /api/scan-day`, Web Dashboard)**
  - 指定開催日の対象レース群（後半9R〜12R等）をレート制限遵守で一括巡回し、プレイアブル最大実オッズEV・クロスプール歪み倍率・推奨フォーメーションの降順でお宝レースを自動選別するスクリーナーおよび当日確定結果一括精算ボタンを追加

---

## [1.6.0] - 2026-12-12

### 追加・モデル更新 (Added & Full-Year 2026 Retrained)
- **レース当日ワンクリック自動予想パイプライン (`live-races` / `live-race` CLI, `GET /api/live-races`, `POST /api/live-race`, Web Dashboard)**
  - 12桁の `site_race_id`（例: `202609050311`）または出馬表 URL 1つの指定（あるいは開催日レース一覧ドロップダウンからの選択）で、**①当日出馬表 HTML（馬体重増減含む）取得 & 開催日からの時系列正規化 `race_id` 自動解決 → ②JRA 単勝・複勝・馬連・ワイド・馬単・三連複の最新実オッズ JSON 一括取得（範囲オッズ下限値採用） → ③34次元 Point-in-Time 特徴量自動補完 → ④券種間オッズ歪み検知 & 100円単位購入シート（および Gemini 戦略）生成** までを1クリック/1コマンドで完結
- **出馬表特有の略称騎手名・減量記号の過去フルネーム履歴自動解決 (`repository.py`, `scraper.py`)**
  - 当日出馬表の略称表記（例: `川田` → `川田将雅`、`北村友` → `北村友一`、`▲吉村` → `吉村誠之助`、`ルメール` / `Ｍデムーロ` → `Ｃ．ルメール` / `Ｍ．デムーロ`）を過去確定履歴へ前方/後方一致で自動解決し、特徴量重要度第2位（Gain 20.8%）の `jockey_win_rate` および `jockey_win_rate_delta` の当日欠損を解消
- **2026年通年 (`2026-01`〜`2026-12`) バックフィル完了 & PIT 一括再構築・15,009 レース最新再学習**
  - `2026-01-01`〜`2026-09-30` の平地 **2,445 レース（33,623 出走・確定払戻 29,196 件）** を追加収集し、2026年通年 **3,080 レース**（DB 総計 **15,009 レース**）に対して `rebuild-features --since 20260101`（42,327 出走中・馬履歴一致 31,344 頭 / 騎手一致 **99.87%**）を実行
  - **精度向上エビデンス（2026年10〜12月未知ホールドアウト `630 R`）**: コールドスタート解消により、オッズ完全非参照 **`Pure ML` 1着的中率が `19.75%` → `25.56%`（`+5.81pt`）**、`NDCG@3` が `0.4701` → **`0.5175`**、`Pure LogLoss` が `0.2408` → **`0.2312`** へ大幅改善。Benter 統合モードの 1着的中率も過去最高の **`34.76%`** を達成

---

## [1.5.0] - 2026-12-12

### 追加・モデル更新 (Added & Retrained)
- **2026年直近シーズン JRA 実レース履歴蓄積 & 34次元アンサンブル最新再学習 (`data/keiba.duckdb`, `models/lgbm_win.*`)**
  - `2026-10-01`〜`2026-12-06` の最新 JRA 平地確定レース **635 レース（8,698 出走・全7券種確定払戻 7,605 件・エラー 0 件）** を一括収集し、DB 総蓄積 **12,564 レース** で 34次元 LightGBM Binary × LambdaMART アンサンブルおよび Walk-Forward キャッシュを更新
  - **定量検証実績 (`12,564 R`)**: 2026年11〜12月未知ホールドアウト（314R）にて Benter 1着的中率 **`33.76%`** (`val_logloss = 0.2039`)、オッズ完全非参照 `Pure ML` 連勝式で **ワイド ROI `113.81%` / 馬連 ROI `138.45%` / 三連複 ROI `129.50%`** を達成。4-Fold Walk-Forward（未知評価 7,538R）では 5券種複合通算 ROI **`103.44%`**（3/4 期間黒字・2026年を含む最新 Fold 4 で単勝 **`116.85%`** / 複合 **`106.94%`**）を記録
- **ゼロリーク Point-in-Time 特徴量一括再構築 (`rebuild-features` CLI, `POST /api/rebuild-features`)**
  - 最新シーズンを優先クロールした後に過去年度（2021〜2025年等）を逆順バックフィルした場合でも、時系列昇順で全レースの事前特徴量を再合成しコールドスタート欠損を解消する冪等 PIT 再構築エンジンを追加
- **動的ホールドアウト検証境界の永続化同期 (`train --val-ratio`, `predictor.val_ratio`)**
  - 学習時の `--val-ratio` を `.calib.json` に永続化し、`backtest --split val` / `backtest-exotic --split val` / Web ダッシュボードが常に学習未使用の未知検証期間のみを厳密評価するよう同期

---

## [1.4.0] - 2026-12-12

### 追加・検証 (Added & Verified)
- **実サイト本番クロール疎通検証完了 (`crawler.py`, `scraper.py`, `--db` CLI オプション)**
  - 2025年 JRA 実開催ページに対する本番通信スモーク検証を実施し、レース結果・馬体重増減・ラップタイム・4角外回し深度・全7券種（複勝・ワイド複数行含む）確定払戻がエラー 0 件で完全抽出されることを確認。現役馬優先バックフィル用にダッシュボード既定開始日を `2025-01-01` に最適化
- **連勝式・複勝の「発走前実オッズ直接取込」& 券種間オッズ歪み検知 (`import-odds` CLI, `POST /api/market-odds`, `race_market_odds`)**
  - 複勝・ワイドの範囲オッズに対し保守的下限値を採用する実オッズパーサーを実装し、単勝由来推定オッズとの乖離倍率（`mispricing_ratio`: 券種間オッズ歪み）を可視化・購入シートおよび Gemini 推論へ直結
- **実戦ベット台帳 & 確定結果連動・自動精算スコアボード (`bet_ledger`, `ledger-record` / `ledger-status`, Web Dashboard)**
  - 100円単位購入シートをワンクリックで DuckDB 台帳へ記録し、`import-result-html` または `crawl-history` で確定払戻が取り込まれた瞬間に自動で的中・払戻・純損益・モード別（`benter` / `pure` / `gemini`）実戦ROI・累積資産曲線（SVG エクイティカーブ）を精算する運用ループを統合

---

## [1.3.0] - 2026-12-11

### 追加 (Added)
- **施策 A: 競走格（クラス壁）補正スピード指数 & 34次元ショック特徴量への拡張 (`kaggle_importer.py`, `feature_store.py`, `predictor.py`)**
  - レース格（新馬/未勝利 `-4.0` 〜 G1 `+8.0`）をスピード指数に織り込み、「未勝利楽勝の昇級馬」と「重賞・OP僅差負けの実力馬」の格逆転バイアスを解消
  - **鞍上強化ショック (`jockey_win_rate_delta`)**・**距離延長/短縮ショック (`distance_change_km`)**・**前走競走格差 (`prev_class_diff`)**・**距離短縮×先行シナジー (`shortening_front_synergy`)** を追加し、30次元から **34次元特徴量** へ進化
- **施策 B: 展開連動モンテカルロ連勝式確率エンジン (`compute_monte_carlo_exotic_tables`, `compute_blended_exotic_tables` in `exotic.py`)**
  - 潜在ペース変動ショックを用いた 5,000 試行ベクトル化 Gumbel-Max / Stern 模擬レースにより、「ハイペース総崩れ時の差し・追込セット突入」や「スロー前残りワンツー」の展開共分散を捕捉
- **施策 C: レース混戦度（シャノン・エントロピー）自動フォーメーション分岐 (`classify_race_structure` in `exotic.py`, Web Dashboard)**
  - 勝率分布のエントロピーと市場乖離度から `axis_dominant`（1強・軸固定流し）・`sleeper_value`（穴妙味馬・複勝&ワイド狙撃）・`wide_open`（大混戦・ワイド&馬連BOX防衛）・`standard_balanced` を自動判定し、レース構造に適合した 100円単位購入シートを生成

---

## [1.2.0] - 2026-12-11

### 追加 (Added)
- **2021年8月以降の JRA 過去全レース・確定払戻・ラップ再開対応クローラー基盤 (`crawler.py`, `scraper.py`, `repository.py`)**
  - **3階層チェックポイント再開 (`crawl_checkpoints`: 月・開催日・レース単位) & サーキットブレーカー**: 中断・再開時に取得済み期間を 0 リクエストで高速スキップし、HTTP 403/429 やボット検証検知時はデータを一切失わず即時安全停止する `HistoricalJraCrawler`（`crawl-history` / `crawl-status` CLI & Web ダッシュボード連携）を追加
  - **ゼロリーク事前特徴量と事後実績テレメトリの厳格分離 (`race_telemetry` テーブル)**: 取得した確定レースのタイム・クラス補正スピード指数・上がり・ラップペース差・4角外回し深度を `race_telemetry` に分離保存し、`race_entries` には当該レース以前（`< race_id`）の履歴から `DuckDBFeatureStore` が合成した事前特徴量のみを格納することで、2021〜2026年データの直接再学習におけるターゲットリークを完全排除
  - **複数行セル対応・全7券種確定払戻パーサー**: `<br>` や `<ul><li>` で複数的中が格納される複勝・ワイド・同着を含む全7券種払戻を自動抽出して `race_payouts` へ格納

---

## [1.1.0] - 2026-12-11

### 追加 (Added)
- **オッズ完全非参照「Pure ML モード」& 市場乖離（Alpha Gap）シグナル導入 (`predictor.py`, `trainer.py`, `analyzer.py`, `server.py`)**
  - **Pure ML 単独温度スケーリング・Stern 最尤較正**: 市場オッズを勝率算出から100%遮断した状態でも確率較正が成立するよう、較正分割上で純粋ML単独の温度係数 `pure_logit_scale` および `pure_stern_gamma` を最尤推定し `calib.json` へ統合
  - **デュアル・レンズ推論モード切替 (`--score-mode pure|benter` / Web Dashboard プルダウン)**: 前日・朝イチのオッズ未確定時や大衆バイアスを排した純粋実力評価・穴馬発掘用の **`Pure ML (オッズ完全非参照)`** と、直前確定オッズを取り込み破産リスクを抑える **`Benter (市場統合)`** をワンクリック切替可能化（未発表ダミーオッズ出馬表の前夜推論にも対応）
  - **市場乖離度（`rank_divergence = 市場人気順 - 純粋ML順位`）の可視化 & Gemini 注入**: 出馬表テーブルに `純粋ML勝率(#順位)` と `穴妙味 (+N)` / `過剰人気 (-N)` バッジを常時並列表示し、Gemini プロンプトへも市場過小評価穴馬・過剰人気警戒馬シグナルを自動注入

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
