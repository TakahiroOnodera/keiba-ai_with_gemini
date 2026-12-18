"""ハイブリッド競馬 AI のドメインスキーマ定義。

出走表データ、定量 ML スコア、学習・バックテスト評価指標、および Gemini 構造化出力を定義する。
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

ScoreMode = Literal["benter", "pure"]


class RunningStyle(StrEnum):
    """競走馬の基本脚質区分。"""

    ESCAPE = "escape"  # 逃げ
    LEAD = "lead"  # 先行
    STALK = "stalk"  # 差し
    CLOSER = "closer"  # 追込


class HorseEntry(BaseModel):
    """レース出走馬の入力データレコード（未確定出馬表・過去確定結果の双方に対応）。"""

    race_id: str = Field(description="一意のレースID（例: 202612270611）")
    race_name: str = Field(description="レース名")
    course: str = Field(description="開催コース・距離（例: 中山芝2500m）")
    track_condition: str = Field(description="馬場状態（良 / 稍重 / 重 / 不良）")
    horse_number: int = Field(ge=1, le=18, description="馬番")
    horse_name: str = Field(description="馬名")
    jockey_name: str = Field(description="騎手名")
    weight_carried: float = Field(gt=40.0, le=65.0, description="負担重量（斤量 kg）")
    odds: float = Field(ge=1.0, description="単勝オッズ（JRA 元返し 1.0倍以上）")
    last_3f_avg: float = Field(gt=30.0, lt=45.0, description="直近走の平均上がり3Fタイム（秒）")
    speed_index: float = Field(gt=0.0, description="過去走スピード指数")
    running_style: RunningStyle = Field(description="脚質区分")
    qualitative_note: str = Field(default="", description="調教・陣営コメント・コース適性メモ")
    finish_position: int | None = Field(
        default=None,
        ge=1,
        le=18,
        description="確定着順（過去レース学習・バックテスト用。予想時は None）",
    )
    bracket_number: int = Field(
        default=0,
        ge=0,
        le=8,
        description="枠番（1〜8。0 の場合は馬番と頭数から相対枠位置を自動推定）",
    )
    horse_weight: float = Field(
        default=470.0,
        gt=300.0,
        lt=700.0,
        description="当日馬体重 (kg)",
    )
    horse_weight_diff: float = Field(
        default=0.0,
        ge=-60.0,
        le=60.0,
        description="当日馬体重増減 (kg)",
    )
    days_since_last_race: int = Field(
        default=35,
        ge=0,
        le=2000,
        description="前走からの休養・間隔日数",
    )
    surface_aptitude_index: float = Field(
        default=0.0,
        description="同一馬場区分（芝/ダート）での過去平均優位スコア",
    )
    distance_aptitude_index: float = Field(
        default=0.0,
        description="同一距離帯での過去平均優位スコア",
    )
    jockey_win_rate: float = Field(
        default=0.07,
        ge=0.0,
        le=1.0,
        description="騎手の直近過去勝率（ゼロリーク集計）",
    )
    trainer_win_rate: float = Field(
        default=0.07,
        ge=0.0,
        le=1.0,
        description="調教師の直近過去勝率（ゼロリーク集計）",
    )
    closing_kick_index: float = Field(
        default=0.0,
        description="過去走におけるレース全体上がり3Fに対する個体上がり優位秒数（正値ほど優秀）",
    )
    high_pace_aptitude: float = Field(
        default=0.0,
        description="前傾ハイペース戦における過去相対パフォーマンス指数",
    )
    slow_pace_aptitude: float = Field(
        default=0.0,
        description="後傾スロー瞬発力戦における過去相対パフォーマンス指数",
    )
    corner_gain_index: float = Field(
        default=0.0,
        description="過去走の3〜4コーナーからゴールまでの相対着順押し上げ指数",
    )
    prev_outside_loss: float = Field(
        default=0.0,
        ge=0.0,
        description="前走3〜4コーナーでの並走外回し距離ロス深度（0=最内ラチ沿い）",
    )
    jockey_win_rate_delta: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="鞍上強化・乗り替わりショック（今走騎手直近勝率 - 前走騎手直近勝率）",
    )
    distance_change_m: float = Field(
        default=0.0,
        ge=-3000.0,
        le=3000.0,
        description="前走からの距離増減ショック (m: 負値=距離短縮 / 正値=距離延長)",
    )
    prev_class_diff: float = Field(
        default=0.0,
        ge=-7.0,
        le=7.0,
        description="前走競走格コード - 今走競走格コード（正値=格下戦・相手緩和 / 負値=昇級初戦）",
    )
    trainer_name: str = Field(
        default="",
        description="調教師・厩舎名（Point-in-Time 調教師勝率自動算出用）",
    )
    sex_age: str = Field(
        default="",
        description="性齢表記（例: 牡3 / 牝4 / セ5）",
    )
    sire_name: str = Field(
        default="",
        description="父（種牡馬）名",
    )
    bms_name: str = Field(
        default="",
        description="母父（ブルードメアサイアー）名",
    )
    prev_last3f_rank_pct: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="前走レース内上がり3F順位率 (1.0=最速1位〜0.0=最下位)",
    )
    recent3_top2_last3f_rate: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="直近最大3走のレース内上がり3F・2位以内ベイズ平滑率",
    )
    sire_cond_win_rate: float = Field(
        default=0.07,
        ge=0.0,
        le=1.0,
        description="父産駒の当該芝ダ×距離帯ゼロリーク経験ベイズ勝率",
    )
    bms_cond_win_rate: float = Field(
        default=0.07,
        ge=0.0,
        le=1.0,
        description="母父産駒の当該芝ダ×距離帯ゼロリーク経験ベイズ勝率",
    )
    sire_closing_kick_avg: float = Field(
        default=0.0,
        ge=-10.0,
        le=10.0,
        description="父産駒の当該芝ダにおける対レース上がり優位経験ベイズ平均",
    )


class HorsePedigreeRecord(BaseModel):
    """馬名ベースの血統マスタレコード（1レース一括取得した父・母・母父）。"""

    horse_name: str = Field(description="正規化済み競走馬名")
    sire_name: str = Field(description="父（種牡馬）名")
    dam_name: str = Field(default="", description="母名")
    bms_name: str = Field(default="", description="母父（ブルードメアサイアー）名")
    horse_id: str = Field(default="", description="netkeiba 競走馬ID（取得可能な場合）")


class PedigreeCrawlSummary(BaseModel):
    """貪欲集合被覆によるスマート血統バックフィル実行サマリー。"""

    scanned_races: int = Field(ge=0, description="新規に shutuba_past.html を取得したレース数")
    newly_upserted_horses: int = Field(ge=0, description="今回のクロールで登録・更新した馬名件数")
    total_pedigree_horses: int = Field(ge=0, description="DB 内の血統マスタ総登録馬名数")
    covered_target_horses: int = Field(ge=0, description="対象期間内の出走馬のうち血統登録済み頭数")
    total_target_horses: int = Field(ge=0, description="対象期間内の確定レースユニーク出走頭数")
    horse_coverage_pct: float = Field(
        ge=0.0,
        le=100.0,
        description="対象馬ユニーク頭数カバレッジ (%)",
    )
    covered_target_starts: int = Field(
        ge=0,
        description="対象期間内の延べ出走カバー済み数",
    )
    total_target_starts: int = Field(ge=0, description="対象期間内の確定レース延べ出走頭数")
    start_coverage_pct: float = Field(
        ge=0.0,
        le=100.0,
        description="延べ出走頭数カバレッジ (%)",
    )
    stopped_by_circuit_breaker: bool = Field(
        default=False,
        description="403 / 429 / CAPTCHA 検知によりサーキットブレーカー停止したか",
    )
    stop_reason: str = Field(default="", description="停止または完了理由")


class ScoredHorse(BaseModel):
    """定量予測モデル（Benter市場統合モード / Pure MLオッズ非参照モード）によるスコアリング結果。"""

    horse_number: int = Field(description="馬番")
    horse_name: str = Field(description="馬名")
    odds: float = Field(description="単勝オッズ")
    raw_score: float = Field(description="モデル出力ロジットまたは生スコア")
    win_prob: float = Field(ge=0.0, le=1.0, description="選択モードにおける正規化済み推定勝率")
    expected_value: float = Field(ge=0.0, description="単勝期待値（適用推定勝率 × 単勝オッズ）")
    pure_win_prob: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="市場オッズを一切参照しない純粋MLアンサンブル単独の較正済み推定勝率",
    )
    pure_rank: int = Field(
        default=1,
        ge=1,
        description="オッズ完全非参照・純粋MLモデル単独での実力順位 (1=最上位)",
    )
    market_rank: int = Field(
        default=1,
        ge=1,
        description="単勝オッズに基づく市場人気順位 (1=1番人気)",
    )
    rank_divergence: int = Field(
        default=0,
        description="市場人気順位 - 純粋ML順位（正値ほど市場が過小評価している妙味穴馬）",
    )
    feedback_signal: str | None = Field(
        default=None,
        description="過去回顧ループからの次走シグナル種別 (next_out_value / overbet_trap)",
    )
    feedback_note: str = Field(
        default="",
        description="過去回顧ループからの次走特注・過剰人気警戒根拠",
    )
    feedback_prob_delta: float = Field(
        default=0.0,
        description="回顧ループの上限付き微小補正による推定勝率変化量",
    )
    crowd_ai_prob: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="時計・上がり・騎手偏重の大衆コモディティAIプロキシ推定勝率",
    )
    crowd_ai_rank: int = Field(
        default=1,
        ge=1,
        description="大衆コモディティAIプロキシ単独での評価順位 (1=最上位)",
    )
    alpha_tags: list[str] = Field(
        default_factory=list,
        description="市場ハック施策群で検知された個別アルファ・警戒タグ一覧",
    )
    alpha_prob_delta: float = Field(
        default=0.0,
        description="市場ハック施策群の上限付き補正による推定勝率変化量",
    )
    effective_odds_factor: float = Field(
        default=1.0,
        ge=0.70,
        le=1.05,
        description="直前AIボット投票によるオッズ縮小（クラッシュ）見込みディスカウント係数",
    )
    odds_drop_pct: float | None = Field(
        default=None,
        description="時系列オッズスナップショット間の単勝オッズ変化率（負値=オッズ下落・資金流入）",
    )
    true_top3_prob: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Pureアンカー＋コース傾向ベイズ補正・Harville補正による真の3着内率",
    )
    estimated_place_odds: float | None = Field(
        default=None,
        ge=1.0,
        description="推定複勝オッズ（実複勝下限オッズ＋JRAパリミュチュエル模擬配分の加重値）",
    )
    place_expected_value: float | None = Field(
        default=None,
        ge=0.0,
        description="馬券内（複勝）期待値 = true_top3_prob * estimated_place_odds",
    )
    place_ev_rank: int | None = Field(
        default=None,
        ge=1,
        description="馬券内期待値のレース内順位",
    )
    course_fit_multiplier: float = Field(
        default=1.0,
        gt=0.0,
        description="当該コース過去実データのベイズ補正倍率（純勝率調整係数）",
    )
    place_recommendation_tier: str = Field(
        default="",
        description="馬券内推奨Tier（S / A / B / 危険人気 / 穴 / 見送り 等）",
    )
    course_trend_tags: list[str] = Field(
        default_factory=list,
        description="コース過去実データの好走パターンに合致・逆行した項目タグ一覧",
    )


class CourseTrendBucketStat(BaseModel):
    """特定コース・距離帯におけるカテゴリ別好走実績（ベイズ事前・事後率）統計。"""

    dimension: str = Field(
        description="集計軸（bracket / dist_rotation / prev_last3f / running_style / age）"
    )
    bucket_key: str = Field(description="内部バケット識別子")
    label: str = Field(description="日本語表示ラベル")
    sample_count: int = Field(ge=0, description="標本出走頭数")
    top3_count: int = Field(ge=0, description="3着内好走頭数")
    win_count: int = Field(ge=0, description="1着頭数")
    raw_top3_rate: float = Field(ge=0.0, le=1.0, description="生3着内率")
    smoothed_top3_rate: float = Field(
        ge=0.0, le=1.0, description="Empirical Bayes平滑化後の3着内率"
    )
    lift_multiplier: float = Field(gt=0.0, description="全体ベースライン比の勝率換算リフト倍率")
    is_significant: bool = Field(default=False, description="標本数・差分の統計的有意性フラグ")


class CourseEmpiricalProfile(BaseModel):
    """DuckDB過去確定レースから自動集計した当該コース・同名重賞の好走傾向プロファイル。"""

    course: str = Field(description="対象コース文字列（例: 中山芝1600m）")
    scope_label: str = Field(
        description="集計スコープ表示（例: 中山芝1600m 直接集計 / 芝マイル帯 フォールバック）"
    )
    before_race_id: str = Field(
        description="PITリーク防止境界（このrace_id未満の過去確定走のみ集計）"
    )
    total_races: int = Field(ge=0, description="集計対象となった過去確定レース数")
    total_runners: int = Field(ge=0, description="集計対象となった過去確定出走頭数")
    baseline_top3_rate: float = Field(ge=0.0, le=1.0, description="全体ベースライン3着内率")
    is_graded_blended: bool = Field(
        default=False, description="同名レース傾向をベイズブレンドしたか"
    )
    graded_race_count: int = Field(
        default=0, ge=0, description="ブレンド対象となった同名過去レース数"
    )
    buckets: list[CourseTrendBucketStat] = Field(
        default_factory=list,
        description="各軸のバケット別好走統計リスト",
    )
    key_insights: list[str] = Field(
        default_factory=list,
        description="上位・下位リフトから自動抽出された日本語コース傾向サマリー（最大4件）",
    )


class PlaceEvRankingItem(BaseModel):
    """Pureアンカー×コース傾向ベイズ補正による馬券内期待値ランキング1頭分レコード。"""

    horse_number: int = Field(ge=1, description="馬番（枠順未確定時は登録順仮馬番）")
    bracket_number: int = Field(default=0, ge=0, le=8, description="枠番（未確定時は0）")
    horse_name: str = Field(description="馬名")
    sex_age: str = Field(default="", description="性齢")
    jockey_name: str = Field(default="", description="騎手名")
    running_style: str = Field(default="stalk", description="脚質")
    win_odds: float = Field(ge=1.0, description="単勝オッズ（予想または確定）")
    market_implied_prob: float = Field(ge=0.0, le=1.0, description="市場単勝オッズ由来暗示勝率")
    pure_win_prob: float = Field(ge=0.0, le=1.0, description="Pureモデル（オッズ非参照）単勝確率")
    course_fit_multiplier: float = Field(gt=0.0, description="コース傾向ベイズ補正倍率")
    true_win_prob: float = Field(ge=0.0, le=1.0, description="最終較正単勝確率")
    true_top3_prob: float = Field(
        ge=0.0, le=1.0, description="Harville補正後・真の3着内率（複勝的中率）"
    )
    estimated_place_odds: float = Field(ge=1.0, description="推定複勝オッズ")
    real_place_odds_min: float | None = Field(
        default=None, description="JRA公式実複勝下限オッズ（取得時）"
    )
    place_expected_value: float = Field(ge=0.0, description="馬券内（複勝）期待値")
    win_expected_value: float = Field(ge=0.0, description="単勝期待値")
    place_ev_rank: int = Field(ge=1, description="馬券内期待値順位")
    true_prob_rank: int = Field(ge=1, description="真の3着内率順位")
    tier: str = Field(description="推奨Tier（S / A / B / 危険人気 / 穴 / 見送り）")
    is_danger_favorite: bool = Field(default=False, description="市場過剰評価の危険人気馬フラグ")
    course_trend_tags: list[str] = Field(
        default_factory=list, description="合致/逆行コース傾向タグ"
    )
    same_course_record: str = Field(
        default="", description="当該コース過去実績文字列（例: [1-1-0-2]）"
    )


class PlaceEvRankingReport(BaseModel):
    """レース単位の馬券内期待値ランキング＆コース傾向プロファイル統合レポート。"""

    race_id: str = Field(description="正規化12桁レースID")
    site_race_id: str = Field(default="", description="netkeiba 12桁レースID")
    race_name: str = Field(description="レース名")
    course: str = Field(description="コース文字列")
    track_condition: str = Field(default="良", description="馬場状態")
    is_predraw_unnumbered: bool = Field(
        default=False, description="木曜枠順未確定（仮馬番）モードで生成されたか"
    )
    is_dummy_uniform_odds: bool = Field(
        default=False, description="均一ダミーオッズ入力のためPure完全独立モードになったか"
    )
    pure_weight: float = Field(ge=0.0, le=1.0, description="Pureモデル対数オッズ混合重み")
    course_weight: float = Field(ge=0.0, le=1.5, description="コース過去実データベイズ補正重み")
    official_odds_datetime: str | None = Field(
        default=None, description="JRA公式オッズ発表時刻（取得時）"
    )
    course_profile: CourseEmpiricalProfile = Field(
        description="当該コースの過去実データ傾向プロファイル"
    )
    rankings: list[PlaceEvRankingItem] = Field(
        description="馬券内EV降順（または指定順）のランキング一覧"
    )
    top_axis_candidates: list[int] = Field(
        default_factory=list, description="馬券内軸候補馬番リスト"
    )
    value_hole_candidates: list[int] = Field(
        default_factory=list, description="高期待値ヒモ穴候補馬番リスト"
    )
    danger_favorites: list[int] = Field(
        default_factory=list, description="危険な人気馬（切り推奨）馬番リスト"
    )
    summary_ja: str = Field(description="プロ仕様のコース傾向・期待値配分サマリー")


class ExoticTicketCandidate(BaseModel):
    """Harville / Stern 条件付き確率モデルに基づく連勝式馬券の理論確率・期待値評価。"""

    bet_type: str = Field(description="券種（複勝 / 馬連 / 馬単 / ワイド / 三連複 / 三連単）")
    horse_numbers: list[int] = Field(description="対象馬番の組み合わせ")
    hit_prob: float = Field(ge=0.0, le=1.0, description="Harville / Stern 公式による理論的中確率")
    fair_odds: float = Field(gt=0.0, description="理論損益分岐オッズ（1 / hit_prob）")
    min_profitable_odds: float = Field(
        gt=0.0,
        description="目標期待値閾値を満たすために必要な最低オッズ",
    )
    estimated_market_odds: float | None = Field(
        default=None,
        description="単勝オッズとJRA控除率から推定した合成市場オッズ",
    )
    estimated_ev: float | None = Field(
        default=None,
        description="推定市場オッズに対する合成期待値",
    )
    market_odds: float | None = Field(default=None, description="実オッズ（提供された場合）")
    expected_value: float | None = Field(
        default=None,
        description="実オッズ提供時の連勝式期待値",
    )
    mispricing_ratio: float | None = Field(
        default=None,
        description="実オッズ ÷ 単勝由来推定オッズ（1.15以上は連勝式が割安な券種間オッズ歪み）",
    )


class MarketOddsRecord(BaseModel):
    """発走前の券種別・組み合わせ実オッズレコード（複勝・ワイド等の範囲オッズは下限値を採用）。"""

    race_id: str = Field(description="対象レースID")
    bet_type: str = Field(
        description="券種（単勝 / 複勝 / 枠連 / 馬連 / ワイド / 馬単 / 三連複 / 三連単）"
    )
    combination: str = Field(description="正規化済み買い目キー（例: '1-4'）")
    odds: float = Field(
        ge=1.0,
        description="実オッズ（範囲表記は下限値・JRA元返し1.0倍許容）",
    )


class MarketOddsSnapshotRecord(BaseModel):
    """時系列オッズ変動（スマートマネー流入・直前AIクラッシュ）追跡用スナップショットレコード。"""

    race_id: str = Field(description="対象レースID")
    bet_type: str = Field(description="券種")
    combination: str = Field(description="正規化済み買い目キー")
    odds: float = Field(ge=1.0, description="記録時点の実オッズ")
    captured_at: str = Field(description="取得UTCタイムスタンプ (ISO-8601)")
    official_odds_datetime: str | None = Field(
        default=None,
        description="JRA公式発表時刻テキスト（提供された場合）",
    )


class RacePayoutRecord(BaseModel):
    """JRA 公式の確定払戻金レコード（100円あたりの払戻金額・同着対応）。"""

    race_id: str = Field(description="時系列正規化済みレースID（例: 202107310412）")
    bet_type: str = Field(
        description="券種（単勝 / 複勝 / 枠連 / 馬連 / ワイド / 馬単 / 三連複 / 三連単）"
    )
    combination: str = Field(description="正規化済み馬番組み合わせキー（例: '6-8'）")
    payout_yen: int = Field(ge=100, description="100円あたりの確定払戻金額（円）")
    popularity: int | None = Field(default=None, ge=1, description="確定人気順位")


class RaceTelemetryRecord(BaseModel):
    """確定レースの実績テレメトリ（学習時のターゲットリークを防ぐため事前特徴量と分離保存）。"""

    race_id: str = Field(description="時系列正規化済みレースID（YYYYMMDD+場2桁+R2桁）")
    horse_number: int = Field(ge=1, le=18, description="馬番")
    horse_name: str = Field(description="馬名")
    realized_speed_fig: float = Field(
        ge=40.0,
        le=140.0,
        description="当該レースで記録したクラス補正済み実績スピード指数",
    )
    realized_last3f: float = Field(gt=30.0, lt=46.0, description="当該レースの実績上がり3F（秒）")
    realized_closing_kick: float = Field(
        default=0.0,
        description="当該レース全体上がり3Fに対する個体上がり優位秒数",
    )
    realized_corner_gain: float = Field(
        default=0.0,
        description="当該レースの3〜4角からゴールまでの相対着順押し上げ率",
    )
    realized_outside_loss: float = Field(
        default=0.0,
        ge=0.0,
        description="当該レース3〜4角での並走外回しロス深度",
    )
    realized_style: RunningStyle = Field(description="当該レース通過順から判定された実績脚質")
    race_pace_diff: float | None = Field(
        default=None,
        description="当該レースの600m換算ペース差（前半3F - 後半3F、負値ほどハイペース）",
    )
    race_class_code: int = Field(
        default=2,
        ge=0,
        le=7,
        description="競走格コード (0:新馬/未勝利, 1:1勝, 2:2勝, 3:3勝, 4:OP/L, 5:G3, 6:G2, 7:G1)",
    )
    distance_m: int = Field(default=1800, ge=800, le=4000, description="競走距離 (m)")
    realized_incident_note: str = Field(
        default="",
        description="確定結果の備考・制裁欄から抽出した当該走不利・出遅れ・落鉄記録（次走PIT専用）",
    )


class CrawlProgressSummary(BaseModel):
    """DuckDB 内の確定レース蓄積カバレッジおよび過去全レースクローラーのチェックポイント進捗。"""

    db_total_completed_races: int = Field(ge=0, description="DB内の確定済み平地レース総数")
    db_min_race_id: str | None = Field(default=None, description="最古の確定 race_id")
    db_max_race_id: str | None = Field(default=None, description="最新の確定 race_id")
    crawled_done_count: int = Field(ge=0, description="クローラーで取得完了したレース数")
    crawled_skipped_obstacle_count: int = Field(ge=0, description="スキップした障害競走数")
    crawled_failed_count: int = Field(ge=0, description="取得失敗記録のあるレース数")
    latest_crawled_date: str | None = Field(
        default=None,
        description="クローラーが最後に完了した開催日 (YYYYMMDD)",
    )
    by_year: dict[str, int] = Field(
        default_factory=dict,
        description="開催年ごとの確定済みレース登録数",
    )


class CrawlBatchSummary(BaseModel):
    """レート制限・チェックポイント再開対応クローラーの1バッチ実行サマリー。"""

    start_date: str = Field(description="指定開始日 (YYYY-MM-DD)")
    end_date: str = Field(description="指定終了日 (YYYY-MM-DD)")
    discovered_races: int = Field(ge=0, description="カレンダー・一覧から検出した対象JRAレース数")
    newly_ingested_races: int = Field(ge=0, description="今回新規にDB格納した平地レース数")
    skipped_already_done: int = Field(ge=0, description="取得済みのためスキップしたレース数")
    skipped_obstacle_races: int = Field(ge=0, description="障害競走のため除外したレース数")
    failed_races: int = Field(ge=0, description="パース・通信エラー件数")
    ingested_runners: int = Field(ge=0, description="今回新規格納した出走馬レコード数")
    ingested_payouts: int = Field(ge=0, description="今回新規格納した確定払戻レコード数")
    last_processed_date: str | None = Field(
        default=None,
        description="最後に処理した開催日 (YYYYMMDD)",
    )
    stopped_reason: str | None = Field(
        default=None,
        description="中断理由（None=全期間完了, max_races_reached, circuit_breaker 等）",
    )


class BetLedgerEntry(BaseModel):
    """実戦・ペーパートレード台帳の個別買い目記録および確定払戻精算ステータス。"""

    race_id: str = Field(description="対象レースID")
    race_name: str = Field(description="対象レース名")
    score_mode: str = Field(description="推論モード (benter / pure)")
    portfolio_mode: str = Field(description="配分方式 (formation / kelly / dutching / gemini)")
    bet_type: str = Field(description="券種")
    combination: str = Field(description="正規化済み買い目キー")
    stake_yen: int = Field(ge=100, description="記録購入金額（100円単位）")
    odds_at_bet: float = Field(ge=1.0, description="記録時点のオッズ")
    odds_source: str = Field(
        default="estimated", description="オッズ種別 (real / win_real / estimated)"
    )
    estimated_ev: float = Field(ge=0.0, description="記録時点の期待値")
    status: str = Field(default="pending", description="精算状態 (pending / hit / miss)")
    payout_yen: int = Field(default=0, ge=0, description="確定払戻金額（未確定または不的中時は0）")
    net_profit_yen: int = Field(default=0, description="確定純損益（未確定時は0）")


class LedgerModeStats(BaseModel):
    """実戦台帳における推論・配分モード別の精算済み成績集計。"""

    mode_key: str = Field(description="集計キー（例: benter / pure / gemini）")
    settled_bets: int = Field(ge=0, description="精算済み買い目点数")
    hits: int = Field(ge=0, description="的中点数")
    staked_yen: int = Field(ge=0, description="精算済み投資合計（円）")
    return_yen: int = Field(ge=0, description="確定払戻合計（円）")
    net_profit_yen: int = Field(description="確定純損益（円）")
    roi_pct: float = Field(ge=0.0, description="実戦回収率（%）")


class BetLedgerSummary(BaseModel):
    """実戦ベット台帳の通算収支・資産推移（エクイティカーブ）・モード別リーダーボード。"""

    total_entries: int = Field(ge=0, description="台帳総登録点数")
    pending_bets: int = Field(ge=0, description="結果未確定の買い目点数")
    pending_stake_yen: int = Field(ge=0, description="未確定の拘束投資金額（円）")
    settled_bets: int = Field(ge=0, description="精算済み買い目点数")
    hits: int = Field(ge=0, description="的中点数")
    hit_rate: float = Field(ge=0.0, le=1.0, description="精算済み買い目の的中率")
    total_staked_yen: int = Field(ge=0, description="精算済み総投資金額（円）")
    total_return_yen: int = Field(ge=0, description="確定総払戻金額（円）")
    net_profit_yen: int = Field(description="確定累計純損益（円）")
    roi_pct: float = Field(ge=0.0, description="実戦通算回収率（%）")
    by_mode: list[LedgerModeStats] = Field(
        default_factory=list,
        description="モード別の実戦成績比較",
    )
    equity_curve: list[int] = Field(
        default_factory=list,
        description="精算済みレース単位の累積純損益推移リスト（円）",
    )
    recent_entries: list[BetLedgerEntry] = Field(
        default_factory=list,
        description="直近の登録買い目一覧",
    )


class DutchingPlan(BaseModel):
    """複数買い目への均等払戻（合成オッズ・ダッチング）資金配分計画。"""

    total_budget: int = Field(ge=0, description="配分対象予算合計（円）")
    allocated_total: int = Field(ge=0, description="100円単位丸め後の実配分合計（円）")
    synthetic_odds: float = Field(gt=0.0, description="合成オッズ")
    allocations: dict[str, int] = Field(description="買い目識別子 -> 購入金額（100円単位）")
    expected_payout: int = Field(ge=0, description="いずれか1点的中時の概算払戻金額（円）")


class PortfolioTicketItem(BaseModel):
    """予算別・推奨馬券購入シートの個別100円単位購入明細。"""

    bet_type: str = Field(
        description="券種（単勝 / 複勝 / 馬連 / ワイド / 馬単 / 三連複 / 三連単）"
    )
    combination: str = Field(description="正規化済み買い目表記（例: '5' または '3-5'）")
    horse_numbers: list[int] = Field(description="対象馬番リスト")
    hit_prob: float = Field(ge=0.0, le=1.0, description="理論的中確率")
    estimated_odds: float = Field(ge=1.0, description="単勝実オッズまたは推定市場オッズ")
    estimated_ev: float = Field(ge=0.0, description="推定期待値 (hit_prob × estimated_odds)")
    stake_yen: int = Field(ge=100, description="JRA 100円単位の推奨購入金額（円）")
    expected_payout_yen: int = Field(ge=100, description="当該買い目的中時の概算払戻金額（円）")
    odds_source: str = Field(
        default="estimated",
        description="オッズ種別 (real: 登録実オッズ / win_real: 単勝実オッズ / estimated: 推定)",
    )
    rationale: str = Field(default="", description="定量EVまたはGemini推論に基づく選定理由")


class TicketPortfolioSheet(BaseModel):
    """総予算から自動算出された JRA 100円単位の即購入可能な馬券ポートフォリオシート。"""

    race_id: str = Field(description="対象レースID")
    race_name: str = Field(description="対象レース名")
    mode: str = Field(description="配分モード（kelly / dutching / gemini）")
    ev_gate_passed: bool = Field(
        description="選択買い目が最小期待値閾値を満たしているか（False時は上位参考配分）"
    )
    total_budget: int = Field(ge=100, description="入力総予算（円）")
    allocated_total: int = Field(ge=0, description="100円単位で実配分された合計購入金額（円）")
    synthetic_odds: float = Field(ge=0.0, description="ポートフォリオ全体の合成オッズ")
    expected_return_yen: int = Field(ge=0, description="確率加重の期待回収金額（円）")
    expected_roi_pct: float = Field(ge=0.0, description="ポートフォリオ全体の期待回収率（%）")
    race_entropy: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="レース混戦度（正規化シャノン・エントロピー: 0=1強 / 1=完全混戦）",
    )
    race_structure: str = Field(
        default="standard_balanced",
        description="構造区分 (axis_dominant / sleeper_value / wide_open / standard_balanced)",
    )
    formation_label: str = Field(
        default="標準期待値ポートフォリオ",
        description="混戦度に応じて選択された買い目フォーメーション戦略名",
    )
    items: list[PortfolioTicketItem] = Field(
        default_factory=list,
        description="100円単位の推奨購入明細リスト",
    )


class KaggleImportSummary(BaseModel):
    """Kaggle JRA 過去レースデータセットのリーク防止特徴量変換・取込結果サマリー。"""

    raw_csv_path: str = Field(description="変換元の生 CSV パス")
    output_csv_path: str = Field(description="正規化済み CSV の出力パス")
    since_date: str = Field(description="抽出対象の開始日 (YYYY-MM-DD)")
    imported_races: int = Field(ge=0, description="取り込んだ有効レース数")
    imported_runners: int = Field(ge=0, description="取り込んだ総出走レコード数")
    imported_payout_races: int = Field(
        default=0,
        ge=0,
        description="確定払戻金を取り込んだレース数",
    )
    imported_payout_rows: int = Field(
        default=0,
        ge=0,
        description="取り込んだ確定払戻レコード総数",
    )
    laptime_matched_races: int = Field(
        default=0,
        ge=0,
        description="ラップタイムCSVと突合できた対象レース数",
    )
    corner_matched_races: int = Field(
        default=0,
        ge=0,
        description="コーナー通過順隊列CSVと突合できた対象レース数",
    )


class FeatureEnrichmentSummary(BaseModel):
    """DuckDB ローカル特徴量ストアによる過去走41特徴量・自動補完結果サマリー。"""

    race_id: str = Field(description="補完対象のレースID")
    total_runners: int = Field(ge=0, description="対象レースの出走頭数")
    matched_horses: int = Field(ge=0, description="DB過去走履歴から特徴量を自動復元できた頭数")
    matched_jockeys: int = Field(
        ge=0, description="DB過去騎乗履歴から直近勝率を自動補完できた騎手数"
    )
    cold_start_horses: int = Field(
        ge=0, description="DBに過去走が存在せず初期値を用いた初出走・未登録頭数"
    )


class FeatureImportanceItem(BaseModel):
    """LightGBM モデルの個別特徴量重要度レコード。"""

    feature_name: str = Field(description="内部特徴量ID")
    label_ja: str = Field(description="日本語表示ラベル")
    gain_pct: float = Field(ge=0.0, le=100.0, description="総情報利得（Gain）に対する寄与率（%）")
    split_count: int = Field(ge=0, description="決定木での分岐採用回数")


class TrainingMetrics(BaseModel):
    """LightGBM モデル学習およびレース単位ホールドアウト検証の評価指標。"""

    num_train_races: int = Field(ge=1, description="学習に使用したレース数")
    num_val_races: int = Field(ge=1, description="検証に使用したレース数")
    train_logloss: float = Field(ge=0.0, description="学習データの LogLoss")
    val_logloss: float = Field(ge=0.0, description="検証データの正規化後 LogLoss")
    val_brier_score: float = Field(ge=0.0, description="検証データの Brier スコア")
    val_top1_accuracy: float = Field(
        ge=0.0,
        le=1.0,
        description="検証レースにおけるモデル勝率1位馬の実際の勝率（的中率）",
    )
    val_pure_ml_top1_accuracy: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="市場オッズ非使用の純粋MLアンサンブル単独での勝率1位馬的中率",
    )
    val_pure_ml_logloss: float = Field(
        default=0.0,
        ge=0.0,
        description="市場オッズ非使用の純粋MLアンサンブル単独（温度較正後）の検証 LogLoss",
    )
    val_ndcg_at_3: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="検証レースにおける純粋MLアンサンブルの平均 NDCG@3 ランキング精度",
    )
    ensemble_binary_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="1着二値分類 LightGBM モデルの Plackett-Luce 最尤アンサンブル重み",
    )
    ensemble_rank_weight: float = Field(
        default=0.0,
        ge=0.0,
        description="LambdaMART 着順ランキング学習モデルの Plackett-Luce 最尤アンサンブル重み",
    )
    pure_logit_scale: float = Field(
        default=1.0,
        gt=0.0,
        description="純粋MLアンサンブル単独で勝率出力する際の温度スケーリング係数",
    )
    pure_stern_gamma: float = Field(
        default=1.0,
        gt=0.0,
        description="純粋ML勝率単独に対する2・3着条件付き確率の Stern 減衰係数",
    )
    benter_alpha: float = Field(
        default=0.20,
        description="最尤推定された独自ファンダメンタルモデルのロジット重み",
    )
    benter_beta: float = Field(
        default=1.00,
        description="最尤推定された市場オッズ暗示確率のロジット重み",
    )
    benter_alpha_cold: float = Field(
        default=0.15,
        description="過去走履歴が少ない新馬・未勝利戦向けの条件付き Benter α 重み",
    )
    benter_beta_cold: float = Field(
        default=1.00,
        description="過去走履歴が少ない新馬・未勝利戦向けの条件付き Benter β 重み",
    )
    stern_gamma: float = Field(
        default=1.00,
        description="2・3着条件付き確率に対する Stern ガンマ減衰係数の最尤推定値",
    )
    feature_importances: list[FeatureImportanceItem] = Field(
        default_factory=list,
        description="Gain 寄与率降順の特徴量重要度一覧",
    )
    model_path: str | None = Field(default=None, description="保存先モデルファイルパス")


class BacktestReport(BaseModel):
    """過去確定レースに対する期待値投資シミュレーション（バックテスト）結果。"""

    strategy: str = Field(description="資金配分方式（flat / kelly）")
    score_mode: str = Field(
        default="benter",
        description="勝率推論モード（benter: 市場オッズ統合 / pure: オッズ完全非参照）",
    )
    min_expected_value: float = Field(description="適用した最小期待値（EV）閾値")
    total_races: int = Field(ge=0, description="評価対象レース総数")
    bet_races: int = Field(ge=0, description="実際に馬券を購入した参戦レース数")
    total_bets: int = Field(ge=0, description="総購入点数")
    hits: int = Field(ge=0, description="的中件数")
    hit_rate: float = Field(ge=0.0, le=1.0, description="購入馬券ベースの的中率")
    total_staked: int = Field(ge=0, description="総投資金額（円）")
    total_return: int = Field(ge=0, description="総払戻金額（円）")
    net_profit: int = Field(description="純損益（円）")
    roi_pct: float = Field(ge=0.0, description="回収率（%）")
    max_drawdown: int = Field(ge=0, description="最大ドローダウン（円）")


class TicketTypeBreakdown(BaseModel):
    """複合馬券バックテストにおける券種別の成績内訳。"""

    bet_type: str = Field(
        description="券種（単勝 / 複勝 / ワイド / 馬連 / 馬単 / 三連複 / 三連単）"
    )
    total_bets: int = Field(ge=0, description="購入点数")
    hits: int = Field(ge=0, description="的中件数")
    hit_rate: float = Field(ge=0.0, le=1.0, description="的中率")
    total_staked: int = Field(ge=0, description="投資金額合計（円）")
    total_return: int = Field(ge=0, description="払戻金額合計（円）")
    net_profit: int = Field(description="純損益（円）")
    roi_pct: float = Field(ge=0.0, description="回収率（%）")


class ExoticBacktestReport(BaseModel):
    """確定払戻金テーブルを用いた複合馬券（単勝・複勝・ワイド・馬連・三連複等）バックテスト結果。"""

    strategy: str = Field(description="資金配分方式（flat / kelly）")
    score_mode: str = Field(
        default="benter",
        description="勝率推論モード（benter: 市場オッズ統合 / pure: オッズ完全非参照）",
    )
    bet_types: list[str] = Field(description="評価対象の券種リスト")
    stern_gamma: float = Field(gt=0.0, description="適用した Stern ガンマ減衰係数（1.0=Harville）")
    min_expected_value: float = Field(description="適用した最小期待値（EV）閾値")
    total_races: int = Field(ge=0, description="入力対象レース総数")
    payout_matched_races: int = Field(
        ge=0, description="確定払戻データが照合できた評価対象レース数"
    )
    bet_races: int = Field(ge=0, description="実際に馬券を購入した参戦レース数")
    total_bets: int = Field(ge=0, description="総購入点数")
    hits: int = Field(ge=0, description="的中件数")
    hit_rate: float = Field(ge=0.0, le=1.0, description="購入馬券ベースの的中率")
    total_staked: int = Field(ge=0, description="総投資金額（円）")
    total_return: int = Field(ge=0, description="総払戻金額（円）")
    net_profit: int = Field(description="純損益（円）")
    roi_pct: float = Field(ge=0.0, description="回収率（%）")
    max_drawdown: int = Field(ge=0, description="最大ドローダウン（円）")
    breakdown_by_type: list[TicketTypeBreakdown] = Field(
        default_factory=list,
        description="券種別の投資成績内訳",
    )


class WalkForwardFoldResult(BaseModel):
    """ウォークフォワード時系列検証における個別期間（Fold）の評価結果。"""

    fold_index: int = Field(ge=1, description="時系列ウィンドウ番号 (1..K)")
    train_races: int = Field(ge=1, description="当該Foldの累積学習レース数")
    test_races: int = Field(ge=1, description="当該Foldの未知検証レース数")
    period_start_race_id: str = Field(description="検証期間の開始 race_id")
    period_end_race_id: str = Field(description="検証期間の終了 race_id")
    val_logloss: float = Field(ge=0.0, description="検証期間の LogLoss")
    val_top1_accuracy: float = Field(ge=0.0, le=1.0, description="検証期間の1位指名馬勝率")
    single_bet_races: int = Field(ge=0, description="単勝参戦レース数")
    single_roi_pct: float = Field(ge=0.0, description="単勝回収率（%）")
    single_net_profit: int = Field(description="単勝純損益（円）")
    exotic_bet_races: int = Field(ge=0, description="複合馬券参戦レース数")
    exotic_roi_pct: float = Field(ge=0.0, description="複合馬券回収率（%）")
    exotic_net_profit: int = Field(description="複合馬券純損益（円）")


class WalkForwardReport(BaseModel):
    """複数期間 Expanding-Window ウォークフォワード時系列バックテストの総合結果。"""

    strategy: str = Field(description="資金配分方式（flat / kelly）")
    num_folds: int = Field(ge=2, description="時系列検証ウィンドウ分割数")
    initial_train_ratio: float = Field(gt=0.0, lt=1.0, description="初期学習ウィンドウ比率")
    min_expected_value: float = Field(description="適用した最小期待値（EV）閾値")
    total_available_races: int = Field(ge=0, description="全確定レース総数")
    total_evaluated_races: int = Field(ge=0, description="全Fold合計の未知評価レース数")
    mean_val_logloss: float = Field(ge=0.0, description="全Fold平均の検証 LogLoss")
    mean_top1_accuracy: float = Field(ge=0.0, le=1.0, description="全Fold平均の1位指名馬勝率")
    single_total_staked: int = Field(ge=0, description="単勝総投資金額（円）")
    single_total_return: int = Field(ge=0, description="単勝総払戻金額（円）")
    single_net_profit: int = Field(description="単勝累計純損益（円）")
    single_overall_roi_pct: float = Field(ge=0.0, description="単勝通算回収率（%）")
    single_profitable_folds: int = Field(ge=0, description="単勝プラス収支（または無損失）Fold数")
    exotic_total_staked: int = Field(ge=0, description="複合馬券総投資金額（円）")
    exotic_total_return: int = Field(ge=0, description="複合馬券総払戻金額（円）")
    exotic_net_profit: int = Field(description="複合馬券累計純損益（円）")
    exotic_overall_roi_pct: float = Field(ge=0.0, description="複合馬券通算回収率（%）")
    exotic_profitable_folds: int = Field(
        ge=0, description="複合馬券プラス収支（または無損失）Fold数"
    )
    folds: list[WalkForwardFoldResult] = Field(
        default_factory=list,
        description="各時系列Foldごとの成績推移リスト",
    )


class InvestmentDecision(BaseModel):
    """Gemini Decisions API (gemini-decision-1) および期待値ゲートによる投資可否判定。"""

    should_invest: bool = Field(description="当該レースに投資すべきか（False の場合は見送り）")
    invest_probability: float = Field(ge=0.0, le=1.0, description="参戦推奨の較正済み確率")
    confidence: float = Field(ge=0.0, le=1.0, description="判定の確信度スコア")
    pace_scenario: str = Field(description="想定ペース区分（high_pace / middle_pace / slow_pace）")
    skip_reason: str | None = Field(default=None, description="見送り時の理由")


class RecommendedTicket(BaseModel):
    """推奨馬券ポートフォリオの個別買い目。"""

    bet_type: str = Field(description="券種（単勝 / 複勝 / 馬連 / ワイド / 馬単 / 三連複）")
    horse_numbers: list[int] = Field(description="対象馬番リスト")
    allocation_pct: int = Field(ge=1, le=100, description="推奨資金配分比率（%）")
    rationale: str = Field(description="期待値および展開推論に基づく選定根拠")


class RaceStrategyReport(BaseModel):
    """Gemini Interactions API (Structured Output) が生成する定性統合・買い目戦略レポート。"""

    race_id: str = Field(description="対象レースID")
    pace_analysis: str = Field(description="展開・馬場バイアス・隊列の定性推論")
    top_pick_horse_number: int = Field(description="軸馬（本命）の馬番")
    value_pick_horse_numbers: list[int] = Field(
        description="オッズ妙味のある相手・穴馬の馬番リスト"
    )
    risk_factors: list[str] = Field(description="想定外の展開や不安要素などのリスク要因")
    tickets: list[RecommendedTicket] = Field(description="資金配分付きの推奨買い目リスト")

    @model_validator(mode="after")
    def _normalize_ticket_allocations(self) -> RaceStrategyReport:
        """買い目リストが存在する場合、配分比率の合計を厳密に 100% へ正規化する。"""
        if not self.tickets or len(self.tickets) > 100:
            return self
        total = sum(t.allocation_pct for t in self.tickets)
        if total == 100:
            return self
        n = len(self.tickets)
        if total <= 0:
            base, rem = divmod(100, n)
            scaled = [base + (1 if i < rem else 0) for i in range(n)]
        else:
            scaled = [max(1, int(round(t.allocation_pct * 100.0 / total))) for t in self.tickets]
            diff = 100 - sum(scaled)
            while diff != 0:
                if diff > 0:
                    max_idx = max(range(n), key=lambda i: scaled[i])
                    scaled[max_idx] += 1
                    diff -= 1
                else:
                    elig = [i for i in range(n) if scaled[i] > 1]
                    if not elig:
                        break
                    max_idx = max(elig, key=lambda i: scaled[i])
                    scaled[max_idx] -= 1
                    diff += 1
        self.tickets = [
            t.model_copy(update={"allocation_pct": pct})
            for t, pct in zip(self.tickets, scaled, strict=True)
        ]
        return self


class FeedbackContextBundle(BaseModel):
    """当該レースの推論に自動注入された過去回顧シグナルおよび同コース反省ルール束。"""

    target_race_id: str = Field(description="推論対象のレースID")
    matched_horse_signals: list[HorseReviewSignal] = Field(
        default_factory=list,
        description="出走馬にマッチした直近過去走の次走妙味・過剰人気警戒シグナル一覧",
    )
    course_lessons: list[str] = Field(
        default_factory=list,
        description="同コース・距離帯の直近レース回顧から抽出された反省ルール一覧",
    )
    applied_ev_adjustment: bool = Field(
        default=False,
        description="定量勝率・EVへの上限付き微小ロジット補正を適用したか",
    )


class HybridPipelineResult(BaseModel):
    """ハイブリッド推論パイプラインの最終出力。"""

    race_id: str = Field(description="レースID")
    race_name: str = Field(description="レース名")
    score_mode: str = Field(
        default="benter",
        description="適用した推論モード（benter: 市場オッズ統合 / pure: オッズ完全非参照）",
    )
    scored_horses: list[ScoredHorse] = Field(description="期待値降順の定量スコアリング結果")
    top_exotic_candidates: list[ExoticTicketCandidate] = Field(
        default_factory=list,
        description="Harville 公式に基づく連勝式馬券の上位理論確率・必要オッズ一覧",
    )
    decision: InvestmentDecision = Field(description="投資判定ゲート結果")
    strategy: RaceStrategyReport | None = Field(
        default=None,
        description="買い目戦略レポート（見送り判定またはドライラン時は None）",
    )
    used_model: str | None = Field(
        default=None,
        description="買い目戦略生成に実際に使用された Interactions API モデル名",
    )
    applied_feedback: FeedbackContextBundle | None = Field(
        default=None,
        description="過去レース回顧ループから自動注入された次走シグナル・反省ルール情報",
    )
    applied_alpha: AlphaContextBundle | None = Field(
        default=None,
        description="脱コモディティAI・市場ハック施策群の適用コンテキスト（無効時は None）",
    )
    course_profile: CourseEmpiricalProfile | None = Field(
        default=None,
        description="当該コース過去確定データから集計された好走傾向プロファイル",
    )


class LiveDayRaceItem(BaseModel):
    """開催日レース一覧から抽出された当日 JRA レース選択候補。"""

    site_race_id: str = Field(description="サイト固有12桁レースID (YYYY+場2+回2+日2+R2)")
    norm_race_id: str = Field(description="時系列正規化12桁レースID (YYYYMMDD+場2+R2)")
    venue_name: str = Field(description="開催競馬場名（例: 阪神 / 中山 / 東京）")
    race_number: int = Field(ge=1, le=12, description="レース番号 (1〜12)")
    race_name: str = Field(default="", description="レース名（取得できた場合）")
    post_time: str = Field(
        default="",
        description="発走予定時刻 (HH:MM 形式、未取得時は空文字)",
    )
    is_result_available: bool = Field(
        default=False,
        description="一覧HTML上で確定結果リンク (result.html) が検出されたか",
    )
    is_win5_leg: bool = Field(
        default=False,
        description="一覧HTML上で明示的なWIN5対象バッジが検出されたか",
    )
    label: str = Field(description="UI表示用ラベル")


class IntradaySyncSummary(BaseModel):
    """当日推論前に自動実行した先行確定レース結果・ラップ・制裁備考の同期サマリー。"""

    kaisai_date: str = Field(description="対象開催日 (YYYYMMDD)")
    venue_filter: str = Field(default="", description="対象開催場フィルタ（空文字は全場）")
    before_race_number: int = Field(
        default=12,
        ge=1,
        le=13,
        description="同期対象としたレース番号上限（この番号未満の先行Rを同期）",
    )
    already_ingested_races: int = Field(
        default=0,
        ge=0,
        description="すでにDuckDBへ確定結果が取込済みで通信スキップしたレース数",
    )
    newly_synced_races: int = Field(
        default=0,
        ge=0,
        description="新規に確定結果HTMLを取得・テレメトリ/払戻/回顧まで格納したレース数",
    )
    synced_race_ids: list[str] = Field(
        default_factory=list,
        description="新規同期された時系列正規化 race_id リスト",
    )
    skipped_uncompleted_races: int = Field(
        default=0,
        ge=0,
        description="未発走または結果未確定のためスキップしたレース数",
    )
    settled_ledger_tickets: int = Field(
        default=0,
        ge=0,
        description="結果同期に伴い自動精算された実戦ベット台帳レコード数",
    )


class LiveRacePipelineResponse(BaseModel):
    """当日レースの出馬表+実オッズ一括取得・41特徴量補完・予想・100円購入シート統合結果。"""

    site_race_id: str = Field(description="取得元のサイト固有12桁レースID")
    norm_race_id: str = Field(description="DB格納用の時系列正規化レースID")
    race_name: str = Field(description="レース名")
    course: str = Field(description="正規化コース名")
    track_condition: str = Field(description="馬場状態")
    official_odds_datetime: str | None = Field(
        default=None,
        description="取得したJRA実オッズの公式発表時刻（発売前は None）",
    )
    ingested_horses: int = Field(ge=1, description="取得・登録した出走頭数")
    matched_horses: int = Field(ge=0, description="DB過去走履歴と一致した出走馬数")
    matched_jockeys: int = Field(ge=0, description="DB過去騎乗履歴と一致した騎手数")
    ingested_market_odds: int = Field(
        ge=0,
        description="一括取得した単勝・複勝・連勝式実オッズ総件数",
    )
    intraday_sync: IntradaySyncSummary | None = Field(
        default=None,
        description="推論前に自動実行した当日先行確定レース同期サマリー（未実行時は None）",
    )
    prediction: HybridPipelineResult = Field(description="ハイブリッド推論結果")
    portfolio: TicketPortfolioSheet = Field(description="JRA 100円単位の推奨購入シート")


class DayRaceScanItem(BaseModel):
    """開催日一括スクリーナーにおける1レース分の期待値・オッズ歪みランキング項目。"""

    site_race_id: str = Field(description="サイト固有12桁レースID")
    norm_race_id: str = Field(description="時系列正規化レースID")
    venue_name: str = Field(description="開催競馬場名")
    race_number: int = Field(ge=1, le=12, description="レース番号")
    race_name: str = Field(description="レース名")
    course: str = Field(description="正規化コース名")
    track_condition: str = Field(description="馬場状態")
    head_count: int = Field(ge=1, description="出走頭数")
    should_invest: bool = Field(description="参戦推奨ゲート通過フラグ")
    playable_max_ev: float = Field(ge=0.0, description="買えるオッズ帯の最大期待値")
    max_mispricing_ratio: float = Field(ge=0.0, description="最大クロスプール実オッズ歪み倍率")
    race_structure: str = Field(description="自動判定されたレース構造区分")
    formation_label: str = Field(description="推奨フォーメーション名")
    top_pick_horse_number: int = Field(ge=1, le=18, description="純粋ML最上位または推奨軸馬番")
    top_pick_horse_name: str = Field(description="軸馬名")
    best_ticket_summary: str = Field(description="最有力推奨馬券サマリー")
    recommended_stake_yen: int = Field(ge=0, description="推奨シートの総配分金額（円）")
    feedback_watch_count: int = Field(
        default=0,
        ge=0,
        description="過去回顧で次走妙味タグが付与された出走注目馬数",
    )
    market_exploitability_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="市場非効率度・カオス優位スコア（高いほど大衆AIに対してエッジを取りやすい）",
    )
    selectivity_regime: str = Field(
        default="neutral",
        description="市場選別レジーム (hyper_efficient_skip / neutral / chaos_alpha_edge)",
    )
    alpha_highlight_count: int = Field(
        default=0,
        ge=0,
        description="非混雑アルファ・当日馬場適合・スマートマネー等の好転タグ保有馬数",
    )


class DayRaceScanReport(BaseModel):
    """開催日全対象レースの高期待値・オッズ歪み自動スクリーニング結果。"""

    kaisai_date: str = Field(description="対象開催日 (YYYYMMDD)")
    score_mode: str = Field(description="適用した推論モード (benter / pure)")
    scanned_races: int = Field(ge=0, description="正常スキャン完了レース数")
    skipped_races: int = Field(ge=0, description="障害・中止等でスキップしたレース数")
    invest_recommended_count: int = Field(ge=0, description="参戦推奨と判定されたお宝レース数")
    intraday_sync: IntradaySyncSummary | None = Field(
        default=None,
        description="スキャン前に自動実行した当日先行確定レース同期サマリー（未実行時は None）",
    )
    rankings: list[DayRaceScanItem] = Field(
        default_factory=list,
        description="参戦推奨・期待値・歪み倍率降順のレースランキング",
    )


ReviewSignalType = Literal["next_out_value", "overbet_trap"]


class PredictionSnapshotRecord(BaseModel):
    """発走前予想実行時に自動保存される事前予測スナップショット（事後回顧での勝敗原因検証用）。"""

    race_id: str = Field(description="対象レースID")
    race_name: str = Field(description="レース名")
    course: str = Field(description="開催コース・距離")
    track_condition: str = Field(description="馬場状態")
    score_mode: str = Field(description="推論モード (benter / pure)")
    should_invest: bool = Field(description="事前参戦判定結果")
    pace_scenario: str = Field(
        description="事前想定ペース (high_pace / middle_pace / slow_pace 等)"
    )
    top_pick_horse_number: int = Field(ge=1, le=18, description="事前軸馬番")
    top_pick_horse_name: str = Field(description="事前軸馬名")
    scored_horses: list[ScoredHorse] = Field(description="事前定量スコアリング一覧")
    strategy: RaceStrategyReport | None = Field(
        default=None,
        description="Gemini 買い目戦略レポート（存在する場合）",
    )


class HorseReviewSignal(BaseModel):
    """レース回顧から自動抽出される個体別・次走フィードバックシグナル（ゼロリークPIT参照用）。"""

    source_race_id: str = Field(description="シグナル抽出元の確定レースID")
    source_race_name: str = Field(default="", description="抽出元レース名")
    source_course: str = Field(default="", description="抽出元コース・距離")
    horse_number: int = Field(ge=1, le=18, description="抽出元レースでの馬番")
    horse_name: str = Field(description="対象馬名")
    finish_position: int = Field(ge=1, le=18, description="抽出元レースでの確定着順")
    signal_type: ReviewSignalType = Field(
        description=(
            "シグナル種別 (next_out_value: 次走妙味巻き返し / overbet_trap: 次走過剰人気警戒)"
        )
    )
    severity: float = Field(ge=0.0, le=1.0, description="不利・バイアス逆行または恵まれ強度 (0..1)")
    logit_adjustment: float = Field(
        ge=-0.25,
        le=0.25,
        description="次走推論時に適用する基礎ロジット微小補正値（正値=上方補正 / 負値=下方補正）",
    )
    tags: list[str] = Field(default_factory=list, description="定型回顧タグ一覧")
    reason: str = Field(description="次走プロンプトへ注入する具体的な回顧根拠")
    source: Literal["quant", "gemini"] = Field(
        default="quant",
        description="抽出エンジン種別 (quant: 定量テレメトリ自動検知 / gemini: Gemini深掘り回顧)",
    )


class GeminiHorseSignalItem(BaseModel):
    """Gemini 構造化回顧出力における個体別次走シグナル要素。"""

    horse_number: int = Field(description="当該レースでの馬番（サニタイズ層で実在馬番と照合）")
    signal_type: ReviewSignalType = Field(
        description="next_out_value (次走妙味馬) または overbet_trap (次走過剰人気警戒馬)"
    )
    severity: float = Field(ge=0.0, le=1.0, description="シグナル確信度・強度 (0.0〜1.0)")
    tags: list[str] = Field(
        description="短い要因タグ（例: 外回しロス大, 前残り逆行, スロー単騎恵まれ）"
    )
    reason: str = Field(description="次走の予想時に参照すべき簡潔な根拠")


class GeminiPostMortemOutput(BaseModel):
    """Gemini Interactions API が生成する構造化レース回顧・敗因反省出力。"""

    failure_category: str = Field(
        description=(
            "勝敗・判断分類 (accurate_hit / correct_skip / missed_opportunity / "
            "pace_misread / track_frame_bias / market_overtrust / pure_ml_underperf)"
        )
    )
    executive_summary: str = Field(description="レース結果と事前予測ギャップの総括回顧")
    pace_and_bias_diagnosis: str = Field(
        description="想定ペースと実績ラップ・内外/脚質馬場バイアスの乖離診断"
    )
    course_lesson: str = Field(
        description="同コース・同距離帯の次回予想に自動注入する簡潔な反省ルール（1〜2文）"
    )
    next_out_horses: list[GeminiHorseSignalItem] = Field(
        default_factory=list,
        description="次走で狙うべき巻き返し妙味馬および過剰人気警戒馬リスト",
    )


class RaceReviewReport(BaseModel):
    """1レース分の定量テレメトリ突合 + Gemini反省統合回顧レポート。"""

    race_id: str = Field(description="対象レースID")
    race_name: str = Field(description="レース名")
    course: str = Field(description="開催コース・距離")
    venue_name: str = Field(default="", description="開催場名")
    surface: str = Field(description="馬場区分 (芝 / ダ)")
    distance_bucket: str = Field(description="距離帯区分 (sprint / mile / mid / long)")
    track_condition: str = Field(description="馬場状態")
    review_mode: Literal["quant", "gemini"] = Field(
        description="回顧モード (quant: 定量自動回顧 / gemini: Gemini深掘り回顧統合)"
    )
    has_pre_snapshot: bool = Field(description="事前予想スナップショットが存在したか")
    has_ledger_bets: bool = Field(description="実戦ベット台帳の購入記録が存在したか")
    predicted_pace: str = Field(description="事前想定ペース")
    realized_pace: str = Field(description="実績ラップから判定されたペース区分")
    realized_pace_diff: float | None = Field(
        default=None,
        description="実績600m換算ペース差 (前半3F - 後半3F)",
    )
    track_bias_label: str = Field(
        description="実績着順・通過順・枠順から自動検出された馬場バイアス"
    )
    top_pick_horse_number: int | None = Field(default=None, description="事前軸馬番")
    top_pick_finish_position: int | None = Field(default=None, description="事前軸馬の確定着順")
    winner_horse_number: int | None = Field(default=None, description="1着馬の馬番")
    winner_horse_name: str = Field(default="", description="1着馬の馬名")
    winner_pure_rank: int | None = Field(default=None, description="1着馬の事前純粋ML順位")
    winner_market_rank: int | None = Field(default=None, description="1着馬の事前市場人気順位")
    brier_score: float | None = Field(default=None, description="事前勝率予測の Brier 誤差スコア")
    ledger_staked_yen: int = Field(default=0, ge=0, description="台帳記録投資額（円）")
    ledger_payout_yen: int = Field(default=0, ge=0, description="台帳確定払戻額（円）")
    failure_category: str = Field(description="自動分類された勝因・敗因カテゴリ")
    executive_summary: str = Field(description="レース回顧・予想反省の総括")
    pace_and_bias_diagnosis: str = Field(description="展開・馬場バイアス診断")
    course_lesson: str = Field(description="次回同コース条件の推論に引き継ぐ反省ルール")
    horse_signals: list[HorseReviewSignal] = Field(
        default_factory=list,
        description="抽出された次走妙味馬・過剰人気警戒馬シグナル一覧",
    )
    used_model: str | None = Field(default=None, description="使用された Gemini モデル名")


class ReviewLoopSummary(BaseModel):
    """AI自動回顧＆反省ループ全体の蓄積統計・敗因内訳・直近次走特注馬リスト。"""

    total_reviewed_races: int = Field(ge=0, description="回顧完了済みレース総数")
    gemini_reviewed_races: int = Field(ge=0, description="Gemini深掘り回顧実行済みレース数")
    active_value_horse_signals: int = Field(ge=0, description="蓄積された次走妙味馬シグナル総数")
    active_trap_horse_signals: int = Field(
        ge=0, description="蓄積された次走過剰人気警戒シグナル総数"
    )
    failure_breakdown: dict[str, int] = Field(
        default_factory=dict,
        description="勝因・敗因カテゴリ別の件数集計",
    )
    recent_reviews: list[RaceReviewReport] = Field(
        default_factory=list,
        description="直近のレース回顧レポート一覧",
    )
    recent_value_signals: list[HorseReviewSignal] = Field(
        default_factory=list,
        description="直近の次走妙味・巻き返し注目馬シグナル一覧",
    )


AlphaModuleName = Literal[
    "intraday_bias",
    "crowd_shield",
    "trouble_notes",
    "odds_momentum",
    "pace_exotics",
    "selectivity_gate",
]


class AlphaHackConfig(BaseModel):
    """脱コモディティAI・市場ハック6施策の個別ON/OFFフラグおよび上限ガードレール設定。"""

    enable_intraday_track_bias: bool = Field(
        default=True,
        description="① 当日リアルタイム馬場バイアス（同日・同場・同馬場の直前R傾向）動的補正",
    )
    enable_crowd_ai_shield: bool = Field(
        default=False,
        description="② 大衆AIプロキシ過剰人気トラップ減点＆非混雑加点（既定OFF）",
    )
    enable_trouble_notes_alpha: bool = Field(
        default=True,
        description="③ 前走物理的不利・制裁備考および馬具・初条件触媒の非構造文脈補正",
    )
    enable_odds_momentum_guard: bool = Field(
        default=True,
        description="④ 時系列オッズ変動（スマートマネー検知）および直前AIクラッシュ防衛補正",
    )
    enable_pace_correlated_exotics: bool = Field(
        default=True,
        description="⑤ 先行圧・当日脚質バイアス適応型の展開相関モンテカルロ連勝式評価",
    )
    enable_market_selectivity_gate: bool = Field(
        default=True,
        description="⑥ 超効率市場レースの見送り厳格化＆条件激変カオス優位選別ゲート",
    )
    max_alpha_total_logit_delta: float = Field(
        default=0.22,
        ge=0.0,
        le=0.45,
        description="全有効施策の合算による1頭あたり最大ロジット補正幅",
    )

    @classmethod
    def all_disabled(cls, max_delta: float = 0.22) -> AlphaHackConfig:
        """全市場ハック施策をOFFにしたベースライン検証用設定を返す。"""
        return cls(
            enable_intraday_track_bias=False,
            enable_crowd_ai_shield=False,
            enable_trouble_notes_alpha=False,
            enable_odds_momentum_guard=False,
            enable_pace_correlated_exotics=False,
            enable_market_selectivity_gate=False,
            max_alpha_total_logit_delta=max_delta,
        )

    @classmethod
    def all_enabled(cls, max_delta: float = 0.22) -> AlphaHackConfig:
        """全市場ハック施策をONにした設定を返す。"""
        return cls(
            enable_intraday_track_bias=True,
            enable_crowd_ai_shield=True,
            enable_trouble_notes_alpha=True,
            enable_odds_momentum_guard=True,
            enable_pace_correlated_exotics=True,
            enable_market_selectivity_gate=True,
            max_alpha_total_logit_delta=max_delta,
        )

    def enabled_module_names(self) -> list[AlphaModuleName]:
        """現在有効な施策識別子リストを返す。"""
        names: list[AlphaModuleName] = []
        if self.enable_intraday_track_bias:
            names.append("intraday_bias")
        if self.enable_crowd_ai_shield:
            names.append("crowd_shield")
        if self.enable_trouble_notes_alpha:
            names.append("trouble_notes")
        if self.enable_odds_momentum_guard:
            names.append("odds_momentum")
        if self.enable_pace_correlated_exotics:
            names.append("pace_exotics")
        if self.enable_market_selectivity_gate:
            names.append("selectivity_gate")
        return names

    def is_any_enabled(self) -> bool:
        """少なくとも1つの市場ハック施策が有効かを返す。"""
        return bool(self.enabled_module_names())


class IntradayTrackBiasSummary(BaseModel):
    """同日・同開催場・同馬場区分の確定済み直前レース群から計測したリアルタイム馬場バイアス。"""

    venue_name: str = Field(description="開催競馬場名")
    surface: str = Field(description="馬場区分 (芝 / ダ)")
    prior_race_count: int = Field(
        ge=0, description="集計対象となった同日・同馬場の先行確定レース数"
    )
    shrinkage_weight: float = Field(
        ge=0.0,
        le=1.0,
        description="サンプル数に応じた経験ベイズ信頼度重み (0.0〜1.0)",
    )
    rail_bias_index: float = Field(
        ge=-1.0,
        le=1.0,
        description="内外バイアス指数（負値=内ラチ有利 / 正値=外伸び有利 / 0=フラット）",
    )
    style_bias_index: float = Field(
        ge=-1.0,
        le=1.0,
        description="脚質バイアス指数（負値=逃げ先行有利 / 正値=差し追込有利 / 0=フラット）",
    )
    bias_label: str = Field(description="馬場バイアス短縮ラベル")
    summary_ja: str = Field(description="推論プロンプトおよびUI表示用の馬場バイアス要約文")


class AlphaContextBundle(BaseModel):
    """1レース推論時に適用された脱コモディティAI・市場ハック施策群の診断サマリー。"""

    enabled_modules: list[str] = Field(
        default_factory=list,
        description="当該推論で有効だった市場ハック施策リスト",
    )
    intraday_bias: IntradayTrackBiasSummary | None = Field(
        default=None,
        description="当日リアルタイム馬場バイアス集計結果（先行確定レース不足時は None）",
    )
    market_exploitability_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="市場非効率度・カオス優位スコア (0.0=完全効率市場 〜 1.0=高歪みチャンス)",
    )
    selectivity_regime: str = Field(
        default="neutral",
        description="市場選別レジーム (hyper_efficient_skip / neutral / chaos_alpha_edge)",
    )
    effective_min_ev: float = Field(
        default=1.05,
        ge=0.0,
        description="市場選別ゲート適用後の実効最小期待値閾値",
    )
    selectivity_note: str = Field(
        default="",
        description="市場効率性・カオス優位に関する参戦選別根拠",
    )
    ai_trap_horse_numbers: list[int] = Field(
        default_factory=list,
        description="大衆AIプロキシによりAI過剰人気トラップと判定された馬番リスト",
    )
    orthogonal_alpha_horse_numbers: list[int] = Field(
        default_factory=list,
        description="大衆AIが見落としている非混雑アルファ妙味馬番リスト",
    )
    smart_money_horse_numbers: list[int] = Field(
        default_factory=list,
        description="時系列オッズからスマートマネー流入が検知された馬番リスト",
    )
    odds_snapshot_count: int = Field(
        default=0,
        ge=0,
        description="参照した時系列オッズ取得スナップショット回数",
    )


class AblationVariantMetrics(BaseModel):
    """市場ハック施策の個別ON/OFF・Leave-One-Outアブレーション比較における1構成の検証成績。"""

    variant_name: str = Field(description="実験構成識別名")
    description: str = Field(description="実験構成の日本語説明")
    enabled_modules: list[str] = Field(default_factory=list, description="有効化した施策一覧")
    win_bet_races: int = Field(ge=0, description="単勝参戦レース数")
    win_bets: int = Field(ge=0, description="単勝総購入点数")
    win_hit_rate: float = Field(ge=0.0, le=1.0, description="単勝的中率")
    win_roi_pct: float = Field(ge=0.0, description="単勝回収率 (%)")
    win_net_profit: int = Field(description="単勝純損益 (円)")
    win_max_drawdown: int = Field(ge=0, description="単勝最大ドローダウン (円)")
    exotic_bet_races: int = Field(default=0, ge=0, description="複合馬券参戦レース数")
    exotic_bets: int = Field(default=0, ge=0, description="複合馬券総購入点数")
    exotic_hit_rate: float = Field(default=0.0, ge=0.0, le=1.0, description="複合馬券的中率")
    exotic_roi_pct: float = Field(default=0.0, ge=0.0, description="複合馬券回収率 (%)")
    exotic_net_profit: int = Field(default=0, description="複合馬券純損益 (円)")
    win_roi_delta_pct: float = Field(
        default=0.0,
        description="ベースライン(全OFF)に対する単勝回収率差分 (%pt)",
    )
    exotic_roi_delta_pct: float = Field(
        default=0.0,
        description="ベースライン(全OFF)に対する複合馬券回収率差分 (%pt)",
    )


class AblationStudyReport(BaseModel):
    """市場ハック施策群の効果測定・不要施策廃止判定のためのアブレーション検証レポート。"""

    score_mode: str = Field(description="評価推論モード (benter / pure)")
    evaluated_races: int = Field(ge=0, description="未知検証対象レース数")
    payout_matched_races: int = Field(ge=0, description="公式確定払戻突合レース数")
    min_expected_value: float = Field(ge=0.0, description="基準最小期待値閾値")
    variants: list[AblationVariantMetrics] = Field(
        default_factory=list,
        description="各ON/OFF構成のバックテスト比較結果一覧",
    )
    recommended_keep_modules: list[str] = Field(
        default_factory=list,
        description="プラス寄与が確認され継続推奨と判定された施策一覧",
    )
    recommended_disable_modules: list[str] = Field(
        default_factory=list,
        description="寄与がマイナスまたは無風で廃止(false設定)検討対象と判定された施策一覧",
    )
    recommendation_summary: str = Field(
        default="",
        description="アブレーション結果に基づく施策継続・廃止の推奨サマリー",
    )


Win5StrategyMode = Literal["ev_anti_crowd", "balanced", "hit_prob"]


class Win5LegCandidate(BaseModel):
    """WIN5 各対象レースにおける出走馬の真の勝率・大衆WIN5シェア・エッジ評価。"""

    horse_number: int = Field(ge=1, le=18, description="馬番")
    horse_name: str = Field(description="馬名")
    odds: float = Field(ge=1.0, description="単勝オッズ")
    model_win_prob: float = Field(ge=0.0, le=1.0, description="市場ハック統合後の推定勝率")
    crowd_ai_prob: float = Field(ge=0.0, le=1.0, description="大衆AIプロキシ想定勝率")
    public_win5_share: float = Field(
        ge=0.0,
        le=1.0,
        description="WIN5投票プール内の推定大衆支持シェア",
    )
    win5_edge_ratio: float = Field(
        ge=0.0,
        description="WIN5期待値エッジ倍率 (model_win_prob / public_win5_share)",
    )
    utility_score: float = Field(
        ge=0.0,
        description="的中率と逆張りエッジを統合したフォーメーション採用効用値",
    )
    selected_in_formation: bool = Field(
        default=False,
        description="予算最適フォーメーションに採用されたか",
    )
    alpha_tags: list[str] = Field(
        default_factory=list,
        description="付与された市場ハック・回顧タグ一覧",
    )


class Win5LegAnalysis(BaseModel):
    """WIN5 の1対象レース（Leg 1〜5）の難度構造および選定フォーメーション馬リスト。"""

    leg_number: int = Field(ge=1, le=5, description="WIN5 レース順 (1〜5)")
    site_race_id: str = Field(description="サイト固有12桁レースID (オフライン時は空文字可)")
    norm_race_id: str = Field(description="時系列正規化レースID")
    venue_name: str = Field(description="開催競馬場名")
    race_number: int = Field(ge=1, le=12, description="レース番号")
    post_time: str = Field(default="", description="発走時刻 (HH:MM)")
    race_name: str = Field(description="レース名")
    course: str = Field(description="正規化コース名")
    track_condition: str = Field(description="馬場状態")
    head_count: int = Field(ge=1, description="出走頭数")
    is_handicap_or_chaos: bool = Field(
        default=False,
        description="ハンデ戦または高エントロピー・カオス波乱条件か",
    )
    selectivity_regime: str = Field(
        default="neutral",
        description="市場選別レジーム (hyper_efficient_skip / neutral / chaos_alpha_edge)",
    )
    favorite_is_ai_trap: bool = Field(
        default=False,
        description="1番人気または大衆AI1位が過剰人気トラップと判定されたか",
    )
    selected_horse_numbers: list[int] = Field(
        default_factory=list,
        description="フォーメーションに採用された馬番リスト",
    )
    selected_horse_names: list[str] = Field(
        default_factory=list,
        description="フォーメーションに採用された馬名リスト",
    )
    leg_hit_prob: float = Field(
        ge=0.0,
        le=1.0,
        description="採用馬群による当該レース突破確率",
    )
    leg_public_share: float = Field(
        ge=0.0,
        le=1.0,
        description="採用馬群の大衆WIN5シェア合計",
    )
    leg_role_label: str = Field(description="フォーメーション上の役割ラベル")
    candidates: list[Win5LegCandidate] = Field(
        default_factory=list,
        description="効用値降順の出走馬候補一覧",
    )


class Win5CombinationTicket(BaseModel):
    """WIN5 フォーメーション内の個別5連勝単票目（高EV上位表示用）。"""

    combination: str = Field(description="5レースの馬番組合せ (例: 3-7-2-11-5)")
    horse_numbers: list[int] = Field(description="Leg 1〜5 の馬番リスト")
    hit_prob: float = Field(ge=0.0, le=1.0, description="5連勝同時的中確率")
    estimated_payout_yen: int = Field(ge=100, description="100円あたりの推定払戻金 (円)")
    expected_value: float = Field(ge=0.0, description="100円あたりの期待値倍率")


class Win5SimulationReport(BaseModel):
    """WIN5 専用期待値シミュレーション＆予算最適・大衆AI逆張りフォーメーション結果。"""

    kaisai_date: str = Field(description="対象開催日 (YYYYMMDD)")
    strategy_mode: str = Field(description="最適化モード (ev_anti_crowd / balanced / hit_prob)")
    score_mode: str = Field(description="勝率推論モード (benter / pure)")
    budget_yen: int = Field(ge=100, description="上限予算 (円)")
    pool_yen: int = Field(ge=1_000_000, description="想定WIN5総発売金額 (円)")
    carryover_yen: int = Field(ge=0, description="キャリーオーバー金額 (円)")
    effective_return_rate: float = Field(
        ge=0.0,
        description="キャリーオーバー込み実効還元率 (通常 0.70 + CO/売上)",
    )
    leg_counts: list[int] = Field(description="Leg 1〜5 のフォーメーション選定頭数")
    total_tickets: int = Field(ge=1, description="フォーメーション総点数")
    total_cost_yen: int = Field(ge=100, description="フォーメーション総購入金額 (円)")
    formation_hit_prob: float = Field(
        ge=0.0,
        le=1.0,
        description="フォーメーション全体のWIN5的中（5レース全突破）確率",
    )
    formation_expected_return_yen: int = Field(
        ge=0,
        description="フォーメーション全体の期待回収金額 (円)",
    )
    formation_ev: float = Field(
        ge=0.0,
        description="フォーメーション全体の期待値倍率 (期待回収額 / 総購入額)",
    )
    median_estimated_payout_yen: int = Field(
        ge=100,
        description="フォーメーション内買い目の推定配当中央値 (円)",
    )
    chaos_leg_count: int = Field(ge=0, le=5, description="波乱・ハンデ・カオス対象レース数")
    ai_trap_favorite_count: int = Field(
        ge=0,
        le=5,
        description="1番人気/大衆AI1位が危険トラップと判定されたレース数",
    )
    single_banker_count: int = Field(
        ge=0,
        le=5,
        description="1頭シングル突破軸として選定されたレース数",
    )
    win5_attractiveness_score: float = Field(
        ge=0.0,
        le=100.0,
        description="WIN5 総合参戦魅力度スコア (0〜100)",
    )
    recommended_action: str = Field(
        description="参戦推奨アクション (invest_win5 / small_formation / skip_win5)"
    )
    recommendation_reason_ja: str = Field(description="WIN5 参戦・見送りの定量根拠要約")
    intraday_sync: IntradaySyncSummary | None = Field(
        default=None,
        description="実行前に同期した当日先行確定レース結果サマリー",
    )
    legs: list[Win5LegAnalysis] = Field(description="Leg 1〜5 の各レース分析・選定馬")
    top_combinations: list[Win5CombinationTicket] = Field(
        default_factory=list,
        description="フォーメーション内の高期待値上位組合せ一覧",
    )


class Win5WeekendComparisonReport(BaseModel):
    """土曜 vs 日曜など2開催日の WIN5 構造的期待値・参戦優位度の定量比較レポート。"""

    primary_date: str = Field(description="比較対象日A (例: 土曜 YYYYMMDD)")
    compare_date: str = Field(description="比較対象日B (例: 日曜 YYYYMMDD)")
    primary_report: Win5SimulationReport = Field(description="対象日AのWIN5シミュレーション")
    compare_report: Win5SimulationReport = Field(description="対象日BのWIN5シミュレーション")
    recommended_date: str = Field(
        description="より参戦期待値が高い推奨開催日 (YYYYMMDD または skip_both)"
    )
    ev_advantage_ratio: float = Field(
        ge=0.0,
        description="推奨日の非推奨日に対するフォーメーションEV優位倍率",
    )
    score_diff: float = Field(description="魅力度スコア差 (compare - primary)")
    comparison_summary_ja: str = Field(description="2開催日のWIN5構造比較・結論サマリー")


FeedbackContextBundle.model_rebuild()
HybridPipelineResult.model_rebuild()
