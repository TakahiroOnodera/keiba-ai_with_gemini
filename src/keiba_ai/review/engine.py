"""確定実績テレメトリ突合による2段階AI自動回顧（定量即時回顧 + Gemini深掘り反省）と次走FB注入。

1. 定量自動回顧 (APIコスト0):
   事前予測スナップショット・実戦台帳・確定テレメトリ（ラップペース差・外回しロス・上がり優位度）を突合し、
   勝因/敗因カテゴリ分類・馬場バイアス判定・次走妙味馬(next_out_value)/過剰人気警戒馬(overbet_trap)を即時抽出する。
2. Gemini深掘り回顧:
   台帳参戦レースや指定レースでは Interactions API の構造化出力で敗因と反省ルールを生成する。
3. ゼロリーク次走フィードバック注入:
   推論対象レースより前 (source_race_id < target_race_id) の直近シグナルと反省教訓のみを検索し、
   Gemini推論コンテキストへの自動注入および過学習防止ガードレール付きの微小EV補正を実行する。
"""

from __future__ import annotations

import numpy as np

from keiba_ai.config import Settings
from keiba_ai.data.feature_store import parse_course_surface_and_bucket
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.gemini.analyzer import GeminiRaceAnalyzer
from keiba_ai.ml.predictor import QuantitativePredictor, softmax_probabilities
from keiba_ai.schemas import (
    BetLedgerEntry,
    FeedbackContextBundle,
    GeminiPostMortemOutput,
    HorseEntry,
    HorseReviewSignal,
    PredictionSnapshotRecord,
    RacePayoutRecord,
    RaceReviewReport,
    RaceTelemetryRecord,
    RunningStyle,
    ScoredHorse,
)

_KNOWN_VENUES: tuple[str, ...] = (
    "札幌",
    "函館",
    "福島",
    "新潟",
    "東京",
    "中山",
    "中京",
    "京都",
    "阪神",
    "小倉",
    "門別",
    "盛岡",
    "水沢",
    "浦和",
    "船橋",
    "大井",
    "川崎",
    "金沢",
    "笠松",
    "名古屋",
    "園田",
    "姫路",
    "高知",
    "佐賀",
)

_VALID_FAILURE_CATEGORIES: frozenset[str] = frozenset(
    {
        "accurate_hit",
        "correct_skip",
        "missed_opportunity",
        "pace_misread",
        "track_frame_bias",
        "market_overtrust",
        "pure_ml_underperf",
        "completed_no_snapshot",
    }
)


def extract_venue_name(course: str) -> str:
    """開催コース文字列（例: '東京芝1800m'）から競馬場名を抽出する。"""
    for venue in _KNOWN_VENUES:
        if venue in course:
            return venue
    return ""


def _bracket_norm(entry: HorseEntry, n_runners: int) -> float:
    if entry.bracket_number >= 1:
        return (entry.bracket_number - 1.0) / 7.0
    return (entry.horse_number - 1.0) / max(n_runners - 1.0, 1.0)


def _realized_style_of(
    entry: HorseEntry,
    telemetry_by_num: dict[int, RaceTelemetryRecord],
) -> RunningStyle:
    tel = telemetry_by_num.get(entry.horse_number)
    return tel.realized_style if tel is not None else entry.running_style


def classify_realized_pace(
    pace_diff: float | None,
    entries: list[HorseEntry],
    telemetry_by_num: dict[int, RaceTelemetryRecord],
) -> str:
    """実績ペース差 (前半3F - 後半3F) または上位入線脚質から実績ペース区分を判定する。"""
    if pace_diff is not None:
        if pace_diff <= -0.8:
            return "high_pace"
        if pace_diff >= 0.8:
            return "slow_pace"
        return "middle_pace"

    if not entries:
        return "unknown"
    front_cnt = sum(
        1
        for e in entries
        if _realized_style_of(e, telemetry_by_num) in (RunningStyle.ESCAPE, RunningStyle.LEAD)
    )
    front_ratio = front_cnt / len(entries)
    top2 = [e for e in entries if e.finish_position in (1, 2)]
    top2_closers = sum(
        1
        for e in top2
        if _realized_style_of(e, telemetry_by_num) in (RunningStyle.STALK, RunningStyle.CLOSER)
    )
    if front_ratio >= 0.35 and top2 and top2_closers == len(top2):
        return "high_pace"
    if front_ratio <= 0.22 and top2 and top2_closers == 0:
        return "slow_pace"
    return "middle_pace"


def detect_track_and_style_bias(
    entries: list[HorseEntry],
    telemetry_by_num: dict[int, RaceTelemetryRecord],
    realized_pace: str,
) -> str:
    """上位入線馬の枠位置・実績通過脚質・上がり優位度から馬場・展開バイアスラベルを抽出する。"""
    n_runners = len(entries)
    top3 = [e for e in entries if e.finish_position is not None and 1 <= e.finish_position <= 3]
    if not top3:
        return "不明"

    avg_b = float(np.mean([_bracket_norm(e, n_runners) for e in top3]))
    frame_bias = ""
    if n_runners >= 6 and avg_b <= 0.32:
        frame_bias = "内枠有利"
    elif n_runners >= 6 and avg_b >= 0.68:
        frame_bias = "外枠有利"

    winner = next((e for e in top3 if e.finish_position == 1), top3[0])
    winner_style = _realized_style_of(winner, telemetry_by_num)
    front_top3 = sum(
        1
        for e in top3
        if _realized_style_of(e, telemetry_by_num) in (RunningStyle.ESCAPE, RunningStyle.LEAD)
    )
    closer_top3 = len(top3) - front_top3
    win_tel = telemetry_by_num.get(winner.horse_number)
    win_kick = win_tel.realized_closing_kick if win_tel is not None else winner.closing_kick_index

    style_bias = ""
    if front_top3 >= 2 and winner_style in (RunningStyle.ESCAPE, RunningStyle.LEAD):
        style_bias = "前残りバイアス"
    elif closer_top3 >= 2 and (
        winner_style in (RunningStyle.STALK, RunningStyle.CLOSER)
        and (win_kick >= 0.30 or realized_pace == "high_pace")
    ):
        style_bias = "差し・追込決着"

    if frame_bias and style_bias:
        return f"{frame_bias}・{style_bias}"
    if frame_bias:
        return frame_bias
    if style_bias:
        return style_bias
    return "フラット馬場"


def extract_quantitative_horse_signals(
    race_id: str,
    entries: list[HorseEntry],
    telemetry_by_num: dict[int, RaceTelemetryRecord],
    realized_pace: str,
    track_bias_label: str,
) -> list[HorseReviewSignal]:
    """確定着順と実績テレメトリのギャップから次走妙味馬および次走過剰人気警戒馬を自動抽出する。"""
    completed = [e for e in entries if e.finish_position is not None]
    if len(completed) < 3:
        return []

    n_runners = len(completed)
    race_name = completed[0].race_name
    course = completed[0].course

    def _speed_of(e: HorseEntry) -> float:
        tel = telemetry_by_num.get(e.horse_number)
        return tel.realized_speed_fig if tel is not None else e.speed_index

    def _last3f_of(e: HorseEntry) -> float:
        tel = telemetry_by_num.get(e.horse_number)
        return tel.realized_last3f if tel is not None else e.last_3f_avg

    speed_sorted = sorted(completed, key=lambda e: (-_speed_of(e), e.horse_number))
    speed_rank_map = {e.horse_number: idx + 1 for idx, e in enumerate(speed_sorted)}

    l3f_sorted = sorted(completed, key=lambda e: (_last3f_of(e), e.horse_number))
    l3f_rank_map = {e.horse_number: idx + 1 for idx, e in enumerate(l3f_sorted)}

    signals: list[HorseReviewSignal] = []

    for entry in sorted(completed, key=lambda e: int(e.finish_position or 99)):
        pos = int(entry.finish_position or 99)
        tel = telemetry_by_num.get(entry.horse_number)
        out_loss = tel.realized_outside_loss if tel is not None else 0.0
        kick = tel.realized_closing_kick if tel is not None else entry.closing_kick_index
        style = _realized_style_of(entry, telemetry_by_num)
        sp_rank = speed_rank_map[entry.horse_number]
        l3f_rank = l3f_rank_map[entry.horse_number]
        b_norm = _bracket_norm(entry, n_runners)

        # 1. 次走妙味・巻き返し候補 (2着以下の不利・ロス・バイアス逆行馬)
        if pos >= 2:
            val_tags: list[str] = []
            reasons: list[str] = []

            if out_loss >= 2.0 and (pos <= 7 or kick >= 0.25 or sp_rank <= 4):
                val_tags.append("外回し距離ロス大")
                reasons.append(f"3〜4角外回しロス({out_loss:.1f})を抱えながら{pos}着善戦")

            if (
                realized_pace == "high_pace"
                and style in (RunningStyle.ESCAPE, RunningStyle.LEAD)
                and pos <= 6
            ):
                val_tags.append("ハイペース先行粘り")
                reasons.append(f"前傾ハイペースを先行して{pos}着に粘走し着順以上の持久力")

            if (
                (realized_pace == "slow_pace" or "前残り" in track_bias_label)
                and style in (RunningStyle.STALK, RunningStyle.CLOSER)
                and (kick >= 0.35 or l3f_rank == 1)
                and pos <= 7
            ):
                val_tags.append("展開逆行の末脚優秀")
                reasons.append(
                    f"{track_bias_label}を後方から上がり{l3f_rank}位(対R差{kick:+.2f}s)で猛追{pos}着"
                )

            if "内枠有利" in track_bias_label and b_norm >= 0.70 and pos <= 5 and sp_rank <= 4:
                val_tags.append("内有利馬場の外枠健闘")
                reasons.append(f"内枠有利馬場の外枠から指数{sp_rank}位で{pos}着健闘")

            incident = (tel.realized_incident_note if tel is not None else "").strip()
            excused_tokens = ("進路狭", "不利", "詰ま", "接触", "落鉄", "躓", "出遅")
            if (
                incident
                and "斜行癖注意" not in incident
                and any(t in incident for t in excused_tokens)
                and (pos <= 10 or kick >= 0.15 or sp_rank <= 5)
            ):
                val_tags.append(f"物理的不利({incident[:18]})")
                reasons.append(f"備考・制裁記録[{incident}]の不利を受けながら{pos}着")

            if pos >= 4 and sp_rank <= 2 and kick >= 0.20 and not val_tags:
                val_tags.append("着順以上の高指数")
                reasons.append(f"{pos}着敗戦もレース内スピード指数{sp_rank}位・対R上り{kick:+.2f}s")

            if val_tags:
                sev = min(
                    1.0,
                    0.35 + 0.18 * len(val_tags) + 0.07 * min(out_loss, 3.0) + 0.12 * max(kick, 0.0),
                )
                adj = min(0.12, 0.04 + 0.08 * sev)
                signals.append(
                    HorseReviewSignal(
                        source_race_id=race_id,
                        source_race_name=race_name,
                        source_course=course,
                        horse_number=entry.horse_number,
                        horse_name=entry.horse_name,
                        finish_position=pos,
                        signal_type="next_out_value",
                        severity=round(sev, 3),
                        logit_adjustment=round(adj, 4),
                        tags=val_tags,
                        reason=" / ".join(reasons) + "。次走スムーズなら期待値上昇。",
                        source="quant",
                    )
                )
                continue

        # 2. 次走過剰人気警戒・恵まれ好走馬 (1〜3着だが展開・内ラチ恩恵のみで素点平凡)
        if 1 <= pos <= 3:
            favored_trip = (
                style in (RunningStyle.ESCAPE, RunningStyle.LEAD)
                and out_loss <= 0.5
                and (
                    realized_pace == "slow_pace"
                    or "前残り" in track_bias_label
                    or ("内枠有利" in track_bias_label and b_norm <= 0.25)
                )
            )
            mediocre_fig = kick <= -0.15 and sp_rank >= max(3, pos + 2)
            if favored_trip and mediocre_fig:
                sev_t = min(0.90, 0.45 + 0.10 * max(0, sp_rank - pos))
                adj_t = -min(0.10, 0.03 + 0.07 * sev_t)
                signals.append(
                    HorseReviewSignal(
                        source_race_id=race_id,
                        source_race_name=race_name,
                        source_course=course,
                        horse_number=entry.horse_number,
                        horse_name=entry.horse_name,
                        finish_position=pos,
                        signal_type="overbet_trap",
                        severity=round(sev_t, 3),
                        logit_adjustment=round(adj_t, 4),
                        tags=["展開・馬場恵まれ", "素点指数平凡"],
                        reason=(
                            f"{track_bias_label}をロスなく先行して{pos}着確保も、"
                            f"実績指数{sp_rank}位・対R上り{kick:+.2f}sと内容は平凡。次走過剰人気警戒。"
                        ),
                        source="quant",
                    )
                )

    return sorted(signals, key=lambda s: (-s.severity, s.horse_number))


def _synthesize_course_lesson(
    course: str,
    track_condition: str,
    failure_category: str,
    predicted_pace: str,
    realized_pace: str,
    track_bias_label: str,
    winner_pure_rank: int | None,
    winner_market_rank: int | None,
) -> str:
    """コース×馬場条件の次回予想プロンプトへ注入する簡潔な反省ルールを生成する。"""
    prefix = f"{course}({track_condition})"
    if failure_category == "pace_misread":
        return (
            f"{prefix}: 事前想定({predicted_pace})に対し実績は{realized_pace}へ乖離。"
            f"先行馬比率だけで決めつけず{track_bias_label}への耐性馬を相手に残すこと。"
        )
    if failure_category == "track_frame_bias":
        return (
            f"{prefix}: {track_bias_label}が強く作用。能力指数上位でも外回し距離ロスや"
            f"バイアス逆行脚質の人気馬は過信せず、枠・立ち回り優位馬のEVを優先評価すること。"
        )
    if failure_category == "market_overtrust":
        return (
            f"{prefix}: 市場過剰人気馬の信頼で失点。市場人気と純粋ML順位の乖離が負の危険人気馬は"
            f"軸から外し、純粋ML上位の妙味穴馬から連勝式を構築すること。"
        )
    if failure_category == "missed_opportunity":
        return (
            f"{prefix}: 見送り判定も純粋ML{winner_pure_rank}位({winner_market_rank}番人気)が勝利。"
            f"純粋ML上位×市場過小評価馬が存在する混戦では少額ワイド・馬連参戦を検討すること。"
        )
    if track_bias_label != "フラット馬場" and track_bias_label != "不明":
        return (
            f"{prefix}: 直近同条件では『{track_bias_label}』(ペース:{realized_pace})が観測。"
            f"枠順とコーナー距離ロスの影響を織り込んで買い目を絞ること。"
        )
    return ""


def build_quantitative_race_review(
    race_id: str,
    entries: list[HorseEntry],
    telemetry: list[RaceTelemetryRecord],
    snapshot: PredictionSnapshotRecord | None = None,
    ledger_entries: list[BetLedgerEntry] | None = None,
    fallback_scored: list[ScoredHorse] | None = None,
) -> RaceReviewReport:
    """APIコスト0で事前予測スナップショット・台帳・確定テレメトリを突合し回顧レポートを構築する。"""
    completed = [e for e in entries if e.finish_position is not None]
    if not completed:
        raise ValueError(f"確定着順データが存在しないため回顧を実行できません: {race_id}")

    first = completed[0]
    venue_name = extract_venue_name(first.course)
    surface, dist_bucket = parse_course_surface_and_bucket(first.course)
    telemetry_by_num = {t.horse_number: t for t in telemetry}
    pace_diff = next((t.race_pace_diff for t in telemetry if t.race_pace_diff is not None), None)

    realized_pace = classify_realized_pace(pace_diff, completed, telemetry_by_num)
    track_bias = detect_track_and_style_bias(completed, telemetry_by_num, realized_pace)

    scored_ref = snapshot.scored_horses if snapshot is not None else (fallback_scored or [])
    scored_by_num = {s.horse_number: s for s in scored_ref}

    winner = min(completed, key=lambda e: (int(e.finish_position or 99), e.horse_number))
    winner_sc = scored_by_num.get(winner.horse_number)
    winner_pure_rank = winner_sc.pure_rank if winner_sc is not None else None
    winner_mkt_rank = winner_sc.market_rank if winner_sc is not None else None

    brier: float | None = None
    if scored_by_num:
        probs = np.array(
            [
                scored_by_num[e.horse_number].win_prob
                for e in completed
                if e.horse_number in scored_by_num
            ],
            dtype=np.float64,
        )
        ys = np.array(
            [
                1.0 if e.finish_position == 1 else 0.0
                for e in completed
                if e.horse_number in scored_by_num
            ],
            dtype=np.float64,
        )
        if len(probs) == len(completed) and len(probs) > 0:
            brier = round(float(np.mean((probs - ys) ** 2)), 4)

    has_snap = snapshot is not None
    predicted_pace = snapshot.pace_scenario if snapshot is not None else "no_snapshot"
    top_pick_num = (
        snapshot.top_pick_horse_number
        if snapshot is not None
        else (scored_ref[0].horse_number if scored_ref else None)
    )
    top_pick_entry = next((e for e in completed if e.horse_number == top_pick_num), None)
    top_pick_pos = top_pick_entry.finish_position if top_pick_entry is not None else None
    top_pick_sc = scored_by_num.get(top_pick_num) if top_pick_num is not None else None
    top_pick_tel = telemetry_by_num.get(top_pick_num) if top_pick_num is not None else None

    l_entries = ledger_entries or []
    has_ledger = len(l_entries) > 0
    staked_yen = sum(it.stake_yen for it in l_entries if it.status in ("hit", "miss"))
    payout_yen = sum(it.payout_yen for it in l_entries if it.status in ("hit", "miss"))
    any_ledger_hit = any(it.status == "hit" for it in l_entries)

    # 勝因・敗因カテゴリの自動判定
    if has_ledger and (payout_yen > staked_yen or (any_ledger_hit and payout_yen >= staked_yen)):
        failure_cat = "accurate_hit"
    elif not has_snap and not has_ledger:
        failure_cat = "completed_no_snapshot"
    elif has_snap and snapshot is not None and not snapshot.should_invest and not has_ledger:
        if (
            winner_sc is not None
            and winner_sc.pure_rank <= 3
            and winner_sc.rank_divergence >= 2
            and winner.odds >= 6.0
        ):
            failure_cat = "missed_opportunity"
        else:
            failure_cat = "correct_skip"
    elif not has_ledger and top_pick_pos == 1:
        failure_cat = "accurate_hit"
    else:
        pace_mismatch = (
            predicted_pace in ("high_pace", "slow_pace")
            and realized_pace in ("high_pace", "slow_pace")
            and predicted_pace != realized_pace
        )
        top_out_loss = top_pick_tel.realized_outside_loss if top_pick_tel is not None else 0.0
        bias_hurt = top_out_loss >= 2.0 or (
            track_bias != "フラット馬場" and top_pick_pos is not None and top_pick_pos >= 4
        )
        overbet_pick = top_pick_sc is not None and (
            top_pick_sc.rank_divergence <= -2
            or (top_pick_sc.market_rank <= 2 and top_pick_sc.pure_rank >= 4)
        )
        if pace_mismatch:
            failure_cat = "pace_misread"
        elif overbet_pick:
            failure_cat = "market_overtrust"
        elif bias_hurt:
            failure_cat = "track_frame_bias"
        else:
            failure_cat = "pure_ml_underperf"

    horse_signals = extract_quantitative_horse_signals(
        race_id=race_id,
        entries=completed,
        telemetry_by_num=telemetry_by_num,
        realized_pace=realized_pace,
        track_bias_label=track_bias,
    )

    pace_diff_lbl = f"{pace_diff:+.2f}s" if pace_diff is not None else "ラップ未取得"
    pace_diag = (
        f"想定ペース: {predicted_pace} → 実績ペース: {realized_pace} (前後半差: {pace_diff_lbl}) / "
        f"観測バイアス: {track_bias}"
    )

    val_names = [
        f"{s.horse_number}番{s.horse_name}"
        for s in horse_signals
        if s.signal_type == "next_out_value"
    ]
    sig_note = f" 次走注目: {', '.join(val_names[:3])}。" if val_names else ""
    ledger_note = (
        f" [台帳投資 ¥{staked_yen:,} → 払戻 ¥{payout_yen:,}]"
        if has_ledger and staked_yen > 0
        else ""
    )
    pick_note = (
        f"事前軸 {top_pick_num}番は{top_pick_pos}着。"
        if top_pick_num is not None and top_pick_pos is not None
        else ""
    )
    win_rank_note = (
        f"(純粋ML{winner_pure_rank}位/{winner_mkt_rank}番人気)"
        if winner_pure_rank is not None and winner_mkt_rank is not None
        else ""
    )
    exec_summary = (
        f"1着 {winner.horse_number}番{winner.horse_name}{win_rank_note}。"
        f"{pick_note}分類={failure_cat}{ledger_note}。{sig_note}"
    ).strip()

    lesson = _synthesize_course_lesson(
        course=first.course,
        track_condition=first.track_condition,
        failure_category=failure_cat,
        predicted_pace=predicted_pace,
        realized_pace=realized_pace,
        track_bias_label=track_bias,
        winner_pure_rank=winner_pure_rank,
        winner_market_rank=winner_mkt_rank,
    )

    return RaceReviewReport(
        race_id=race_id,
        race_name=first.race_name,
        course=first.course,
        venue_name=venue_name,
        surface=surface,
        distance_bucket=dist_bucket,
        track_condition=first.track_condition,
        review_mode="quant",
        has_pre_snapshot=has_snap,
        has_ledger_bets=has_ledger,
        predicted_pace=predicted_pace,
        realized_pace=realized_pace,
        realized_pace_diff=pace_diff,
        track_bias_label=track_bias,
        top_pick_horse_number=top_pick_num,
        top_pick_finish_position=top_pick_pos,
        winner_horse_number=winner.horse_number,
        winner_horse_name=winner.horse_name,
        winner_pure_rank=winner_pure_rank,
        winner_market_rank=winner_mkt_rank,
        brier_score=brier,
        ledger_staked_yen=staked_yen,
        ledger_payout_yen=payout_yen,
        failure_category=failure_cat,
        executive_summary=exec_summary,
        pace_and_bias_diagnosis=pace_diag,
        course_lesson=lesson,
        horse_signals=horse_signals,
        used_model=None,
    )


def format_post_mortem_prompt(
    quant_report: RaceReviewReport,
    entries: list[HorseEntry],
    telemetry_by_num: dict[int, RaceTelemetryRecord],
    snapshot: PredictionSnapshotRecord | None,
    ledger_entries: list[BetLedgerEntry],
    payouts: list[RacePayoutRecord],
) -> str:
    """Gemini Interactions API の事後回顧用に事前予想 vs 確定実績テレメトリを構造化整形する。"""
    lines = [
        f"レースID: {quant_report.race_id} | {quant_report.race_name}",
        f"コース・馬場: {quant_report.course} ({quant_report.track_condition})",
        (
            f"定量一次診断: 分類={quant_report.failure_category} | "
            f"{quant_report.pace_and_bias_diagnosis}"
        ),
    ]
    if snapshot is not None:
        lines.append(
            f"事前予想: モード={snapshot.score_mode}, 参戦判定={snapshot.should_invest}, "
            f"想定ペース={snapshot.pace_scenario}, "
            f"事前軸={snapshot.top_pick_horse_number}番{snapshot.top_pick_horse_name}"
        )
        if snapshot.strategy is not None:
            t_desc = ", ".join(
                f"{t.bet_type}[{'-'.join(str(n) for n in t.horse_numbers)}]({t.allocation_pct}%)"
                for t in snapshot.strategy.tickets
            )
            lines.append(f"事前Gemini展開推論: {snapshot.strategy.pace_analysis}")
            lines.append(f"事前推奨買い目: {t_desc}")

    if ledger_entries:
        l_desc = ", ".join(
            f"{it.bet_type}{it.combination}:¥{it.stake_yen}→{it.status}(払戻¥{it.payout_yen})"
            for it in ledger_entries
        )
        lines.append(f"実戦ベット台帳結果: {l_desc}")

    if payouts:
        p_desc = ", ".join(f"{p.bet_type}{p.combination}=¥{p.payout_yen}" for p in payouts[:10])
        lines.append(f"確定払戻: {p_desc}")

    scored_by_num = (
        {s.horse_number: s for s in snapshot.scored_horses} if snapshot is not None else {}
    )
    lines.append("--- 確定着順 × 実績テレメトリ × 事前評価比較 ---")
    for e in sorted(entries, key=lambda x: (int(x.finish_position or 99), x.horse_number)):
        tel = telemetry_by_num.get(e.horse_number)
        sc = scored_by_num.get(e.horse_number)
        sp_fig = tel.realized_speed_fig if tel is not None else e.speed_index
        l3f = tel.realized_last3f if tel is not None else e.last_3f_avg
        kick = tel.realized_closing_kick if tel is not None else e.closing_kick_index
        out_l = tel.realized_outside_loss if tel is not None else 0.0
        st_val = tel.realized_style.value if tel is not None else e.running_style.value
        pre_str = (
            f"事前純粋ML:{sc.pure_rank}位({sc.pure_win_prob:.1%})/市場{sc.market_rank}人({e.odds}倍)"
            if sc is not None
            else f"単勝{e.odds}倍"
        )
        lines.append(
            f"{e.finish_position}着: {e.horse_number}番 {e.horse_name} "
            f"(枠{e.bracket_number}, {e.jockey_name}) | {pre_str} | "
            f"実績脚質:{st_val}, 実績指数:{sp_fig:.1f}, 上3F:{l3f:.1f}s(対R{kick:+.2f}s), "
            f"3-4角外ロス:{out_l:.1f}"
        )

    if quant_report.horse_signals:
        lines.append("--- 定量テレメトリが自動検知した一次シグナル候補 ---")
        for sig in quant_report.horse_signals:
            lines.append(
                f"{sig.horse_number}番 {sig.horse_name} ({sig.finish_position}着) "
                f"[{sig.signal_type}]: {sig.reason}"
            )
    return "\n".join(lines)


def merge_gemini_post_mortem(
    quant_report: RaceReviewReport,
    gemini_out: GeminiPostMortemOutput,
    entries: list[HorseEntry],
    used_model: str | None,
) -> RaceReviewReport:
    """定量回顧結果と Gemini 構造化回顧出力を統合し、実在馬番検証済みのレポートを生成する。"""
    entry_by_num = {e.horse_number: e for e in entries if e.finish_position is not None}
    merged_by_num = {s.horse_number: s for s in quant_report.horse_signals}

    for item in gemini_out.next_out_horses:
        ent = entry_by_num.get(item.horse_number)
        if ent is None or ent.finish_position is None:
            continue
        pos = int(ent.finish_position)
        sev = round(min(max(float(item.severity), 0.1), 1.0), 3)
        if item.signal_type == "next_out_value":
            if pos == 1:
                # 1着馬は既に勝利しており市場に織り込まれやすいため補正幅を抑制
                adj = round(min(0.05, 0.02 + 0.03 * sev), 4)
            else:
                adj = round(min(0.12, 0.04 + 0.08 * sev), 4)
        else:
            adj = round(-min(0.10, 0.03 + 0.07 * sev), 4)

        existing = merged_by_num.get(item.horse_number)
        combined_tags = list(dict.fromkeys([*(existing.tags if existing else []), *item.tags]))[:4]
        merged_by_num[item.horse_number] = HorseReviewSignal(
            source_race_id=quant_report.race_id,
            source_race_name=quant_report.race_name,
            source_course=quant_report.course,
            horse_number=ent.horse_number,
            horse_name=ent.horse_name,
            finish_position=pos,
            signal_type=item.signal_type,
            severity=max(sev, existing.severity if existing else 0.0),
            logit_adjustment=adj,
            tags=combined_tags,
            reason=item.reason.strip() or (existing.reason if existing else ""),
            source="gemini",
        )

    cat = (
        gemini_out.failure_category.strip()
        if gemini_out.failure_category.strip() in _VALID_FAILURE_CATEGORIES
        else quant_report.failure_category
    )
    sorted_sigs = sorted(merged_by_num.values(), key=lambda s: (-s.severity, s.horse_number))

    return quant_report.model_copy(
        update={
            "review_mode": "gemini",
            "failure_category": cat,
            "executive_summary": gemini_out.executive_summary.strip()
            or quant_report.executive_summary,
            "pace_and_bias_diagnosis": (
                gemini_out.pace_and_bias_diagnosis.strip() or quant_report.pace_and_bias_diagnosis
            ),
            "course_lesson": gemini_out.course_lesson.strip() or quant_report.course_lesson,
            "horse_signals": sorted_sigs,
            "used_model": used_model,
        }
    )


def run_race_review(
    repository: RaceDataRepository,
    race_id: str,
    predictor: QuantitativePredictor | None = None,
    analyzer: GeminiRaceAnalyzer | None = None,
    settings: Settings | None = None,
    prefer_gemini: bool | None = None,
) -> RaceReviewReport:
    """指定確定レースの自動回顧（定量即時 + 条件付きGemini深掘り）を実行し DuckDB に保存する。

    prefer_gemini:
      - False: APIコスト0の定量自動回顧のみ実行
      - True : Gemini深掘り回顧を強制実行
      - None : 実戦台帳登録レースかつ API キー設定済みの場合のみ Gemini 深掘り回顧へ自動昇格
    """
    eff_settings = settings or Settings.from_env()
    entries = repository.get_race_entries(race_id)
    if not entries:
        raise ValueError(f"指定された race_id の出走データが存在しません: {race_id}")
    completed = [e for e in entries if e.finish_position is not None]
    if not completed:
        raise ValueError(f"確定着順が未登録のためレース回顧を実行できません: {race_id}")

    telemetry = repository.get_race_telemetry(race_id)
    snapshot = repository.get_prediction_snapshot(race_id)
    ledger_entries = repository.get_race_ledger_entries(race_id)
    payouts = repository.get_race_payouts(race_id)

    fallback_scored: list[ScoredHorse] | None = None
    if snapshot is None and predictor is not None:
        fallback_scored = predictor.score_race(completed, mode="benter")

    quant_report = build_quantitative_race_review(
        race_id=race_id,
        entries=completed,
        telemetry=telemetry,
        snapshot=snapshot,
        ledger_entries=ledger_entries,
        fallback_scored=fallback_scored,
    )

    eff_analyzer = analyzer or GeminiRaceAnalyzer(settings=eff_settings)
    should_call_gemini = False
    if prefer_gemini is True:
        should_call_gemini = True
    elif prefer_gemini is None:
        should_call_gemini = (
            eff_settings.auto_gemini_review_on_ledger
            and bool(ledger_entries)
            and eff_analyzer.can_invoke_interactions
        )

    final_report = quant_report
    if should_call_gemini:
        telemetry_by_num = {t.horse_number: t for t in telemetry}
        prompt = format_post_mortem_prompt(
            quant_report=quant_report,
            entries=completed,
            telemetry_by_num=telemetry_by_num,
            snapshot=snapshot,
            ledger_entries=ledger_entries,
            payouts=payouts,
        )
        try:
            gemini_out = eff_analyzer.synthesize_race_review(prompt)
            final_report = merge_gemini_post_mortem(
                quant_report=quant_report,
                gemini_out=gemini_out,
                entries=completed,
                used_model=eff_analyzer.last_used_model,
            )
        except Exception:
            if prefer_gemini is True:
                raise
            # 結果取込時のバックグラウンド自動昇格時はネットワーク障害等でも定量回顧を確実に保存する
            final_report = quant_report

    repository.save_race_review(final_report)
    return final_report


def apply_feedback_to_scored_horses(
    repository: RaceDataRepository,
    entries: list[HorseEntry],
    scored_horses: list[ScoredHorse],
    enable_ev_adjustment: bool = True,
    max_logit_delta: float = 0.10,
) -> tuple[list[ScoredHorse], FeedbackContextBundle]:
    """対象レースより前の回顧シグナル・コース反省ルールをゼロリーク検索し、スコアと文脈へ反映する。"""
    if not entries or not scored_horses:
        return scored_horses, FeedbackContextBundle(target_race_id="")

    race_id = entries[0].race_id
    course = entries[0].course
    venue_name = extract_venue_name(course)
    surface, dist_bucket = parse_course_surface_and_bucket(course)
    horse_names = [e.horse_name for e in entries]

    prior_sig_map = repository.fetch_prior_horse_review_signals(
        horse_names=horse_names,
        before_race_id=race_id,
        max_starts_ago=2,
    )
    course_lessons = repository.fetch_prior_course_lessons(
        venue_name=venue_name,
        surface=surface,
        distance_bucket=dist_bucket,
        before_race_id=race_id,
        limit=3,
    )

    if not prior_sig_map and not course_lessons:
        return scored_horses, FeedbackContextBundle(target_race_id=race_id)

    matched_signals: list[HorseReviewSignal] = []
    entry_by_num = {e.horse_number: e for e in entries}

    ordered_scored = list(scored_horses)
    base_probs = np.array([max(s.win_prob, 1e-6) for s in ordered_scored], dtype=np.float64)
    logit_deltas = np.zeros(len(ordered_scored), dtype=np.float64)
    notes_by_num: dict[int, tuple[str, str]] = {}

    for idx, sc in enumerate(ordered_scored):
        hit = prior_sig_map.get(sc.horse_name)
        if hit is None:
            continue
        sig, starts_ago = hit
        matched_signals.append(sig)
        recency_lbl = "前走" if starts_ago == 1 else f"{starts_ago}走前"
        recency_w = 1.0 if starts_ago == 1 else 0.40
        tag_lbl = "/".join(sig.tags) if sig.tags else sig.signal_type
        prefix = "★次走妙味" if sig.signal_type == "next_out_value" else "⚠過剰人気警戒"
        notes_by_num[sc.horse_number] = (
            sig.signal_type,
            f"{prefix}({recency_lbl}{sig.finish_position}着:{tag_lbl}) {sig.reason}",
        )

        raw_delta = sig.logit_adjustment * recency_w
        ent = entry_by_num.get(sc.horse_number)
        odds_val = ent.odds if ent is not None else sc.odds
        if sig.signal_type == "next_out_value" and odds_val < 2.2:
            # 既に断然人気に推されている場合は妙味織り込み済みとして上方補正を抑制
            raw_delta *= 0.35
        elif sig.signal_type == "overbet_trap" and odds_val >= 25.0:
            # 既に市場から人気薄で見放されている場合は下方ペナルティを抑制
            raw_delta *= 0.35

        cap = max(0.0, min(float(max_logit_delta), 0.30))
        logit_deltas[idx] = float(np.clip(raw_delta, -cap, cap))

    do_adjust = bool(
        enable_ev_adjustment and max_logit_delta > 0.0 and np.any(np.abs(logit_deltas) > 1e-9)
    )
    if do_adjust:
        adj_probs = softmax_probabilities(np.log(base_probs) + logit_deltas)
    else:
        adj_probs = base_probs

    updated_list: list[ScoredHorse] = []
    for idx, sc in enumerate(ordered_scored):
        sig_info = notes_by_num.get(sc.horse_number)
        new_prob = float(adj_probs[idx])
        delta_p = round(new_prob - sc.win_prob, 4) if do_adjust else 0.0
        new_ev = round(new_prob * sc.odds, 4) if do_adjust else sc.expected_value
        updated_list.append(
            sc.model_copy(
                update={
                    "win_prob": round(new_prob, 4) if do_adjust else sc.win_prob,
                    "expected_value": new_ev,
                    "feedback_signal": sig_info[0] if sig_info else None,
                    "feedback_note": sig_info[1] if sig_info else "",
                    "feedback_prob_delta": delta_p,
                }
            )
        )

    updated_list.sort(key=lambda item: (item.expected_value, item.pure_win_prob), reverse=True)
    matched_signals.sort(key=lambda s: (-s.severity, s.horse_number))

    bundle = FeedbackContextBundle(
        target_race_id=race_id,
        matched_horse_signals=matched_signals,
        course_lessons=course_lessons,
        applied_ev_adjustment=do_adjust,
    )
    return updated_list, bundle
