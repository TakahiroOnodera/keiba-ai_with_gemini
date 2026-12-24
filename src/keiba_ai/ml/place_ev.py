"""オッズ循環遮断 Pureアンカー × コース過去実データ ベイズ補正による馬券内期待値エンジン。

標準 Benter 較正（市場単勝オッズへの高依存）で発生しやすい「予想オッズ・人気通りの出力」を遮断し、
以下の3段階で真の馬券内確率（複勝圏内率）と推定複勝配当・馬券内期待値（Place EV）を算出する。

1. DuckDB の過去確定レース（PIT リーク防止境界 `race_id < target_race_id`）から
   当該コース（標本不足時は芝/ダート×距離帯フォールバック）および同名重賞の
   5軸好走実績（枠帯・季節ブレンド・距離ローテ・前走上がり3F順位率・脚質・馬齢）を
   Empirical Bayes 平滑化で抽出する。
2. 41次元オッズ非参照 Pure モデル単勝確率と市場暗示勝率を対数オッズ空間で混合
   （均一ダミーオッズ入力時は自動的に 100% Pure 独立、かつ単勝 70 倍以上の大穴は
   JRA 実証複勝上限に基づくテールガードで過大評価を抑制）した上でコース傾向倍率を乗じる。
3. Stern/MC 混合 Harville 確率（`compute_blended_exotic_tables`）による真の3着内率と、
   JRA パリミュチュエル複勝配分シミュレーション（実複勝下限オッズ取得時はブレンド）から
   馬券内期待値・軸候補・高EV穴馬・危険人気馬を判定する。
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from keiba_ai.gemini.analyzer import is_uniform_dummy_odds
from keiba_ai.ml.exotic import compute_blended_exotic_tables
from keiba_ai.ml.predictor import _extract_horse_age_and_female
from keiba_ai.schemas import (
    CourseEmpiricalProfile,
    CourseTrendBucketStat,
    HorseEntry,
    PlaceEvRankingItem,
    PlaceEvRankingReport,
)

_AGE_DIGITS_RE = re.compile(r"(\d+)$")

_BUCKET_SPECS: tuple[tuple[str, str, str], ...] = (
    ("bracket", "inner", "内枠(1-2枠)"),
    ("bracket", "mid_in", "中内枠(3-4枠)"),
    ("bracket", "mid_out", "中外枠(5-6枠)"),
    ("bracket", "outer7", "7枠"),
    ("bracket", "outer8", "大外8枠"),
    ("dist_rotation", "shorten", "距離短縮"),
    ("dist_rotation", "same", "同距離"),
    ("dist_rotation", "lengthen", "距離延長"),
    ("prev_last3f", "fast", "前走上がり上位25%"),
    ("prev_last3f", "mid", "前走上がり中位"),
    ("prev_last3f", "slow", "前走上がり下位"),
    ("running_style", "escape", "逃げ"),
    ("running_style", "lead", "先行"),
    ("running_style", "stalk", "差し"),
    ("running_style", "closer", "追込"),
    ("age", "age3", "3歳"),
    ("age", "age4", "4歳"),
    ("age", "age5", "5歳"),
    ("age", "age6p", "6歳以上"),
)

_DIM_LABELS: dict[str, str] = {
    "bracket": "枠帯",
    "dist_rotation": "距離変化",
    "prev_last3f": "前走末脚",
    "running_style": "脚質",
    "age": "馬齢",
}


def _parse_age_bucket(sex_age: str) -> str | None:
    """性齢文字列（例: '牝4'）から馬齢バケットキーを返す。"""
    m = _AGE_DIGITS_RE.search(sex_age.strip())
    if not m:
        return None
    age = int(m.group(1))
    if age <= 3:
        return "age3"
    if age == 4:
        return "age4"
    if age == 5:
        return "age5"
    return "age6p"


def _bracket_bucket(br: int) -> str | None:
    """枠番 (1〜8) を 5 区分バケットキーへ分類する。"""
    if 1 <= br <= 2:
        return "inner"
    if 3 <= br <= 4:
        return "mid_in"
    if 5 <= br <= 6:
        return "mid_out"
    if br == 7:
        return "outer7"
    if br == 8:
        return "outer8"
    return None


def _last3f_bucket(l3_val: float) -> str:
    """前走上がり3F順位率 (1.0=最速1位〜0.0=最下位) を 3 区分バケットキーへ分類する。"""
    if l3_val >= 0.75:
        return "fast"
    if l3_val >= 0.30:
        return "mid"
    return "slow"


def _classify_row_buckets(row: dict[str, Any]) -> dict[str, str]:
    """過去確定走レコード辞書から各集計軸のバケットキーを抽出する。"""
    out: dict[str, str] = {}
    br_key = _bracket_bucket(int(row.get("bracket_number") or 0))
    if br_key is not None:
        out["bracket"] = br_key

    dc = row.get("distance_change_m")
    if dc is not None:
        dc_val = float(dc)
        if dc_val < -50.0:
            out["dist_rotation"] = "shorten"
        elif dc_val > 50.0:
            out["dist_rotation"] = "lengthen"
        else:
            out["dist_rotation"] = "same"

    l3r = row.get("prev_last3f_rank_pct")
    if l3r is not None:
        out["prev_last3f"] = _last3f_bucket(float(l3r))

    style = str(row.get("running_style") or "").strip().lower()
    if style in ("escape", "lead", "stalk", "closer"):
        out["running_style"] = style

    age_b = _parse_age_bucket(str(row.get("sex_age") or ""))
    if age_b is not None:
        out["age"] = age_b
    return out


def _classify_entry_buckets(entry: HorseEntry) -> dict[str, str]:
    """出走馬 HorseEntry からコース傾向照合用の各軸バケットキーを抽出する。"""
    out: dict[str, str] = {}
    br_key = _bracket_bucket(entry.bracket_number)
    if br_key is not None:
        out["bracket"] = br_key

    if entry.distance_change_m is not None:
        dc_val = float(entry.distance_change_m)
        if dc_val < -50.0:
            out["dist_rotation"] = "shorten"
        elif dc_val > 50.0:
            out["dist_rotation"] = "lengthen"
        else:
            out["dist_rotation"] = "same"

    if entry.prev_last3f_rank_pct is not None:
        out["prev_last3f"] = _last3f_bucket(float(entry.prev_last3f_rank_pct))

    style = entry.running_style.value
    if style in ("escape", "lead", "stalk", "closer"):
        out["running_style"] = style

    age_val, _ = _extract_horse_age_and_female(entry)
    if age_val > 0:
        if age_val <= 3.0:
            out["age"] = "age3"
        elif age_val == 4.0:
            out["age"] = "age4"
        elif age_val == 5.0:
            out["age"] = "age5"
        else:
            out["age"] = "age6p"
    return out


def _is_same_season(month_a: int | None, month_b: int | None) -> bool:
    """開催月同士が ±1 ヶ月（12月↔1月跨ぎ含む）の同季節かを判定する。"""
    if month_a is None or month_b is None:
        return False
    diff = abs(month_a - month_b)
    return diff <= 1 or diff >= 11


def build_course_empirical_profile(
    stats_payload: dict[str, Any],
    target_race_id: str = "",
    prior_strength: float = 20.0,
) -> CourseEmpiricalProfile:
    """過去確定走サマリーから Empirical Bayes コース傾向プロファイルを構築する。"""
    course = str(stats_payload.get("course") or "")
    scope_label = str(stats_payload.get("scope_label") or course or "コース集計なし")
    before_race_id = str(stats_payload.get("before_race_id") or target_race_id or "")
    rows: list[dict[str, Any]] = list(stats_payload.get("rows") or [])
    graded_rows: list[dict[str, Any]] = list(stats_payload.get("graded_rows") or [])

    total_races = len({str(r.get("race_id", "")) for r in rows if r.get("race_id")})
    total_runners = len(rows)
    if total_runners > 0:
        raw_p0 = sum(1 for r in rows if int(r.get("finish_position") or 99) <= 3) / total_runners
        baseline_p0 = min(max(raw_p0, 0.08), 0.50)
    else:
        baseline_p0 = 0.20

    target_month = (
        int(target_race_id[4:6])
        if len(target_race_id) >= 6 and target_race_id[4:6].isdigit()
        else None
    )

    counts: dict[tuple[str, str], list[int]] = {
        (dim, key): [0, 0, 0] for dim, key, _ in _BUCKET_SPECS
    }
    seasonal_counts: dict[tuple[str, str], list[int]] = {
        (dim, key): [0, 0] for dim, key, _ in _BUCKET_SPECS
    }
    seasonal_total = 0
    seasonal_top3 = 0

    for row in rows:
        pos = int(row.get("finish_position") or 99)
        is_top3 = 1 if 1 <= pos <= 3 else 0
        is_win = 1 if pos == 1 else 0
        same_season = _is_same_season(target_month, row.get("month"))
        if same_season:
            seasonal_total += 1
            seasonal_top3 += is_top3
        cls_map = _classify_row_buckets(row)
        for dim, bkey in cls_map.items():
            pair = (dim, bkey)
            if pair in counts:
                counts[pair][0] += 1
                counts[pair][1] += is_top3
                counts[pair][2] += is_win
                if same_season:
                    seasonal_counts[pair][0] += 1
                    seasonal_counts[pair][1] += is_top3

    graded_counts: dict[tuple[str, str], list[int]] = {
        (dim, key): [0, 0] for dim, key, _ in _BUCKET_SPECS
    }
    graded_race_count = len({str(r.get("race_id", "")) for r in graded_rows if r.get("race_id")})
    is_graded_blended = len(graded_rows) >= 15 and graded_race_count >= 1
    graded_p0 = baseline_p0
    if is_graded_blended:
        graded_p0 = sum(1 for r in graded_rows if int(r.get("finish_position") or 99) <= 3) / max(
            len(graded_rows), 1
        )
        graded_p0 = min(max(graded_p0, 0.08), 0.50)
        for row in graded_rows:
            pos = int(row.get("finish_position") or 99)
            is_top3 = 1 if 1 <= pos <= 3 else 0
            for dim, bkey in _classify_row_buckets(row).items():
                pair = (dim, bkey)
                if pair in graded_counts:
                    graded_counts[pair][0] += 1
                    graded_counts[pair][1] += is_top3

    graded_weight = min(0.45, len(graded_rows) / 80.0) if is_graded_blended else 0.0
    use_seasonal_bracket = seasonal_total >= 40
    sea_p0 = (
        min(max(seasonal_top3 / seasonal_total, 0.08), 0.50) if seasonal_total > 0 else baseline_p0
    )

    bucket_stats: list[CourseTrendBucketStat] = []
    for dim, bkey, label in _BUCKET_SPECS:
        n_all, t3_all, win_all = counts[(dim, bkey)]
        if n_all == 0 and graded_counts[(dim, bkey)][0] == 0:
            continue

        raw_rate = (t3_all / n_all) if n_all > 0 else baseline_p0
        smooth_all = (t3_all + prior_strength * baseline_p0) / (n_all + prior_strength)

        if dim == "bracket" and use_seasonal_bracket:
            n_sea, t3_sea = seasonal_counts[(dim, bkey)]
            if n_sea >= 8:
                # 季節内の出走頭数差（冬開催のフルゲート増による全体3着内率低下）を補正
                smooth_sea = (t3_sea + 12.0 * sea_p0) / (n_sea + 12.0)
                adj_smooth_sea = smooth_sea * (baseline_p0 / max(sea_p0, 0.08))
                smooth_all = 0.70 * smooth_all + 0.30 * adj_smooth_sea

        final_smooth = smooth_all
        # 枠番は物理コース形状のため少標本の同名重賞ブレンド対象から除外する
        if is_graded_blended and dim in ("age", "dist_rotation", "running_style"):
            n_g, t3_g = graded_counts[(dim, bkey)]
            if n_g >= 3:
                # 重賞フルゲート頭数差（graded_p0 < baseline_p0）を補正して純粋な相対傾向を統合
                smooth_g = (t3_g + 10.0 * graded_p0) / (n_g + 10.0)
                adj_smooth_g = smooth_g * (baseline_p0 / max(graded_p0, 0.08))
                local_gw = graded_weight * min(1.0, n_g / 12.0)
                final_smooth = (1.0 - local_gw) * smooth_all + local_gw * adj_smooth_g

        final_smooth = min(max(final_smooth, 0.02), 0.75)
        raw_lift = final_smooth / max(baseline_p0, 1e-6)
        lift_mult = round(min(1.38, max(0.65, raw_lift)), 4)
        is_sig = n_all >= 12 and (
            abs(final_smooth - baseline_p0) >= 0.025
            or (n_all >= 200 and abs(raw_lift - 1.0) >= 0.065)
        )

        bucket_stats.append(
            CourseTrendBucketStat(
                dimension=dim,
                bucket_key=bkey,
                label=label,
                sample_count=n_all,
                top3_count=t3_all,
                win_count=win_all,
                raw_top3_rate=round(raw_rate, 4),
                smoothed_top3_rate=round(final_smooth, 4),
                lift_multiplier=lift_mult,
                is_significant=is_sig,
            )
        )

    # 顕著なプラス/マイナスリフトを日本語サマリーとして最大4件抽出
    sig_sorted = sorted(
        [b for b in bucket_stats if b.is_significant],
        key=lambda b: abs(b.lift_multiplier - 1.0),
        reverse=True,
    )
    if not sig_sorted:
        sig_sorted = sorted(
            [b for b in bucket_stats if b.sample_count >= 6],
            key=lambda b: abs(b.lift_multiplier - 1.0),
            reverse=True,
        )

    key_insights: list[str] = []
    for b in sig_sorted[:4]:
        dim_jp = _DIM_LABELS.get(b.dimension, b.dimension)
        arrow = "好走" if b.lift_multiplier >= 1.0 else "苦戦"
        key_insights.append(
            f"[{dim_jp}] {b.label}{arrow}: 複勝圏 {b.smoothed_top3_rate * 100:.1f}% "
            f"(基準比 {b.lift_multiplier:.2f}x, N={b.sample_count})"
        )

    return CourseEmpiricalProfile(
        course=course,
        scope_label=scope_label,
        before_race_id=before_race_id,
        total_races=total_races,
        total_runners=total_runners,
        baseline_top3_rate=round(baseline_p0, 4),
        is_graded_blended=is_graded_blended,
        graded_race_count=graded_race_count,
        buckets=bucket_stats,
        key_insights=key_insights,
    )


def _simulate_jra_place_dividends(
    horse_numbers: list[int],
    true_win_probs: dict[int, float],
    market_implied_probs: dict[int, float],
    n_sims: int = 8_000,
    seed: int = 42,
) -> dict[int, float]:
    """JRA パリミュチュエル複勝プール式（控除20%・重複精算）に基づく期待複勝配当を模擬する。"""
    n_horses = len(horse_numbers)
    if n_horses == 0:
        return {}
    if n_horses <= 4:
        return {hno: 1.10 for hno in horse_numbers}

    n_spots = 3 if n_horses >= 8 else 2
    p_arr = np.array([max(true_win_probs.get(hno, 1e-6), 1e-7) for hno in horse_numbers])
    p_arr = p_arr / np.sum(p_arr)

    # JRA 複勝票シェアは単勝暗示確率のフラット化（大穴側の相手買われすぎ p^0.68）で近似
    raw_share = np.array(
        [max(market_implied_probs.get(hno, 1e-4), 1e-4) ** 0.68 for hno in horse_numbers]
    )
    share = raw_share / np.sum(raw_share)

    rng = np.random.default_rng(seed)
    dividend_sums = np.zeros(n_horses, dtype=np.float64)
    hit_counts = np.zeros(n_horses, dtype=np.int64)

    # Gumbel-max による重み付き非復元抽出をベクトル化（高速・決定的）
    log_p = np.log(np.clip(p_arr, 1e-9, 1.0))
    gumbels = rng.gumbel(size=(n_sims, n_horses))
    scores = log_p[None, :] + gumbels
    top_indices = np.argpartition(scores, -n_spots, axis=1)[:, -n_spots:]

    takeout_pool = 0.80
    for sim_i in range(n_sims):
        winners = top_indices[sim_i]
        s_win = float(np.sum(share[winners]))
        if s_win <= 1e-9:
            continue
        if s_win < takeout_pool:
            surplus_per_spot = (takeout_pool - s_win) / n_spots
            for idx in winners:
                div = 1.0 + surplus_per_spot / float(share[idx])
                div = min(max(div, 1.10), 35.0)
                dividend_sums[idx] += div
                hit_counts[idx] += 1
        else:
            # 1〜3人気ガチガチ決着時：元本割れ抑制＋法定0.80プール比例配分
            scale = takeout_pool / s_win
            for idx in winners:
                div = min(max(scale, 1.05), 35.0)
                dividend_sums[idx] += div
                hit_counts[idx] += 1

    expected_div: dict[int, float] = {}
    for i, hno in enumerate(horse_numbers):
        if hit_counts[i] > 0:
            expected_div[hno] = float(dividend_sums[i] / hit_counts[i])
        else:
            # 未発生超穴の理論フォールバック（大数の極限）
            est = 1.0 + max(0.0, takeout_pool - float(share[i]) - 0.35) / (
                n_spots * max(float(share[i]), 1e-4)
            )
            expected_div[hno] = float(min(max(est, 1.10), 35.0))
    return expected_div


def compute_place_ev_ranking(
    entries: list[HorseEntry],
    pure_probs: dict[int, float],
    course_profile: CourseEmpiricalProfile,
    stats_payload: dict[str, Any] | None = None,
    market_odds_map: dict[str, float] | None = None,
    race_id: str = "",
    site_race_id: str = "",
    race_name: str = "",
    course: str = "",
    track_condition: str = "良",
    is_predraw_unnumbered: bool = False,
    pure_weight: float = 0.75,
    course_weight: float = 0.55,
    official_odds_datetime: str | None = None,
    n_sims: int = 8_000,
    seed: int = 42,
) -> PlaceEvRankingReport:
    """Pureアンカー較正＋コース傾向ベイズ補正により馬券内期待値ランキングを構築する。"""
    if not entries:
        return PlaceEvRankingReport(
            race_id=race_id,
            site_race_id=site_race_id,
            race_name=race_name,
            course=course,
            track_condition=track_condition,
            is_predraw_unnumbered=is_predraw_unnumbered,
            is_dummy_uniform_odds=True,
            pure_weight=1.0,
            course_weight=course_weight,
            official_odds_datetime=official_odds_datetime,
            course_profile=course_profile,
            rankings=[],
            summary_ja="出走馬データが空のため馬券内期待値を算出できませんでした。",
        )

    is_dummy = is_uniform_dummy_odds(entries)
    eff_pure_w = 1.0 if is_dummy else min(max(pure_weight, 0.0), 1.0)
    eff_course_w = min(max(course_weight, 0.0), 1.5)

    n_horses = len(entries)
    raw_mkt = {e.horse_number: 1.0 / max(float(e.odds), 1.01) for e in entries}
    mkt_sum = max(sum(raw_mkt.values()), 1e-12)
    p_mkt = {hno: val / mkt_sum for hno, val in raw_mkt.items()}

    # 単勝人気順位（危険人気判定用）
    mkt_sorted_hnos = [
        e.horse_number for e in sorted(entries, key=lambda x: (float(x.odds), x.horse_number))
    ]
    mkt_rank_map = {hno: idx + 1 for idx, hno in enumerate(mkt_sorted_hnos)}

    bucket_lookup: dict[tuple[str, str], CourseTrendBucketStat] = {
        (b.dimension, b.bucket_key): b for b in course_profile.buckets
    }
    horse_records_map: dict[str, dict[str, Any]] = (
        dict(stats_payload.get("horse_course_records") or {}) if stats_payload else {}
    )

    course_mults: dict[int, float] = {}
    trend_tags_map: dict[int, list[str]] = {}
    same_course_str_map: dict[int, str] = {}
    raw_candidates: dict[int, float] = {}

    eps = 1e-6
    for entry in entries:
        hno = entry.horse_number
        cls_map = _classify_entry_buckets(entry)
        mult = 1.0
        tags: list[str] = []

        for dim, bkey in cls_map.items():
            bstat = bucket_lookup.get((dim, bkey))
            if bstat is None:
                continue
            if dim == "bracket":
                dim_exp = (0.72 if bstat.is_significant else 0.30) * eff_course_w
            else:
                dim_exp = (0.40 if bstat.is_significant else 0.12) * eff_course_w
            mult *= bstat.lift_multiplier**dim_exp
            if bstat.is_significant and abs(bstat.lift_multiplier - 1.0) >= 0.05:
                sign = "+" if bstat.lift_multiplier >= 1.0 else "-"
                tags.append(f"{sign}{bstat.label}({bstat.lift_multiplier:.2f}x)")

        rec = horse_records_map.get(entry.horse_name.strip())
        rec_str = ""
        if rec:
            rec_str = str(rec.get("record_str") or "")
            starts = int(rec.get("starts") or 0)
            top3 = int(rec.get("top3") or 0)
            if starts >= 2 and top3 / starts >= 0.50:
                repeater_mult = min(1.18, 1.0 + 0.05 * top3) ** max(eff_course_w, 0.5)
                mult *= repeater_mult
                tags.append(f"+同コース実績{rec_str}")
            elif starts >= 3 and top3 == 0:
                mult *= 0.90 ** max(eff_course_w, 0.5)
                tags.append(f"-同コース不振{rec_str}")
            elif rec_str:
                tags.append(f"同コース{rec_str}")

        mult = round(min(max(mult, 0.68), 1.48), 4)
        course_mults[hno] = mult
        trend_tags_map[hno] = tags[:4]
        same_course_str_map[hno] = rec_str

        p_p = min(max(float(pure_probs.get(hno, 1.0 / n_horses)), eps), 1.0 - eps)
        p_m = min(max(p_mkt[hno], eps), 1.0 - eps)
        logit = eff_pure_w * math.log(p_p / (1.0 - p_p)) + (1.0 - eff_pure_w) * math.log(
            p_m / (1.0 - p_m)
        )
        p_blend = 1.0 / (1.0 + math.exp(-logit))
        raw_candidates[hno] = p_blend * mult

    # 50倍〜80倍以上の中穴・超穴馬テールガード（JRA実測平均配当に基づき過剰浮上を抑止）
    true_win_probs = dict(raw_candidates)
    for _ in range(3):
        total_w = max(sum(true_win_probs.values()), 1e-12)
        true_win_probs = {hno: val / total_w for hno, val in true_win_probs.items()}
        if not is_dummy:
            capped = False
            for entry in entries:
                hno = entry.horse_number
                e_odds = float(entry.odds)
                cap_mult = 1.45 if e_odds >= 80.0 else (1.65 if e_odds >= 50.0 else None)
                if cap_mult is not None:
                    cap_val = cap_mult * p_mkt[hno]
                    if true_win_probs[hno] > cap_val:
                        true_win_probs[hno] = cap_val
                        capped = True
            if not capped:
                break
        else:
            break
    final_total_w = max(sum(true_win_probs.values()), 1e-12)
    true_win_probs = {hno: val / final_total_w for hno, val in true_win_probs.items()}

    # Harville + MC 混合で 3着内率（Place Prob）を算出
    exotic_tables = compute_blended_exotic_tables(
        probs=true_win_probs,
        entries=entries,
        stern_gamma=0.78,
        mc_weight=0.55,
        n_sims=min(n_sims, 5_000),
    )

    horse_numbers = [e.horse_number for e in entries]
    sim_place_odds = _simulate_jra_place_dividends(
        horse_numbers=horse_numbers,
        true_win_probs=true_win_probs,
        market_implied_probs=p_mkt,
        n_sims=n_sims,
        seed=seed,
    )

    # 先に各馬の数値計算を組み立て、順位・Tier を決定
    raw_items: list[dict[str, Any]] = []
    odds_map = market_odds_map or {}
    for entry in entries:
        hno = entry.horse_number
        idx = exotic_tables.index_map[hno]
        max_top3_cap = 1.0 if n_horses <= 3 else 0.96
        top3_prob = float(min(max(exotic_tables.place[idx], 1e-4), max_top3_cap))

        real_min = odds_map.get(f"複勝:{hno}")
        sim_div = sim_place_odds.get(hno, 1.50)
        if real_min is not None and real_min >= 1.0:
            est_place = max(real_min, 0.45 * real_min + 0.55 * min(sim_div, real_min * 2.15))
        elif is_dummy:
            # 均一ダミーオッズ時は均等プールの期待水準ではなく、相対実力逆数に基づくフェア指標として
            # n_horses/3 * 0.80 付近の市場想定（=0.80/p_mktベースの模擬値）で評価可能にする
            est_place = sim_div
        else:
            est_place = sim_div

        est_place = round(min(max(est_place, 1.05), 35.0), 2)
        place_ev = round(top3_prob * est_place, 4)
        win_prob = float(true_win_probs[hno])
        pure_prob = float(pure_probs.get(hno, 1.0 / n_horses))
        win_ev = round(win_prob * float(entry.odds), 4)
        c_mult = course_mults[hno]
        mkt_rank = mkt_rank_map[hno]

        is_danger = (
            (not is_dummy)
            and (mkt_rank <= 3 or float(entry.odds) <= 6.5)
            and (c_mult < 0.94 or pure_prob < 0.65 * p_mkt[hno] or place_ev < 0.78)
        )
        if is_danger:
            tier = "危険人気"
        elif place_ev >= 1.15 and top3_prob >= 0.28:
            tier = "S"
        elif place_ev >= 1.00 and top3_prob >= 0.22:
            tier = "A"
        elif place_ev >= 1.12 and top3_prob < 0.22:
            tier = "穴"
        elif place_ev >= 0.85:
            tier = "B"
        else:
            tier = "見送り"

        raw_items.append(
            {
                "horse_number": hno,
                "bracket_number": entry.bracket_number,
                "horse_name": entry.horse_name,
                "sex_age": entry.sex_age,
                "jockey_name": entry.jockey_name,
                "running_style": entry.running_style.value,
                "win_odds": float(entry.odds),
                "market_implied_prob": round(p_mkt[hno], 5),
                "pure_win_prob": round(pure_prob, 5),
                "course_fit_multiplier": c_mult,
                "true_win_prob": round(win_prob, 5),
                "true_top3_prob": round(top3_prob, 5),
                "estimated_place_odds": est_place,
                "real_place_odds_min": round(real_min, 2) if real_min is not None else None,
                "place_expected_value": place_ev,
                "win_expected_value": win_ev,
                "tier": tier,
                "is_danger_favorite": is_danger,
                "course_trend_tags": trend_tags_map[hno],
                "same_course_record": same_course_str_map[hno],
            }
        )

    # 真の3着内率順位を付与
    prob_sorted = sorted(
        raw_items,
        key=lambda x: (-x["true_top3_prob"], -x["place_expected_value"], x["horse_number"]),
    )
    prob_rank_map = {item["horse_number"]: idx + 1 for idx, item in enumerate(prob_sorted)}

    # 馬券内EV順位（ソート軸）
    ev_sorted = sorted(
        raw_items,
        key=lambda x: (-x["place_expected_value"], -x["true_top3_prob"], x["horse_number"]),
    )

    rankings: list[PlaceEvRankingItem] = []
    for idx, item in enumerate(ev_sorted, start=1):
        rankings.append(
            PlaceEvRankingItem(
                **item,
                place_ev_rank=idx,
                true_prob_rank=prob_rank_map[item["horse_number"]],
            )
        )

    top_axis = [r.horse_number for r in rankings if r.tier in ("S", "A")][:3]
    if not top_axis:
        top_axis = [
            r.horse_number
            for r in sorted(rankings, key=lambda x: (-x.true_top3_prob, -x.place_expected_value))
            if not r.is_danger_favorite
        ][:2]
    value_holes = [r.horse_number for r in rankings if r.tier == "穴"][:4]
    danger_favs = [r.horse_number for r in rankings if r.is_danger_favorite]

    mode_desc = (
        "均一オッズ入力のため 100% Pure 独立モデルで算出"
        if is_dummy
        else f"Pure {eff_pure_w * 100:.0f}% + 市場 {(1.0 - eff_pure_w) * 100:.0f}% 対数混合"
    )
    predraw_desc = "（枠順未確定・仮馬番）" if is_predraw_unnumbered else ""
    summary_parts = [
        f"{race_name or race_id}{predraw_desc}: {mode_desc} × {course_profile.scope_label}"
        f"（過去{course_profile.total_races}R/{course_profile.total_runners}頭）"
    ]
    if top_axis:
        summary_parts.append(f"馬券内軸候補: {', '.join(str(n) for n in top_axis)}番")
    if value_holes:
        summary_parts.append(f"高EVヒモ穴: {', '.join(str(n) for n in value_holes)}番")
    if danger_favs:
        summary_parts.append(f"危険人気警告: {', '.join(str(n) for n in danger_favs)}番")

    return PlaceEvRankingReport(
        race_id=race_id,
        site_race_id=site_race_id,
        race_name=race_name,
        course=course,
        track_condition=track_condition,
        is_predraw_unnumbered=is_predraw_unnumbered,
        is_dummy_uniform_odds=is_dummy,
        pure_weight=round(eff_pure_w, 3),
        course_weight=round(eff_course_w, 3),
        official_odds_datetime=official_odds_datetime,
        course_profile=course_profile,
        rankings=rankings,
        top_axis_candidates=top_axis,
        value_hole_candidates=value_holes,
        danger_favorites=danger_favs,
        summary_ja=" / ".join(summary_parts),
    )


def format_place_ev_report_table(report: PlaceEvRankingReport) -> str:
    """PlaceEvRankingReport を可読性の高い日本語 Markdown レポート・テーブルへ整形する。"""
    cp = report.course_profile
    base_pct = cp.baseline_top3_rate * 100.0
    lines: list[str] = [
        f"## {report.race_name} ({report.course}・{report.track_condition}) 馬券内期待値ランキング",
        f"- 集計スコープ: `{cp.scope_label}` "
        f"(過去 {cp.total_races}R / {cp.total_runners}頭, 基準複勝圏 {base_pct:.1f}%)",
        f"- 推論条件: Pure {report.pure_weight * 100:.0f}% / "
        f"コース補正 {report.course_weight:.2f}"
        + (" / **枠順未確定（仮馬番）**" if report.is_predraw_unnumbered else "")
        + (
            f" / 公式オッズ `{report.official_odds_datetime}`"
            if report.official_odds_datetime
            else ""
        ),
    ]
    if cp.key_insights:
        lines.append("- コース傾向主要シグナル: " + " | ".join(cp.key_insights))
    lines.append(f"- 総評: {report.summary_ja}")
    lines.append("")
    lines.append(
        "| 順位 | Tier | 馬番 | 馬名 | 単勝 | 市場勝率 | Pure勝率 | "
        "コース倍率 | 真3着内率 | 想定複勝 | 馬券内EV | 傾向合致 |"
    )
    lines.append("|---:|:---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in report.rankings:
        tags_str = ", ".join(r.course_trend_tags) if r.course_trend_tags else "-"
        p_odds = (
            f"{r.estimated_place_odds:.2f} (実下限{r.real_place_odds_min:.1f})"
            if r.real_place_odds_min is not None
            else f"{r.estimated_place_odds:.2f}"
        )
        lines.append(
            f"| {r.place_ev_rank} | {r.tier} | {r.horse_number} | {r.horse_name} | "
            f"{r.win_odds:.1f} | {r.market_implied_prob * 100:.1f}% | "
            f"{r.pure_win_prob * 100:.1f}% | {r.course_fit_multiplier:.2f}x | "
            f"{r.true_top3_prob * 100:.1f}% (#{r.true_prob_rank}) | {p_odds} | "
            f"**{r.place_expected_value:.2f}** | {tags_str} |"
        )
    return "\n".join(lines)
