"""JRA WIN5 期待値シミュレーター・大衆AI逆張りフォーメーション最適化・土日比較エンジン。

特徴:
- JRA WIN5 還元率 (70.0% + キャリーオーバー加算) および1票あたり法定払戻上限 (6億円) を反映
- 大衆WIN5シェア推定: 単勝人気集中バイアス (m^1.08) と大衆AIプロキシ (crowd_ai_prob) を統合し、
  前日オッズ発売前でも大衆AI人気集中トラップを事前予測可能
- 5次元累積テンソルにより予算上限内の全フォーメーション構成 (k1*k2*k3*k4*k5 <= 予算/100) を
  近似なしで厳密全探索し、「抜ける軸は1頭シングル突破・AI過剰人気トラップ/荒れ戦は多点網」を自動構築
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from keiba_ai.config import Settings
from keiba_ai.data.feature_store import DuckDBFeatureStore
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import (
    JRA_VENUE_MAP,
    LiveHtmlFetcherProtocol,
    parse_live_day_race_items,
)
from keiba_ai.gemini.analyzer import is_uniform_dummy_odds
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.pipeline import (
    HybridKeibaPipeline,
    execute_live_race_pipeline,
    sync_intraday_prior_results,
)
from keiba_ai.review.engine import extract_venue_name
from keiba_ai.schemas import (
    AlphaHackConfig,
    HorseEntry,
    HybridPipelineResult,
    IntradaySyncSummary,
    LiveDayRaceItem,
    ScoredHorse,
    ScoreMode,
    Win5CombinationTicket,
    Win5LegAnalysis,
    Win5LegCandidate,
    Win5SimulationReport,
    Win5StrategyMode,
    Win5WeekendComparisonReport,
)

JRA_WIN5_BASE_RETURN_RATE = 0.70
JRA_WIN5_MAX_PAYOUT_YEN = 600_000_000.0
JRA_WIN5_MIN_PAYOUT_YEN = 100.0

# 発走時刻が一覧HTMLに存在しない場合の中央主場/第3場タイブレーク優先順（主場ほど発走が遅い）
_VENUE_POST_ORDER: dict[str, int] = {
    "01": 1,  # 札幌
    "02": 1,  # 函館
    "03": 1,  # 福島
    "04": 1,  # 新潟
    "07": 1,  # 中京
    "10": 1,  # 小倉
    "06": 2,  # 中山
    "05": 2,  # 東京
    "08": 3,  # 京都
    "09": 3,  # 阪神
}


@dataclass(frozen=True)
class Win5LegInput:
    """1レース分のWIN5最適化入力データ束。"""

    site_race_id: str
    norm_race_id: str
    venue_name: str
    race_number: int
    post_time: str
    entries: list[HorseEntry]
    prediction: HybridPipelineResult


def _fallback_sort_key(item: LiveDayRaceItem) -> tuple[int, str, int, int, str]:
    v_code = item.site_race_id[4:6] if len(item.site_race_id) >= 6 else ""
    v_prio = _VENUE_POST_ORDER.get(v_code, 2)
    has_time = 1 if item.post_time else 0
    return (has_time, item.post_time, item.race_number, v_prio, item.site_race_id)


def discover_win5_target_races(day_items: list[LiveDayRaceItem]) -> list[LiveDayRaceItem]:
    """開催日レース一覧から JRA WIN5 対象の5レースを発走順（Leg 1〜5）で自動特定する。"""
    if len(day_items) < 5:
        raise ValueError(
            f"WIN5 には最低5レース必要ですが、検出レース数が {len(day_items)} 件です。"
        )

    explicit_win5 = [it for it in day_items if it.is_win5_leg]
    if len(explicit_win5) == 5:
        if all(it.post_time for it in explicit_win5):
            return sorted(explicit_win5, key=lambda x: (x.post_time, x.race_number))
        return sorted(explicit_win5, key=_fallback_sort_key)

    # JRA標準編成: 11R以下（9R〜11R優先）の中から発走時刻が最も遅い5レースを時系列順に採用
    main_pool = [it for it in day_items if 9 <= it.race_number <= 11]
    if len(main_pool) < 5:
        main_pool = [it for it in day_items if it.race_number <= 11]
    if len(main_pool) < 5:
        main_pool = list(day_items)

    if all(it.post_time for it in main_pool):
        ordered = sorted(main_pool, key=lambda x: (x.post_time, x.race_number, x.site_race_id))
        return ordered[-5:]

    ordered_fb = sorted(
        main_pool,
        key=lambda x: (
            x.race_number,
            _VENUE_POST_ORDER.get(x.site_race_id[4:6], 2),
            x.post_time,
            x.site_race_id,
        ),
    )
    chosen = ordered_fb[-5:]
    return sorted(
        chosen,
        key=lambda x: (
            x.post_time if x.post_time else f"{9 + x.race_number:02d}:00",
            x.race_number,
            _VENUE_POST_ORDER.get(x.site_race_id[4:6], 2),
            x.site_race_id,
        ),
    )


def estimate_public_win5_shares(
    entries: list[HorseEntry],
    scored_horses: list[ScoredHorse],
) -> dict[int, float]:
    """WIN5投票プールにおける各大衆支持シェア q_{l,i} を推定する（オッズ発売前にも対応）。"""
    if not entries or not scored_horses:
        return {}

    pre_market = is_uniform_dummy_odds(entries)
    crowd_by_num = {
        h.horse_number: (h.crowd_ai_prob if h.crowd_ai_prob > 0.0 else (1.0 / len(scored_horses)))
        for h in scored_horses
    }

    if pre_market:
        # 前日・オッズ未発売時は大衆AIプロキシにWIN5人気集中指数(1.10乗)を掛けて大衆票を予測
        raw_pre = {num: max(prob, 1e-6) ** 1.10 for num, prob in crowd_by_num.items()}
        tot_pre = sum(raw_pre.values())
        return {num: val / max(tot_pre, 1e-12) for num, val in raw_pre.items()}

    # 実オッズ存在時: WIN5特有の1番人気シングル偏重 (m^1.08) + 大衆AI集中票 (18%) を合成
    inv_odds = {e.horse_number: (1.0 / max(e.odds, 1.01)) ** 1.08 for e in entries}
    inv_tot = sum(inv_odds.values())
    mkt_conc = {num: val / max(inv_tot, 1e-12) for num, val in inv_odds.items()}

    blended: dict[int, float] = {}
    for e in entries:
        num = e.horse_number
        c_prob = crowd_by_num.get(num, 1.0 / len(entries))
        blended[num] = max(0.82 * mkt_conc.get(num, 0.0) + 0.18 * c_prob, 1e-6)
    tot_b = sum(blended.values())
    return {num: val / max(tot_b, 1e-12) for num, val in blended.items()}


def _is_handicap_or_chaos_leg(
    entries: list[HorseEntry],
    scored_horses: list[ScoredHorse],
    selectivity_regime: str,
) -> bool:
    if not entries or not scored_horses:
        return False
    r_name = entries[0].race_name
    if "ハンデ" in r_name:
        return True
    # 牡牝混合補正後の実質斤量分散が大きい場合はハンデ戦とみなす
    adj_weights = [e.weight_carried + (2.0 if "牝" in e.sex_age else 0.0) for e in entries]
    if len(adj_weights) >= 8 and (max(adj_weights) - min(adj_weights)) >= 4.0:
        return True
    if selectivity_regime == "chaos_alpha_edge":
        return True
    probs = [max(h.win_prob, 1e-6) for h in scored_horses]
    p_sum = sum(probs)
    norm_p = [p / p_sum for p in probs]
    max_p = max(norm_p)
    entropy = -sum(p * math.log(p) for p in norm_p) / max(math.log(len(norm_p)), 1e-6)
    return max_p < 0.22 and entropy >= 0.88


def _classify_leg_role(
    selected_count: int,
    leg_hit_prob: float,
    favorite_is_ai_trap: bool,
    is_chaos: bool,
) -> str:
    if selected_count == 1:
        return "1頭シングル突破軸" if leg_hit_prob >= 0.30 else "1頭高妙味一点突破"
    if favorite_is_ai_trap and selected_count >= 3:
        return "AI過剰人気逆張り・多点網"
    if is_chaos and selected_count >= 3:
        return "波乱・ハンデ広めケア"
    if selected_count == 2:
        return "2頭本線絞り"
    return f"{selected_count}頭フォーメーション網"


def optimize_win5_formation(
    kaisai_date: str,
    leg_inputs: list[Win5LegInput],
    budget_yen: int = 5_000,
    pool_yen: int = 600_000_000,
    carryover_yen: int = 0,
    strategy_mode: Win5StrategyMode = "ev_anti_crowd",
    score_mode: ScoreMode = "benter",
    max_per_leg: int = 6,
    intraday_sync: IntradaySyncSummary | None = None,
) -> Win5SimulationReport:
    """5レースの予測勝率と大衆WIN5シェアから予算最適フォーメーションを厳密探索する。"""
    if len(leg_inputs) != 5:
        raise ValueError(f"WIN5 シミュレーションには5レース必要です (現在 {len(leg_inputs)} 件)。")
    if budget_yen < 100:
        raise ValueError("budget_yen は 100円以上で指定してください。")
    if pool_yen < 1_000_000:
        raise ValueError("pool_yen は 1,000,000円以上で指定してください。")
    if carryover_yen < 0:
        raise ValueError("carryover_yen は 0円以上で指定してください。")

    kdt = kaisai_date.strip().replace("-", "")
    max_tickets = max(1, budget_yen // 100)
    eff_return_rate = round(JRA_WIN5_BASE_RETURN_RATE + (carryover_yen / pool_yen), 4)

    if strategy_mode == "ev_anti_crowd":
        anti_crowd_exp = 0.60
        ev_weight = 1.45
    elif strategy_mode == "balanced":
        anti_crowd_exp = 0.35
        ev_weight = 0.90
    else:
        anti_crowd_exp = 0.0
        ev_weight = 0.15

    ranked_per_leg: list[list[Win5LegCandidate]] = []
    leg_meta_flags: list[tuple[bool, str, bool]] = []

    for leg_in in leg_inputs:
        entries = leg_in.entries
        scored = leg_in.prediction.scored_horses
        alpha_b = leg_in.prediction.applied_alpha
        sel_regime = alpha_b.selectivity_regime if alpha_b is not None else "neutral"

        pub_shares = estimate_public_win5_shares(entries, scored)
        pre_market = is_uniform_dummy_odds(entries)
        # 単レース LogLoss 較正済みの Benter モード (例: fund_alpha=0.12, market_beta=0.97) は
        # 市場オッズ追従度が高いため、控除率30%・5連勝乗算の WIN5 ではオッズ非参照の純粋ML勝率を
        # アンカー混合して過剰人気1番人気トラップの期待値乖離を正確に抽出する
        if score_mode == "benter" and not pre_market:
            if strategy_mode == "ev_anti_crowd":
                pure_anchor_w = 0.45
            elif strategy_mode == "balanced":
                pure_anchor_w = 0.25
            else:
                pure_anchor_w = 0.0
        else:
            pure_anchor_w = 0.0

        raw_benter_sum = sum(max(h.win_prob, 1e-6) for h in scored)
        raw_pure_sum = sum(
            max(h.pure_win_prob if h.pure_win_prob > 0.0 else h.win_prob, 1e-6) for h in scored
        )
        blended_probs: dict[int, float] = {}
        for h in scored:
            p_b = max(h.win_prob, 1e-6) / max(raw_benter_sum, 1e-12)
            p_p = max(h.pure_win_prob if h.pure_win_prob > 0.0 else h.win_prob, 1e-6) / max(
                raw_pure_sum, 1e-12
            )
            blended_probs[h.horse_number] = max(
                (1.0 - pure_anchor_w) * p_b + pure_anchor_w * p_p,
                1e-6,
            )
        blended_sum = sum(blended_probs.values())

        cands: list[Win5LegCandidate] = []
        for h in scored:
            p_true = blended_probs[h.horse_number] / max(blended_sum, 1e-12)
            q_pub = max(pub_shares.get(h.horse_number, 1.0 / len(scored)), 1e-6)
            edge = p_true / q_pub
            util = p_true * (edge**anti_crowd_exp)
            tags = list(h.alpha_tags)
            if h.feedback_signal == "next_out_value" and "★次走特注" not in tags:
                tags.append("★次走特注")
            elif h.feedback_signal == "overbet_trap" and "⚠恵まれ警戒" not in tags:
                tags.append("⚠恵まれ警戒")
            cands.append(
                Win5LegCandidate(
                    horse_number=h.horse_number,
                    horse_name=h.horse_name,
                    odds=h.odds,
                    model_win_prob=round(p_true, 4),
                    crowd_ai_prob=round(
                        h.crowd_ai_prob if h.crowd_ai_prob > 0 else q_pub,
                        4,
                    ),
                    public_win5_share=round(q_pub, 4),
                    win5_edge_ratio=round(edge, 3),
                    utility_score=round(util, 6),
                    alpha_tags=tags,
                )
            )

        cands.sort(
            key=lambda c: (c.utility_score, c.model_win_prob, -c.horse_number),
            reverse=True,
        )
        ranked_per_leg.append(cands)

        top_pub = max(cands, key=lambda c: c.public_win5_share)
        fav_is_trap = (
            top_pub.win5_edge_ratio < 0.84
            or "🤖AI過剰人気警戒" in top_pub.alpha_tags
            or "⚠恵まれ警戒" in top_pub.alpha_tags
        )
        is_chaos = _is_handicap_or_chaos_leg(entries, scored, sel_regime)
        leg_meta_flags.append((is_chaos, sel_regime, fav_is_trap))

    cap_per_leg = max(1, min(max_per_leg, 8))
    dims = [min(cap_per_leg, len(c_list)) for c_list in ranked_per_leg]

    # 5次元確率・法定6億円上限付き期待払戻テンソルと累積和を構築 (最大 8^5 = 32,768 要素)
    p_vecs = [
        np.array([max(c.model_win_prob, 1e-6) for c in c_list[:d]], dtype=np.float64)
        for c_list, d in zip(ranked_per_leg, dims, strict=True)
    ]
    q_vecs = [
        np.array([max(c.public_win5_share, 1e-6) for c in c_list[:d]], dtype=np.float64)
        for c_list, d in zip(ranked_per_leg, dims, strict=True)
    ]

    prob_5d = (
        p_vecs[0][:, None, None, None, None]
        * p_vecs[1][None, :, None, None, None]
        * p_vecs[2][None, None, :, None, None]
        * p_vecs[3][None, None, None, :, None]
        * p_vecs[4][None, None, None, None, :]
    )
    share_5d = (
        q_vecs[0][:, None, None, None, None]
        * q_vecs[1][None, :, None, None, None]
        * q_vecs[2][None, None, :, None, None]
        * q_vecs[3][None, None, None, :, None]
        * q_vecs[4][None, None, None, None, :]
    )
    payout_5d = np.clip(
        (100.0 * eff_return_rate) / np.maximum(share_5d, 1e-12),
        JRA_WIN5_MIN_PAYOUT_YEN,
        JRA_WIN5_MAX_PAYOUT_YEN,
    )
    exp_ret_5d = prob_5d * payout_5d

    cum_prob = prob_5d.copy()
    cum_ret = exp_ret_5d.copy()
    for ax in range(5):
        cum_prob = np.cumsum(cum_prob, axis=ax)
        cum_ret = np.cumsum(cum_ret, axis=ax)

    best_counts = (1, 1, 1, 1, 1)
    best_obj = -1e18

    for k1 in range(1, dims[0] + 1):
        if k1 > max_tickets:
            break
        if k1 > 1 and p_vecs[0][k1 - 1] < 0.015:
            break
        for k2 in range(1, dims[1] + 1):
            p12 = k1 * k2
            if p12 > max_tickets:
                break
            if k2 > 1 and p_vecs[1][k2 - 1] < 0.015:
                break
            for k3 in range(1, dims[2] + 1):
                p123 = p12 * k3
                if p123 > max_tickets:
                    break
                if k3 > 1 and p_vecs[2][k3 - 1] < 0.015:
                    break
                for k4 in range(1, dims[3] + 1):
                    p1234 = p123 * k4
                    if p1234 > max_tickets:
                        break
                    if k4 > 1 and p_vecs[3][k4 - 1] < 0.015:
                        break
                    max_k5 = min(dims[4], max_tickets // p1234)
                    for k5 in range(1, max_k5 + 1):
                        if k5 > 1 and p_vecs[4][k5 - 1] < 0.015:
                            break
                        n_tix = p1234 * k5
                        cost = 100.0 * n_tix
                        hit_p = float(cum_prob[k1 - 1, k2 - 1, k3 - 1, k4 - 1, k5 - 1])
                        exp_r = float(cum_ret[k1 - 1, k2 - 1, k3 - 1, k4 - 1, k5 - 1])
                        ev_val = exp_r / cost

                        # 的中確率と期待値倍率の対数効用 + カオス/AIトラップ鞍への多点配分ボーナス
                        chaos_bonus = 0.0
                        ks = (k1, k2, k3, k4, k5)
                        for idx_l, k_l in enumerate(ks):
                            is_c, _reg, is_trap = leg_meta_flags[idx_l]
                            if (is_c or is_trap) and k_l >= 2:
                                chaos_bonus += 0.04 * min(k_l - 1, 3)
                            elif not is_c and not is_trap and k_l == 1 and p_vecs[idx_l][0] >= 0.30:
                                chaos_bonus += 0.05

                        obj = (
                            math.log(max(hit_p, 1e-12))
                            + ev_weight * math.log(max(ev_val, 0.05))
                            + chaos_bonus
                        )
                        if obj > best_obj:
                            best_obj = obj
                            best_counts = ks

    k1_b, k2_b, k3_b, k4_b, k5_b = best_counts
    total_tickets = k1_b * k2_b * k3_b * k4_b * k5_b
    total_cost_yen = total_tickets * 100
    form_hit_prob = float(cum_prob[k1_b - 1, k2_b - 1, k3_b - 1, k4_b - 1, k5_b - 1])
    form_exp_ret = float(cum_ret[k1_b - 1, k2_b - 1, k3_b - 1, k4_b - 1, k5_b - 1])
    form_ev = form_exp_ret / max(float(total_cost_yen), 1.0)

    sub_payouts = payout_5d[:k1_b, :k2_b, :k3_b, :k4_b, :k5_b].ravel()
    median_payout = int(round(float(np.median(sub_payouts)))) if sub_payouts.size > 0 else 100

    legs_out: list[Win5LegAnalysis] = []
    for leg_idx, (leg_in, c_list, k_sel, meta_f) in enumerate(
        zip(leg_inputs, ranked_per_leg, best_counts, leg_meta_flags, strict=True),
        start=1,
    ):
        is_chaos, sel_regime, fav_is_trap = meta_f
        updated_cands = [
            c.model_copy(update={"selected_in_formation": (i < k_sel)})
            for i, c in enumerate(c_list)
        ]
        sel_cands = updated_cands[:k_sel]
        leg_hit = min(1.0, sum(c.model_win_prob for c in sel_cands))
        leg_pub = min(1.0, sum(c.public_win5_share for c in sel_cands))
        first_e = leg_in.entries[0]
        legs_out.append(
            Win5LegAnalysis(
                leg_number=leg_idx,
                site_race_id=leg_in.site_race_id,
                norm_race_id=leg_in.norm_race_id,
                venue_name=leg_in.venue_name,
                race_number=leg_in.race_number,
                post_time=leg_in.post_time,
                race_name=first_e.race_name,
                course=first_e.course,
                track_condition=first_e.track_condition,
                head_count=len(leg_in.entries),
                is_handicap_or_chaos=is_chaos,
                selectivity_regime=sel_regime,
                favorite_is_ai_trap=fav_is_trap,
                selected_horse_numbers=[c.horse_number for c in sel_cands],
                selected_horse_names=[c.horse_name for c in sel_cands],
                leg_hit_prob=round(leg_hit, 4),
                leg_public_share=round(leg_pub, 4),
                leg_role_label=_classify_leg_role(k_sel, leg_hit, fav_is_trap, is_chaos),
                candidates=updated_cands,
            )
        )

    # フォーメーション内の個別上位組合せ (最大10件) を抽出
    combo_list: list[Win5CombinationTicket] = []
    idx_ranges = [range(k) for k in best_counts]
    for i1, i2, i3, i4, i5 in itertools.product(*idx_ranges):
        p_c = float(prob_5d[i1, i2, i3, i4, i5])
        pay_c = int(round(float(payout_5d[i1, i2, i3, i4, i5])))
        ev_c = (p_c * pay_c) / 100.0
        h_nums = [
            ranked_per_leg[0][i1].horse_number,
            ranked_per_leg[1][i2].horse_number,
            ranked_per_leg[2][i3].horse_number,
            ranked_per_leg[3][i4].horse_number,
            ranked_per_leg[4][i5].horse_number,
        ]
        combo_list.append(
            Win5CombinationTicket(
                combination="-".join(str(n) for n in h_nums),
                horse_numbers=h_nums,
                hit_prob=round(p_c, 6),
                estimated_payout_yen=max(100, pay_c),
                expected_value=round(ev_c, 4),
            )
        )
    combo_list.sort(key=lambda t: (t.expected_value, t.hit_prob), reverse=True)
    top_combos = combo_list[:10]

    chaos_cnt = sum(1 for lg in legs_out if lg.is_handicap_or_chaos)
    trap_cnt = sum(1 for lg in legs_out if lg.favorite_is_ai_trap)
    banker_cnt = sum(1 for lg in legs_out if len(lg.selected_horse_numbers) == 1)

    # WIN5 総合参戦魅力度スコア (0〜100):
    # (1) フォーメーションEV、(2) 突破率、(3) シングル軸×他鞍AI人気トラップの非対称構造
    ev_component = min(max((form_ev - 0.65) * 65.0, 0.0), 52.0)
    hit_component = min(max(math.log10(max(form_hit_prob * 1000.0, 0.1)) * 14.0, 0.0), 24.0)
    structure_component = (
        min(trap_cnt * 6.0, 15.0)
        + (7.0 if 1 <= banker_cnt <= 2 else 2.0)
        - (8.0 if chaos_cnt >= 4 else 0.0)
        + (8.0 if carryover_yen > 0 else 0.0)
    )
    attractiveness = round(
        min(max(ev_component + hit_component + structure_component, 0.0), 100.0),
        1,
    )

    form_tag = "-".join(str(x) for x in best_counts)
    if form_ev >= 1.05 and form_hit_prob >= 0.004 and chaos_cnt <= 3:
        rec_action = "invest_win5"
        rec_reason = (
            f"参戦好機 (EV={form_ev:.2f}倍 / 突破率={form_hit_prob * 100:.2f}%): "
            f"シングル軸 {banker_cnt}鞍と大衆AI人気トラップ {trap_cnt}鞍のメリハリが効き、"
            f"{form_tag} ({total_tickets}点・¥{total_cost_yen:,}) で期待値プラス圏"
        )
    elif form_ev >= 0.92 and form_hit_prob >= 0.002:
        rec_action = "small_formation"
        rec_reason = (
            f"少額絞込み推奨 (EV={form_ev:.2f}倍 / 突破率={form_hit_prob * 100:.2f}%): "
            f"波乱対象 {chaos_cnt}鞍・AI人気トラップ {trap_cnt}鞍。点数を広げすぎず "
            f"{form_tag} ({total_tickets}点・¥{total_cost_yen:,}) で中穴狙撃"
        )
    else:
        rec_action = "skip_win5"
        rec_reason = (
            f"見送り推奨 (EV={form_ev:.2f}倍 / 突破率={form_hit_prob * 100:.2f}%): "
            f"30%控除と波乱({chaos_cnt}鞍)または堅軸集中でWIN5妙味薄。単体高EV狙いが優位"
        )

    return Win5SimulationReport(
        kaisai_date=kdt,
        strategy_mode=strategy_mode,
        score_mode=score_mode,
        budget_yen=budget_yen,
        pool_yen=pool_yen,
        carryover_yen=carryover_yen,
        effective_return_rate=eff_return_rate,
        leg_counts=list(best_counts),
        total_tickets=total_tickets,
        total_cost_yen=total_cost_yen,
        formation_hit_prob=round(form_hit_prob, 6),
        formation_expected_return_yen=int(round(form_exp_ret)),
        formation_ev=round(form_ev, 4),
        median_estimated_payout_yen=max(100, median_payout),
        chaos_leg_count=chaos_cnt,
        ai_trap_favorite_count=trap_cnt,
        single_banker_count=banker_cnt,
        win5_attractiveness_score=attractiveness,
        recommended_action=rec_action,
        recommendation_reason_ja=rec_reason,
        intraday_sync=intraday_sync,
        legs=legs_out,
        top_combinations=top_combos,
    )


def _load_offline_win5_leg_inputs(
    repository: RaceDataRepository,
    pipeline: HybridKeibaPipeline,
    kaisai_date: str,
    explicit_race_ids: list[str] | None,
    score_mode: ScoreMode,
    alpha_config: AlphaHackConfig | None,
) -> list[Win5LegInput]:
    kdt = kaisai_date.strip().replace("-", "")
    if explicit_race_ids:
        target_rids = explicit_race_ids
    else:
        all_rids = [rid for rid in repository.list_race_ids_since(kdt) if rid.startswith(kdt)]
        day_candidates: list[LiveDayRaceItem] = []
        for rid in all_rids:
            ents = repository.get_race_entries(rid)
            if not ents:
                continue
            v_code = rid[8:10] if len(rid) >= 12 and rid[8:10].isdigit() else ""
            v_name = extract_venue_name(ents[0].course) or JRA_VENUE_MAP.get(v_code, "JRA")
            r_no = int(rid[10:12]) if len(rid) >= 12 and rid[10:12].isdigit() else 11
            if r_no > 12:
                r_no = 11
            fake_sid = f"{kdt[:4]}{v_code or '09'}0101{r_no:02d}"
            day_candidates.append(
                LiveDayRaceItem(
                    site_race_id=fake_sid,
                    norm_race_id=rid,
                    venue_name=v_name,
                    race_number=r_no,
                    race_name=ents[0].race_name,
                    label=f"{v_name}{r_no}R",
                )
            )
        chosen_items = discover_win5_target_races(day_candidates)
        target_rids = [it.norm_race_id for it in chosen_items]

    if len(target_rids) != 5:
        raise ValueError(f"WIN5 対象レースIDは5件指定してください (指定数: {len(target_rids)})。")

    leg_inputs: list[Win5LegInput] = []
    for idx, rid in enumerate(target_rids, start=1):
        entries = repository.get_race_entries(rid)
        if not entries:
            raise ValueError(f"DuckDB 内に対象レースが見つかりません: {rid}")
        pred = pipeline.run_race(
            race_id=rid,
            dry_run=True,
            score_mode=score_mode,
            alpha_config=alpha_config,
        )
        v_code = rid[8:10] if len(rid) >= 12 and rid[8:10].isdigit() else ""
        v_name = extract_venue_name(entries[0].course) or JRA_VENUE_MAP.get(v_code, "JRA")
        r_no = int(rid[10:12]) if len(rid) >= 12 and rid[10:12].isdigit() else (6 + idx)
        r_no = max(1, min(12, r_no))
        leg_inputs.append(
            Win5LegInput(
                site_race_id="",
                norm_race_id=rid,
                venue_name=v_name,
                race_number=r_no,
                post_time="",
                entries=entries,
                prediction=pred,
            )
        )
    return leg_inputs


def run_win5_simulation(
    repository: RaceDataRepository,
    feature_store: DuckDBFeatureStore,
    pipeline: HybridKeibaPipeline,
    predictor: QuantitativePredictor,
    settings: Settings,
    fetcher: LiveHtmlFetcherProtocol | None,
    kaisai_date: str,
    explicit_races: list[str] | None = None,
    budget_yen: int = 5_000,
    pool_yen: int = 600_000_000,
    carryover_yen: int = 0,
    strategy_mode: Win5StrategyMode = "ev_anti_crowd",
    score_mode: ScoreMode = "benter",
    max_per_leg: int = 6,
    alpha_config: AlphaHackConfig | None = None,
    sync_intraday: bool = False,
    offline: bool = False,
    day_list_url_template: str = (
        "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={kaisai_date}"
    ),
) -> Win5SimulationReport:
    """指定開催日（または明示指定5レース）のWIN5期待値シミュレーションと最適フォーメーションを算出する。"""
    kdt = kaisai_date.strip().replace("-", "")
    if offline or fetcher is None:
        leg_inputs = _load_offline_win5_leg_inputs(
            repository=repository,
            pipeline=pipeline,
            kaisai_date=kdt,
            explicit_race_ids=explicit_races,
            score_mode=score_mode,
            alpha_config=alpha_config,
        )
        return optimize_win5_formation(
            kaisai_date=kdt,
            leg_inputs=leg_inputs,
            budget_yen=budget_yen,
            pool_yen=pool_yen,
            carryover_yen=carryover_yen,
            strategy_mode=strategy_mode,
            score_mode=score_mode,
            max_per_leg=max_per_leg,
        )

    day_items: list[LiveDayRaceItem] = []
    if not explicit_races or sync_intraday:
        list_html = fetcher.fetch_html_text(day_list_url_template.format(kaisai_date=kdt))
        day_items = parse_live_day_race_items(list_html, kaisai_date=kdt)

    if explicit_races:
        if len(explicit_races) != 5:
            raise ValueError(
                f"--races は5レース分指定してください (現在 {len(explicit_races)} 件)。"
            )
        by_sid = {it.site_race_id: it for it in day_items}
        target_specs: list[tuple[str, str | None, str, int, str]] = []
        for raw_r in explicit_races:
            it_m = by_sid.get(raw_r.strip())
            if it_m is not None:
                target_specs.append(
                    (
                        it_m.site_race_id,
                        it_m.norm_race_id,
                        it_m.venue_name,
                        it_m.race_number,
                        it_m.post_time,
                    )
                )
            else:
                target_specs.append((raw_r.strip(), None, "", 11, ""))
    else:
        win5_items = discover_win5_target_races(day_items)
        target_specs = [
            (it.site_race_id, it.norm_race_id, it.venue_name, it.race_number, it.post_time)
            for it in win5_items
        ]

    sync_sum: IntradaySyncSummary | None = None
    if sync_intraday:
        max_leg_no = max(spec[3] for spec in target_specs)
        sync_sum = sync_intraday_prior_results(
            repository=repository,
            feature_store=feature_store,
            fetcher=fetcher,
            kaisai_date=kdt,
            before_race_number=max_leg_no,
            preloaded_day_items=day_items if day_items else None,
            settings=settings,
            analyzer=pipeline.analyzer,
        )

    leg_inputs = []
    for race_tok, norm_override, v_hint, r_no_hint, p_time in target_specs:
        resp = execute_live_race_pipeline(
            repository=repository,
            feature_store=feature_store,
            pipeline=pipeline,
            predictor=predictor,
            settings=settings,
            fetcher=fetcher,
            race_or_url=race_tok,
            norm_race_id_override=norm_override,
            score_mode=score_mode,
            dry_run=True,
            total_budget=budget_yen,
            include_exotic_odds=False,
            alpha_config=alpha_config,
            sync_intraday=False,
        )
        entries = repository.get_race_entries(resp.norm_race_id)
        v_name = v_hint or JRA_VENUE_MAP.get(resp.site_race_id[4:6], "JRA")
        r_no = int(resp.site_race_id[10:12]) if len(resp.site_race_id) == 12 else r_no_hint
        leg_inputs.append(
            Win5LegInput(
                site_race_id=resp.site_race_id,
                norm_race_id=resp.norm_race_id,
                venue_name=v_name,
                race_number=r_no,
                post_time=p_time,
                entries=entries,
                prediction=resp.prediction,
            )
        )

    return optimize_win5_formation(
        kaisai_date=kdt,
        leg_inputs=leg_inputs,
        budget_yen=budget_yen,
        pool_yen=pool_yen,
        carryover_yen=carryover_yen,
        strategy_mode=strategy_mode,
        score_mode=score_mode,
        max_per_leg=max_per_leg,
        intraday_sync=sync_sum,
    )


def compare_win5_days(
    repository: RaceDataRepository,
    feature_store: DuckDBFeatureStore,
    pipeline: HybridKeibaPipeline,
    predictor: QuantitativePredictor,
    settings: Settings,
    fetcher: LiveHtmlFetcherProtocol | None,
    primary_date: str,
    compare_date: str,
    budget_yen: int = 5_000,
    pool_yen: int = 600_000_000,
    primary_carryover_yen: int = 0,
    compare_carryover_yen: int = 0,
    strategy_mode: Win5StrategyMode = "ev_anti_crowd",
    score_mode: ScoreMode = "benter",
    max_per_leg: int = 6,
    alpha_config: AlphaHackConfig | None = None,
    sync_intraday: bool = False,
    offline: bool = False,
) -> Win5WeekendComparisonReport:
    """土曜 vs 日曜など2開催日の WIN5 構造的期待値・難易度・魅力度スコアを定量比較する。"""
    rep_a = run_win5_simulation(
        repository=repository,
        feature_store=feature_store,
        pipeline=pipeline,
        predictor=predictor,
        settings=settings,
        fetcher=fetcher,
        kaisai_date=primary_date,
        budget_yen=budget_yen,
        pool_yen=pool_yen,
        carryover_yen=primary_carryover_yen,
        strategy_mode=strategy_mode,
        score_mode=score_mode,
        max_per_leg=max_per_leg,
        alpha_config=alpha_config,
        sync_intraday=sync_intraday,
        offline=offline,
    )
    rep_b = run_win5_simulation(
        repository=repository,
        feature_store=feature_store,
        pipeline=pipeline,
        predictor=predictor,
        settings=settings,
        fetcher=fetcher,
        kaisai_date=compare_date,
        budget_yen=budget_yen,
        pool_yen=pool_yen,
        carryover_yen=compare_carryover_yen,
        strategy_mode=strategy_mode,
        score_mode=score_mode,
        max_per_leg=max_per_leg,
        alpha_config=alpha_config,
        sync_intraday=sync_intraday,
        offline=offline,
    )

    dt_a = rep_a.kaisai_date
    dt_b = rep_b.kaisai_date
    sc_a = rep_a.win5_attractiveness_score
    sc_b = rep_b.win5_attractiveness_score
    score_diff = round(sc_b - sc_a, 1)

    if (
        rep_a.recommended_action == "skip_win5"
        and rep_b.recommended_action == "skip_win5"
        and max(rep_a.formation_ev, rep_b.formation_ev) < 0.88
    ):
        rec_dt = "skip_both"
        adv_ratio = round(
            max(rep_a.formation_ev, rep_b.formation_ev)
            / max(min(rep_a.formation_ev, rep_b.formation_ev), 0.01),
            3,
        )
        summary = (
            f"両日とも見送り推奨: {dt_a} (EV={rep_a.formation_ev:.2f} / 魅力度={sc_a}) vs "
            f"{dt_b} (EV={rep_b.formation_ev:.2f} / 魅力度={sc_b})。"
            f"30%控除を上回る非対称エッジが薄いため通常馬券への資金配分を推奨"
        )
    elif (sc_b, rep_b.formation_ev) >= (sc_a, rep_a.formation_ev):
        rec_dt = dt_b
        adv_ratio = round(rep_b.formation_ev / max(rep_a.formation_ev, 0.01), 3)
        summary = (
            f"【{dt_b} 優位】魅力度 {sc_b} vs {sc_a} "
            f"(EV {rep_b.formation_ev:.2f}倍 vs {rep_a.formation_ev:.2f}倍 / "
            f"優位比 {adv_ratio:.2f}x): {dt_b} は波乱 {rep_b.chaos_leg_count}鞍・"
            f"AIトラップ {rep_b.ai_trap_favorite_count}鞍・軸 {rep_b.single_banker_count}鞍"
        )
    else:
        rec_dt = dt_a
        adv_ratio = round(rep_a.formation_ev / max(rep_b.formation_ev, 0.01), 3)
        summary = (
            f"【{dt_a} 優位】魅力度 {sc_a} vs {sc_b} "
            f"(EV {rep_a.formation_ev:.2f}倍 vs {rep_b.formation_ev:.2f}倍 / "
            f"優位比 {adv_ratio:.2f}x): {dt_a} は軸 {rep_a.single_banker_count}鞍・"
            f"AIトラップ {rep_a.ai_trap_favorite_count}鞍で {dt_b} より効率的"
        )

    return Win5WeekendComparisonReport(
        primary_date=dt_a,
        compare_date=dt_b,
        primary_report=rep_a,
        compare_report=rep_b,
        recommended_date=rec_dt,
        ev_advantage_ratio=adv_ratio,
        score_diff=score_diff,
        comparison_summary_ja=summary,
    )
