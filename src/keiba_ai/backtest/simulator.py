"""JRA 100円単位購入・確定払戻金に準拠した単勝および複合馬券バックテストシミュレーター。"""

from __future__ import annotations

from itertools import combinations, permutations
from typing import TYPE_CHECKING, Literal

from keiba_ai.alpha.engine import (
    IntradayPriorIndex,
    apply_market_alpha_hacks,
    build_in_memory_intraday_index,
)
from keiba_ai.ml.exotic import (
    compute_blended_exotic_tables,
    compute_race_exotic_tables,
    estimate_synthetic_market_odds,
    format_combination_key,
)
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.schemas import (
    AlphaHackConfig,
    BacktestReport,
    ExoticBacktestReport,
    HorseEntry,
    ScoreMode,
    TicketTypeBreakdown,
)

if TYPE_CHECKING:
    from keiba_ai.data.repository import RaceDataRepository

BetSizingStrategy = Literal["flat", "kelly"]

DEFAULT_EXOTIC_BET_TYPES: tuple[str, ...] = ("単勝", "複勝", "ワイド", "馬連", "三連複")

# 極端なオッズ歪みノイズを除外する券種別プレイアビリティ境界 (最小的中率, 最大想定オッズ)
_PLAYABILITY_LIMITS: dict[str, tuple[float, float]] = {
    "単勝": (0.040, 40.0),
    "複勝": (0.180, 10.0),
    "ワイド": (0.070, 30.0),
    "馬連": (0.030, 75.0),
    "馬単": (0.020, 110.0),
    "三連複": (0.018, 110.0),
    "三連単": (0.006, 250.0),
}


def compute_kelly_stake(
    win_prob: float,
    odds: float,
    bankroll: int,
    kelly_fraction: float = 0.25,
    max_bet_fraction: float = 0.05,
) -> int:
    """フラクショナル・ケリー基準に基づき 100円単位切り捨ての推奨賭け金を算出する。"""
    net_odds = odds - 1.0
    if net_odds <= 0.0 or bankroll < 100:
        return 0

    full_kelly = (win_prob * net_odds - (1.0 - win_prob)) / net_odds
    if full_kelly <= 0.0:
        return 0

    capped_fraction = min(kelly_fraction * full_kelly, max_bet_fraction)
    raw_stake = int(bankroll * capped_fraction)
    return (raw_stake // 100) * 100


def run_backtest(
    completed_races: dict[str, list[HorseEntry]],
    predictor: QuantitativePredictor,
    min_expected_value: float = 1.05,
    strategy: BetSizingStrategy = "flat",
    initial_bankroll: int = 100_000,
    flat_stake: int = 1_000,
    kelly_fraction: float = 0.25,
    max_bets_per_race: int = 1,
    max_odds: float = 40.0,
    min_win_prob: float = 0.04,
    score_mode: ScoreMode = "benter",
    alpha_config: AlphaHackConfig | None = None,
    repository: RaceDataRepository | None = None,
    intraday_index: IntradayPriorIndex | None = None,
) -> BacktestReport:
    """確定済みレース群に対して単勝バリュー投資シミュレーションを実行する。"""
    if flat_stake < 100 or flat_stake % 100 != 0:
        raise ValueError("flat_stake は 100円単位の正の整数で指定してください。")

    use_alpha = alpha_config is not None and alpha_config.is_any_enabled()
    eff_intra_idx = intraday_index
    if (
        use_alpha
        and alpha_config is not None
        and alpha_config.enable_intraday_track_bias
        and eff_intra_idx is None
    ):
        eff_intra_idx = build_in_memory_intraday_index(completed_races)

    bankroll = initial_bankroll
    peak_bankroll = initial_bankroll
    max_drawdown = 0

    bet_races = 0
    total_bets = 0
    hits = 0
    total_staked = 0
    total_return = 0

    for race_id in sorted(completed_races.keys()):
        entries = completed_races[race_id]
        entry_by_num = {e.horse_number: e for e in entries}
        scored = predictor.score_race(entries, mode=score_mode)
        eff_min_ev = min_expected_value
        if use_alpha and alpha_config is not None:
            scored, alpha_bundle = apply_market_alpha_hacks(
                entries=entries,
                scored_horses=scored,
                alpha_config=alpha_config,
                base_min_ev=min_expected_value,
                repository=repository,
                intraday_index=eff_intra_idx,
            )
            if alpha_config.enable_market_selectivity_gate:
                eff_min_ev = alpha_bundle.effective_min_ev

        candidates = [
            s
            for s in scored
            if s.expected_value >= eff_min_ev and s.odds <= max_odds and s.win_prob >= min_win_prob
        ]
        selected = candidates[:max_bets_per_race]

        race_staked = 0
        race_return = 0
        race_bet_placed = False

        for candidate in selected:
            if strategy == "flat":
                stake = flat_stake
            else:
                stake = compute_kelly_stake(
                    win_prob=candidate.win_prob,
                    odds=candidate.odds * candidate.effective_odds_factor,
                    bankroll=bankroll,
                    kelly_fraction=kelly_fraction,
                )

            if stake < 100:
                continue

            race_bet_placed = True
            total_bets += 1
            race_staked += stake

            actual_entry = entry_by_num[candidate.horse_number]
            if actual_entry.finish_position == 1:
                hits += 1
                payout_per_100 = int(round(candidate.odds * 100))
                race_return += (stake // 100) * payout_per_100

        if race_bet_placed:
            bet_races += 1
            total_staked += race_staked
            total_return += race_return
            bankroll = bankroll - race_staked + race_return
            peak_bankroll = max(peak_bankroll, bankroll)
            drawdown = peak_bankroll - bankroll
            max_drawdown = max(max_drawdown, drawdown)

    hit_rate = (hits / total_bets) if total_bets > 0 else 0.0
    roi_pct = (total_return / total_staked * 100.0) if total_staked > 0 else 0.0

    return BacktestReport(
        strategy=strategy,
        score_mode=score_mode,
        min_expected_value=min_expected_value,
        total_races=len(completed_races),
        bet_races=bet_races,
        total_bets=total_bets,
        hits=hits,
        hit_rate=round(hit_rate, 4),
        total_staked=total_staked,
        total_return=total_return,
        net_profit=total_return - total_staked,
        roi_pct=round(roi_pct, 2),
        max_drawdown=max_drawdown,
    )


def run_exotic_backtest(
    completed_races: dict[str, list[HorseEntry]],
    payout_lookup: dict[str, dict[tuple[str, str], int]],
    predictor: QuantitativePredictor,
    bet_types: tuple[str, ...] | list[str] = DEFAULT_EXOTIC_BET_TYPES,
    min_expected_value: float = 1.05,
    strategy: BetSizingStrategy = "flat",
    initial_bankroll: int = 100_000,
    flat_stake: int = 1_000,
    kelly_fraction: float = 0.15,
    max_bets_per_type: int = 1,
    max_bets_per_race: int = 2,
    max_runner_odds: float = 40.0,
    stern_gamma: float | None = None,
    score_mode: ScoreMode = "benter",
    alpha_config: AlphaHackConfig | None = None,
    repository: RaceDataRepository | None = None,
    intraday_index: IntradayPriorIndex | None = None,
) -> ExoticBacktestReport:
    """JRA確定払戻とStern/展開相関MC確率で複合馬券バックテストを実行する。"""
    if flat_stake < 100 or flat_stake % 100 != 0:
        raise ValueError("flat_stake は 100円単位の正の整数で指定してください。")

    normalized_types = [bt.strip() for bt in bet_types if bt.strip()]
    if not normalized_types:
        raise ValueError("評価対象の券種 (bet_types) を1種類以上指定してください。")
    unsupported = [bt for bt in normalized_types if bt not in _PLAYABILITY_LIMITS]
    if unsupported:
        raise ValueError(f"未対応の券種が含まれています: {', '.join(unsupported)}")

    active_gamma = (
        stern_gamma if stern_gamma is not None else predictor.stern_gamma_for_mode(score_mode)
    )
    if active_gamma <= 0.0:
        raise ValueError("stern_gamma は正の実数で指定してください。")

    use_alpha = alpha_config is not None and alpha_config.is_any_enabled()
    eff_intra_idx = intraday_index
    if (
        use_alpha
        and alpha_config is not None
        and alpha_config.enable_intraday_track_bias
        and eff_intra_idx is None
    ):
        eff_intra_idx = build_in_memory_intraday_index(completed_races)

    bankroll = initial_bankroll
    peak_bankroll = initial_bankroll
    max_drawdown = 0

    payout_matched_races = 0
    bet_races = 0
    total_bets = 0
    hits = 0
    total_staked = 0
    total_return = 0

    per_type: dict[str, dict[str, int]] = {
        bt: {"bets": 0, "hits": 0, "staked": 0, "return": 0} for bt in normalized_types
    }

    for race_id in sorted(completed_races.keys()):
        race_payouts = payout_lookup.get(race_id)
        if not race_payouts:
            continue

        payout_matched_races += 1
        entries = completed_races[race_id]
        n_runners = len(entries)
        if n_runners < 2:
            continue

        scored = predictor.score_race(entries, mode=score_mode)
        eff_min_ev = min_expected_value
        intra_style = 0.0
        if use_alpha and alpha_config is not None:
            scored, alpha_bundle = apply_market_alpha_hacks(
                entries=entries,
                scored_horses=scored,
                alpha_config=alpha_config,
                base_min_ev=min_expected_value,
                repository=repository,
                intraday_index=eff_intra_idx,
            )
            if alpha_config.enable_market_selectivity_gate:
                eff_min_ev = alpha_bundle.effective_min_ev
            if alpha_config.enable_intraday_track_bias and alpha_bundle.intraday_bias is not None:
                intra_style = alpha_bundle.intraday_bias.style_bias_index

        total_mod = sum(max(s.win_prob, 1e-9) for s in scored)
        model_probs = {s.horse_number: max(s.win_prob, 1e-9) / total_mod for s in scored}
        inv_mkt = {s.horse_number: 1.0 / max(s.odds, 1.01) for s in scored}
        total_mkt = sum(inv_mkt.values())
        mkt_probs = {num: val / max(total_mkt, 1e-12) for num, val in inv_mkt.items()}

        if use_alpha and alpha_config is not None and alpha_config.enable_pace_correlated_exotics:
            model_tbl = compute_blended_exotic_tables(
                model_probs,
                entries=entries,
                stern_gamma=active_gamma,
                mc_weight=0.55,
                intraday_style_bias=intra_style,
                n_sims=2_500,
            )
        else:
            model_tbl = compute_race_exotic_tables(model_probs, stern_gamma=active_gamma)
        mkt_tbl = compute_race_exotic_tables(mkt_probs, stern_gamma=active_gamma)
        idx_of = model_tbl.index_map

        scored_by_num = {s.horse_number: s for s in scored}
        playable_nums = sorted(e.horse_number for e in entries if e.odds <= max_runner_odds)

        # (est_ev, p_mod, est_odds, bet_type, combo_key)
        race_candidates: list[tuple[float, float, float, str, str]] = []

        for bt in normalized_types:
            min_p, max_o = _PLAYABILITY_LIMITS[bt]
            type_pool: list[tuple[float, float, float, str, str]] = []

            if bt == "単勝":
                for h in playable_nums:
                    sh = scored_by_num[h]
                    p_m = sh.win_prob
                    o_m = sh.odds
                    ev = sh.expected_value
                    if p_m >= min_p and o_m <= max_o and ev >= eff_min_ev:
                        type_pool.append((ev, p_m, o_m, bt, str(h)))

            elif bt == "複勝" and n_runners >= 5:
                for h in playable_nums:
                    ih = idx_of[h]
                    p_m = float(model_tbl.place[ih])
                    p_k = float(mkt_tbl.place[ih])
                    o_m = estimate_synthetic_market_odds("複勝", p_k)
                    ev = p_m * o_m
                    if p_m >= min_p and o_m <= max_o and ev >= eff_min_ev:
                        type_pool.append((ev, p_m, o_m, bt, str(h)))

            elif bt == "ワイド" and n_runners >= 3 and len(playable_nums) >= 2:
                for a, b in combinations(playable_nums, 2):
                    ia, ib = idx_of[a], idx_of[b]
                    p_m = float(model_tbl.wide[ia, ib])
                    p_k = float(mkt_tbl.wide[ia, ib])
                    o_m = estimate_synthetic_market_odds("ワイド", p_k)
                    ev = p_m * o_m
                    if p_m >= min_p and o_m <= max_o and ev >= eff_min_ev:
                        type_pool.append((ev, p_m, o_m, bt, format_combination_key(bt, (a, b))))

            elif bt == "馬連" and len(playable_nums) >= 2:
                for a, b in combinations(playable_nums, 2):
                    ia, ib = idx_of[a], idx_of[b]
                    p_m = float(model_tbl.quinella[ia, ib])
                    p_k = float(mkt_tbl.quinella[ia, ib])
                    o_m = estimate_synthetic_market_odds("馬連", p_k)
                    ev = p_m * o_m
                    if p_m >= min_p and o_m <= max_o and ev >= eff_min_ev:
                        type_pool.append((ev, p_m, o_m, bt, format_combination_key(bt, (a, b))))

            elif bt == "馬単" and len(playable_nums) >= 2:
                for a, b in permutations(playable_nums, 2):
                    ia, ib = idx_of[a], idx_of[b]
                    p_m = float(model_tbl.exacta[ia, ib])
                    p_k = float(mkt_tbl.exacta[ia, ib])
                    o_m = estimate_synthetic_market_odds("馬単", p_k)
                    ev = p_m * o_m
                    if p_m >= min_p and o_m <= max_o and ev >= eff_min_ev:
                        type_pool.append((ev, p_m, o_m, bt, format_combination_key(bt, (a, b))))

            elif bt == "三連複" and n_runners >= 3 and len(playable_nums) >= 3:
                for a, b, c in combinations(playable_nums, 3):
                    ia, ib, ic = idx_of[a], idx_of[b], idx_of[c]
                    p_m = float(model_tbl.trio[ia, ib, ic])
                    p_k = float(mkt_tbl.trio[ia, ib, ic])
                    o_m = estimate_synthetic_market_odds("三連複", p_k)
                    ev = p_m * o_m
                    if p_m >= min_p and o_m <= max_o and ev >= eff_min_ev:
                        type_pool.append((ev, p_m, o_m, bt, format_combination_key(bt, (a, b, c))))

            elif bt == "三連単" and n_runners >= 3 and len(playable_nums) >= 3:
                for a, b, c in permutations(playable_nums, 3):
                    ia, ib, ic = idx_of[a], idx_of[b], idx_of[c]
                    p_m = float(model_tbl.trifecta[ia, ib, ic])
                    p_k = float(mkt_tbl.trifecta[ia, ib, ic])
                    o_m = estimate_synthetic_market_odds("三連単", p_k)
                    ev = p_m * o_m
                    if p_m >= min_p and o_m <= max_o and ev >= eff_min_ev:
                        type_pool.append((ev, p_m, o_m, bt, format_combination_key(bt, (a, b, c))))

            type_pool.sort(key=lambda item: item[0], reverse=True)
            race_candidates.extend(type_pool[:max_bets_per_type])

        race_candidates.sort(key=lambda item: item[0], reverse=True)
        selected = race_candidates[:max_bets_per_race]

        race_staked = 0
        race_return = 0
        race_bet_placed = False

        for _ev, p_mod, est_odds, bt, combo_key in selected:
            if strategy == "flat":
                stake = flat_stake
            else:
                stake = compute_kelly_stake(
                    win_prob=p_mod,
                    odds=est_odds,
                    bankroll=bankroll,
                    kelly_fraction=kelly_fraction,
                    max_bet_fraction=0.03,
                )

            if stake < 100:
                continue

            race_bet_placed = True
            total_bets += 1
            race_staked += stake
            per_type[bt]["bets"] += 1
            per_type[bt]["staked"] += stake

            payout_per_100 = race_payouts.get((bt, combo_key), 0)
            if payout_per_100 > 0:
                hits += 1
                ticket_return = (stake // 100) * payout_per_100
                race_return += ticket_return
                per_type[bt]["hits"] += 1
                per_type[bt]["return"] += ticket_return

        if race_bet_placed:
            bet_races += 1
            total_staked += race_staked
            total_return += race_return
            bankroll = bankroll - race_staked + race_return
            peak_bankroll = max(peak_bankroll, bankroll)
            drawdown = peak_bankroll - bankroll
            max_drawdown = max(max_drawdown, drawdown)

    breakdown: list[TicketTypeBreakdown] = []
    for bt in normalized_types:
        st = per_type[bt]
        b_cnt = st["bets"]
        h_cnt = st["hits"]
        stk = st["staked"]
        ret = st["return"]
        breakdown.append(
            TicketTypeBreakdown(
                bet_type=bt,
                total_bets=b_cnt,
                hits=h_cnt,
                hit_rate=round((h_cnt / b_cnt) if b_cnt > 0 else 0.0, 4),
                total_staked=stk,
                total_return=ret,
                net_profit=ret - stk,
                roi_pct=round((ret / stk * 100.0) if stk > 0 else 0.0, 2),
            )
        )

    hit_rate = (hits / total_bets) if total_bets > 0 else 0.0
    roi_pct = (total_return / total_staked * 100.0) if total_staked > 0 else 0.0

    return ExoticBacktestReport(
        strategy=strategy,
        score_mode=score_mode,
        bet_types=normalized_types,
        stern_gamma=round(active_gamma, 4),
        min_expected_value=min_expected_value,
        total_races=len(completed_races),
        payout_matched_races=payout_matched_races,
        bet_races=bet_races,
        total_bets=total_bets,
        hits=hits,
        hit_rate=round(hit_rate, 4),
        total_staked=total_staked,
        total_return=total_return,
        net_profit=total_return - total_staked,
        roi_pct=round(roi_pct, 2),
        max_drawdown=max_drawdown,
        breakdown_by_type=breakdown,
    )
