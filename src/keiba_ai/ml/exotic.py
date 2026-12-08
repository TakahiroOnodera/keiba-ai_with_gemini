"""Harville (1973) および Stern (1990) ガンマ減衰条件付き確率モデルによる連勝式馬券評価エンジン。

単勝推定勝率ベクトルと2・3着減衰係数 (stern_gamma) から複勝・馬単・馬連・ワイド・三連複・三連単の
理論的中確率および単勝市場オッズ由来の合成期待値（Estimated EV）を高速テンソル演算で導出し、
複数買い目購入時の合成オッズと JRA 100円単位の均等払戻（ダッチング）資金配分を計算する。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np

from keiba_ai.schemas import DutchingPlan, ExoticTicketCandidate, ScoredHorse

# JRA 法定払戻率（1 - 控除率）
JRA_RETURN_RATES: dict[str, float] = {
    "単勝": 0.800,
    "複勝": 0.800,
    "枠連": 0.775,
    "馬連": 0.775,
    "ワイド": 0.775,
    "馬単": 0.750,
    "三連複": 0.750,
    "三連単": 0.725,
}

ORDERED_BET_TYPES: frozenset[str] = frozenset({"単勝", "馬単", "三連単"})


@dataclass(frozen=True)
class RaceExoticTables:
    """1レース分の全連勝式確率テンソルおよび馬番インデックス対応表。"""

    horse_numbers: list[int]
    index_map: dict[int, int]
    win: np.ndarray
    place: np.ndarray
    exacta: np.ndarray
    quinella: np.ndarray
    wide: np.ndarray
    trifecta: np.ndarray
    trio: np.ndarray


def format_combination_key(bet_type: str, horse_numbers: list[int] | tuple[int, ...]) -> str:
    """券種に応じた正規化馬番キー（順不同券種は昇順ソート、着順指定券種は順序保持）を返す。"""
    nums = list(horse_numbers) if bet_type in ORDERED_BET_TYPES else sorted(horse_numbers)
    return "-".join(str(n) for n in nums)


def _normalized_prob_map(scored_horses: list[ScoredHorse]) -> dict[int, float]:
    """各馬番の勝率を合計 1.0 に再正規化した辞書を返す。"""
    total = sum(max(s.win_prob, 1e-9) for s in scored_horses)
    return {s.horse_number: max(s.win_prob, 1e-9) / total for s in scored_horses}


def _market_implied_prob_map(scored_horses: list[ScoredHorse]) -> dict[int, float]:
    """各馬番の単勝オッズ逆数を合計 1.0（控除率除去）に正規化した市場暗示勝率辞書を返す。"""
    inv = {s.horse_number: 1.0 / max(s.odds, 1.01) for s in scored_horses}
    total = sum(inv.values())
    return {num: val / max(total, 1e-12) for num, val in inv.items()}


def compute_race_exotic_tables(
    probs: dict[int, float],
    stern_gamma: float = 1.0,
) -> RaceExoticTables:
    """Stern (1990) ガンマ減衰（gamma=1.0 で Harville 一致）で全券種の確率テンソルを算出する。"""
    if stern_gamma <= 0.0:
        raise ValueError("stern_gamma は正の実数で指定してください。")

    horse_nums = sorted(probs.keys())
    n = len(horse_nums)
    index_map = {num: idx for idx, num in enumerate(horse_nums)}

    if n == 0:
        empty1 = np.zeros(0, dtype=np.float64)
        empty2 = np.zeros((0, 0), dtype=np.float64)
        empty3 = np.zeros((0, 0, 0), dtype=np.float64)
        return RaceExoticTables(
            horse_numbers=[],
            index_map={},
            win=empty1,
            place=empty1,
            exacta=empty2,
            quinella=empty2,
            wide=empty2,
            trifecta=empty3,
            trio=empty3,
        )

    raw_p = np.array([max(probs[num], 1e-9) for num in horse_nums], dtype=np.float64)
    p1 = raw_p / np.sum(raw_p)
    exacta = np.zeros((n, n), dtype=np.float64)
    quinella = np.zeros((n, n), dtype=np.float64)
    wide = np.zeros((n, n), dtype=np.float64)
    trifecta = np.zeros((n, n, n), dtype=np.float64)
    trio = np.zeros((n, n, n), dtype=np.float64)

    if n == 1:
        return RaceExoticTables(
            horse_numbers=horse_nums,
            index_map=index_map,
            win=p1,
            place=p1.copy(),
            exacta=exacta,
            quinella=quinella,
            wide=wide,
            trifecta=trifecta,
            trio=trio,
        )

    weights = np.power(p1, stern_gamma)
    w_sum = float(np.sum(weights))
    denom2 = np.maximum(w_sum - weights, 1e-12)
    exacta = p1[:, None] * (weights[None, :] / denom2[:, None])
    np.fill_diagonal(exacta, 0.0)
    quinella = exacta + exacta.T

    if n >= 3:
        denom3 = np.maximum(w_sum - weights[:, None] - weights[None, :], 1e-12)
        trifecta = exacta[:, :, None] * (weights[None, None, :] / denom3[:, :, None])
        diag = np.arange(n)
        trifecta[diag, :, diag] = 0.0
        trifecta[:, diag, diag] = 0.0

        trio = (
            trifecta
            + trifecta.transpose(0, 2, 1)
            + trifecta.transpose(1, 0, 2)
            + trifecta.transpose(1, 2, 0)
            + trifecta.transpose(2, 0, 1)
            + trifecta.transpose(2, 1, 0)
        )
        wide = np.sum(trio, axis=2)
        np.fill_diagonal(wide, 0.0)

    # JRA 複勝払戻条件（8頭以上: 3着払い / 5〜7頭: 2着払い / 4頭以下: 1着相当）
    if n >= 8:
        place = p1 + np.sum(exacta, axis=0) + np.sum(trifecta, axis=(0, 1))
    elif n >= 5:
        place = p1 + np.sum(exacta, axis=0)
    else:
        place = p1.copy()

    return RaceExoticTables(
        horse_numbers=horse_nums,
        index_map=index_map,
        win=p1,
        place=np.clip(place, 0.0, 1.0),
        exacta=exacta,
        quinella=quinella,
        wide=wide,
        trifecta=trifecta,
        trio=trio,
    )


def compute_exacta_prob(
    probs: dict[int, float],
    first: int,
    second: int,
    stern_gamma: float = 1.0,
) -> float:
    """馬単 (first -> second) の Harville / Stern 理論的中確率を計算する。"""
    if first == second:
        return 0.0
    p1 = probs[first]
    if stern_gamma == 1.0:
        denom = max(1.0 - p1, 1e-9)
        return p1 * (probs[second] / denom)

    weights = {k: max(v, 1e-9) ** stern_gamma for k, v in probs.items()}
    denom = max(sum(v for k, v in weights.items() if k != first), 1e-12)
    return p1 * (weights[second] / denom)


def compute_quinella_prob(
    probs: dict[int, float],
    h1: int,
    h2: int,
    stern_gamma: float = 1.0,
) -> float:
    """馬連 ({h1, h2} 順不同 1-2着) の理論的中確率を計算する。"""
    if h1 == h2:
        return 0.0
    return compute_exacta_prob(probs, h1, h2, stern_gamma=stern_gamma) + compute_exacta_prob(
        probs, h2, h1, stern_gamma=stern_gamma
    )


def compute_trifecta_prob(
    probs: dict[int, float],
    first: int,
    second: int,
    third: int,
    stern_gamma: float = 1.0,
) -> float:
    """三連単 (first -> second -> third) の Harville / Stern 理論的中確率を計算する。"""
    if len({first, second, third}) < 3:
        return 0.0
    p1 = probs[first]
    if stern_gamma == 1.0:
        p2 = probs[second]
        p3 = probs[third]
        denom1 = max(1.0 - p1, 1e-9)
        denom2 = max(1.0 - p1 - p2, 1e-9)
        return p1 * (p2 / denom1) * (p3 / denom2)

    weights = {k: max(v, 1e-9) ** stern_gamma for k, v in probs.items()}
    w_sum = sum(weights.values())
    denom1 = max(w_sum - weights[first], 1e-12)
    denom2 = max(denom1 - weights[second], 1e-12)
    return p1 * (weights[second] / denom1) * (weights[third] / denom2)


def compute_trio_prob(
    probs: dict[int, float],
    h1: int,
    h2: int,
    h3: int,
    stern_gamma: float = 1.0,
) -> float:
    """三連複 ({h1, h2, h3} 順不同 1-2-3着) の理論的中確率を計算する。"""
    if len({h1, h2, h3}) < 3:
        return 0.0
    return sum(
        compute_trifecta_prob(probs, a, b, c, stern_gamma=stern_gamma)
        for a, b, c in permutations((h1, h2, h3), 3)
    )


def compute_wide_prob(
    probs: dict[int, float],
    h1: int,
    h2: int,
    stern_gamma: float = 1.0,
) -> float:
    """ワイド ({h1, h2} の双方が3着以内) の理論的中確率を計算する。"""
    if h1 == h2 or len(probs) < 3:
        return 0.0
    others = [num for num in probs if num not in (h1, h2)]
    return sum(compute_trio_prob(probs, h1, h2, third, stern_gamma=stern_gamma) for third in others)


def compute_place_prob(
    probs: dict[int, float],
    horse: int,
    stern_gamma: float = 1.0,
) -> float:
    """JRA 出走頭数条件に準拠した複勝（3着以内または2着以内）の理論的中確率を計算する。"""
    if horse not in probs:
        return 0.0
    tables = compute_race_exotic_tables(probs, stern_gamma=stern_gamma)
    return float(tables.place[tables.index_map[horse]])


def estimate_synthetic_market_odds(bet_type: str, market_hit_prob: float) -> float:
    """JRA 法定払戻率と単勝オッズ由来の市場的中確率から連勝式の推定市場オッズを算出する。"""
    return_rate = JRA_RETURN_RATES.get(bet_type, 0.75)
    return max(1.1, return_rate / max(market_hit_prob, 1e-6))


def _build_candidate(
    bet_type: str,
    nums: list[int],
    prob: float,
    mkt_prob: float,
    min_ev: float,
    market_odds_map: dict[str, float] | None,
) -> ExoticTicketCandidate:
    clamped = min(max(prob, 1e-6), 1.0)
    fair_odds = 1.0 / clamped
    min_odds = min_ev / clamped
    est_mkt_odds = estimate_synthetic_market_odds(bet_type, mkt_prob)
    est_ev = clamped * est_mkt_odds

    combo_key = format_combination_key(bet_type, nums)
    key = f"{bet_type}:{combo_key}"
    mkt_odds = market_odds_map.get(key) if market_odds_map else None
    ev = round(clamped * mkt_odds, 4) if mkt_odds is not None else None
    return ExoticTicketCandidate(
        bet_type=bet_type,
        horse_numbers=nums,
        hit_prob=round(clamped, 4),
        fair_odds=round(fair_odds, 2),
        min_profitable_odds=round(min_odds, 2),
        estimated_market_odds=round(est_mkt_odds, 2),
        estimated_ev=round(est_ev, 4),
        market_odds=mkt_odds,
        expected_value=ev,
    )


def generate_top_exotic_candidates(
    scored_horses: list[ScoredHorse],
    min_expected_value: float = 1.05,
    top_k_per_type: int = 3,
    market_odds_map: dict[str, float] | None = None,
    stern_gamma: float = 1.0,
) -> list[ExoticTicketCandidate]:
    """馬連・ワイド・三連複の理論確率上位組み合わせ・推定市場オッズ・必要最低オッズを生成する。"""
    if len(scored_horses) < 2:
        return []

    model_probs = _normalized_prob_map(scored_horses)
    mkt_probs = _market_implied_prob_map(scored_horses)
    model_tbl = compute_race_exotic_tables(model_probs, stern_gamma=stern_gamma)
    mkt_tbl = compute_race_exotic_tables(mkt_probs, stern_gamma=stern_gamma)

    horse_nums = model_tbl.horse_numbers
    idx_of = model_tbl.index_map
    results: list[ExoticTicketCandidate] = []

    # 馬連上位
    quinellas: list[tuple[list[int], float, float]] = [
        (
            [a, b],
            float(model_tbl.quinella[idx_of[a], idx_of[b]]),
            float(mkt_tbl.quinella[idx_of[a], idx_of[b]]),
        )
        for a, b in combinations(horse_nums, 2)
    ]
    quinellas.sort(key=lambda x: x[1], reverse=True)
    for nums, p_mod, p_mkt in quinellas[:top_k_per_type]:
        results.append(
            _build_candidate("馬連", nums, p_mod, p_mkt, min_expected_value, market_odds_map)
        )

    # ワイド・三連複上位（3頭以上の場合）
    if len(horse_nums) >= 3:
        wides: list[tuple[list[int], float, float]] = [
            (
                [a, b],
                float(model_tbl.wide[idx_of[a], idx_of[b]]),
                float(mkt_tbl.wide[idx_of[a], idx_of[b]]),
            )
            for a, b in combinations(horse_nums, 2)
        ]
        wides.sort(key=lambda x: x[1], reverse=True)
        for nums, p_mod, p_mkt in wides[:top_k_per_type]:
            results.append(
                _build_candidate("ワイド", nums, p_mod, p_mkt, min_expected_value, market_odds_map)
            )

        trios: list[tuple[list[int], float, float]] = [
            (
                [a, b, c],
                float(model_tbl.trio[idx_of[a], idx_of[b], idx_of[c]]),
                float(mkt_tbl.trio[idx_of[a], idx_of[b], idx_of[c]]),
            )
            for a, b, c in combinations(horse_nums, 3)
        ]
        trios.sort(key=lambda x: x[1], reverse=True)
        for nums, p_mod, p_mkt in trios[:top_k_per_type]:
            results.append(
                _build_candidate("三連複", nums, p_mod, p_mkt, min_expected_value, market_odds_map)
            )

    return results


def compute_dutching_allocation(
    ticket_odds: dict[str, float],
    total_budget: int,
) -> DutchingPlan:
    """複数買い目のオッズ辞書から合成オッズと100円単位の均等払戻配分を計算する。"""
    if not ticket_odds:
        raise ValueError("買い目オッズ辞書が空です。")
    if total_budget < 100:
        raise ValueError("総予算は100円以上で指定してください。")

    inv_sum = 0.0
    for key, odds in ticket_odds.items():
        if odds <= 1.0:
            raise ValueError(f"オッズは 1.0 より大きい必要があります ({key}={odds})")
        inv_sum += 1.0 / odds

    synthetic_odds = 1.0 / inv_sum

    allocations: dict[str, int] = {}
    for key, odds in ticket_odds.items():
        weight = (1.0 / odds) / inv_sum
        raw_yen = total_budget * weight
        rounded_yen = max(100, int(round(raw_yen / 100.0)) * 100)
        allocations[key] = rounded_yen

    allocated_total = sum(allocations.values())
    payouts = [(amt // 100) * int(round(ticket_odds[k] * 100)) for k, amt in allocations.items()]
    expected_payout = min(payouts) if payouts else 0

    return DutchingPlan(
        total_budget=total_budget,
        allocated_total=allocated_total,
        synthetic_odds=round(synthetic_odds, 3),
        allocations=allocations,
        expected_payout=expected_payout,
    )
