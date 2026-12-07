"""Harville (1973) 条件付き確率モデルによる連勝式馬券の理論確率・合成オッズ算出エンジン。

単勝推定勝率ベクトルから馬単・馬連・三連単・三連複・ワイドの的中確率および損益分岐オッズを導出し、
複数買い目購入時の合成オッズと JRA 100円単位の均等払戻（ダッチング）資金配分を計算する。
"""

from __future__ import annotations

from itertools import combinations, permutations

from keiba_ai.schemas import DutchingPlan, ExoticTicketCandidate, ScoredHorse


def _normalized_prob_map(scored_horses: list[ScoredHorse]) -> dict[int, float]:
    """各馬番の勝率を合計 1.0 に再正規化した辞書を返す。"""
    total = sum(max(s.win_prob, 1e-9) for s in scored_horses)
    return {s.horse_number: max(s.win_prob, 1e-9) / total for s in scored_horses}


def compute_exacta_prob(probs: dict[int, float], first: int, second: int) -> float:
    """馬単 (first -> second) の Harville 理論的中確率を計算する。"""
    if first == second:
        return 0.0
    p1 = probs[first]
    denom = max(1.0 - p1, 1e-9)
    return p1 * (probs[second] / denom)


def compute_quinella_prob(probs: dict[int, float], h1: int, h2: int) -> float:
    """馬連 ({h1, h2} 順不同 1-2着) の理論的中確率を計算する。"""
    if h1 == h2:
        return 0.0
    return compute_exacta_prob(probs, h1, h2) + compute_exacta_prob(probs, h2, h1)


def compute_trifecta_prob(
    probs: dict[int, float],
    first: int,
    second: int,
    third: int,
) -> float:
    """三連単 (first -> second -> third) の Harville 理論的中確率を計算する。"""
    if len({first, second, third}) < 3:
        return 0.0
    p1 = probs[first]
    p2 = probs[second]
    p3 = probs[third]
    denom1 = max(1.0 - p1, 1e-9)
    denom2 = max(1.0 - p1 - p2, 1e-9)
    return p1 * (p2 / denom1) * (p3 / denom2)


def compute_trio_prob(probs: dict[int, float], h1: int, h2: int, h3: int) -> float:
    """三連複 ({h1, h2, h3} 順不同 1-2-3着) の理論的中確率を計算する。"""
    if len({h1, h2, h3}) < 3:
        return 0.0
    return sum(compute_trifecta_prob(probs, a, b, c) for a, b, c in permutations((h1, h2, h3), 3))


def compute_wide_prob(probs: dict[int, float], h1: int, h2: int) -> float:
    """ワイド ({h1, h2} の双方が3着以内) の理論的中確率を計算する。"""
    if h1 == h2 or len(probs) < 3:
        return 0.0
    others = [num for num in probs if num not in (h1, h2)]
    return sum(compute_trio_prob(probs, h1, h2, third) for third in others)


def _build_candidate(
    bet_type: str,
    nums: list[int],
    prob: float,
    min_ev: float,
    market_odds_map: dict[str, float] | None,
) -> ExoticTicketCandidate:
    clamped = min(max(prob, 1e-6), 1.0)
    fair_odds = 1.0 / clamped
    min_odds = min_ev / clamped
    key = f"{bet_type}:{'-'.join(str(n) for n in nums)}"
    mkt_odds = market_odds_map.get(key) if market_odds_map else None
    ev = round(clamped * mkt_odds, 4) if mkt_odds is not None else None
    return ExoticTicketCandidate(
        bet_type=bet_type,
        horse_numbers=nums,
        hit_prob=round(clamped, 4),
        fair_odds=round(fair_odds, 2),
        min_profitable_odds=round(min_odds, 2),
        market_odds=mkt_odds,
        expected_value=ev,
    )


def generate_top_exotic_candidates(
    scored_horses: list[ScoredHorse],
    min_expected_value: float = 1.05,
    top_k_per_type: int = 3,
    market_odds_map: dict[str, float] | None = None,
) -> list[ExoticTicketCandidate]:
    """馬連・ワイド・三連複の理論確率上位組み合わせと必要最低オッズ一覧を生成する。"""
    if len(scored_horses) < 2:
        return []

    probs = _normalized_prob_map(scored_horses)
    horse_nums = sorted(probs.keys())
    results: list[ExoticTicketCandidate] = []

    # 馬連上位
    quinellas: list[tuple[list[int], float]] = [
        ([a, b], compute_quinella_prob(probs, a, b)) for a, b in combinations(horse_nums, 2)
    ]
    quinellas.sort(key=lambda x: x[1], reverse=True)
    for nums, p in quinellas[:top_k_per_type]:
        results.append(_build_candidate("馬連", nums, p, min_expected_value, market_odds_map))

    # ワイド上位（3頭以上の場合）
    if len(horse_nums) >= 3:
        wides: list[tuple[list[int], float]] = [
            ([a, b], compute_wide_prob(probs, a, b)) for a, b in combinations(horse_nums, 2)
        ]
        wides.sort(key=lambda x: x[1], reverse=True)
        for nums, p in wides[:top_k_per_type]:
            results.append(_build_candidate("ワイド", nums, p, min_expected_value, market_odds_map))

        # 三連複上位
        trios: list[tuple[list[int], float]] = [
            ([a, b, c], compute_trio_prob(probs, a, b, c))
            for a, b, c in combinations(horse_nums, 3)
        ]
        trios.sort(key=lambda x: x[1], reverse=True)
        for nums, p in trios[:top_k_per_type]:
            results.append(_build_candidate("三連複", nums, p, min_expected_value, market_odds_map))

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
