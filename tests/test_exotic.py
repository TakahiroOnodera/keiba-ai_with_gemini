"""Harville 連勝式理論確率および合成オッズ・ダッチング配分のユニットテスト。"""

from __future__ import annotations

from itertools import combinations, permutations

import pytest

from keiba_ai.ml.exotic import (
    compute_dutching_allocation,
    compute_exacta_prob,
    compute_quinella_prob,
    compute_trio_prob,
    compute_wide_prob,
    generate_top_exotic_candidates,
)
from keiba_ai.schemas import ScoredHorse


def _sample_scored_horses() -> list[ScoredHorse]:
    return [
        ScoredHorse(
            horse_number=1,
            horse_name="A",
            odds=2.5,
            raw_score=1.0,
            win_prob=0.45,
            expected_value=1.125,
        ),
        ScoredHorse(
            horse_number=2,
            horse_name="B",
            odds=5.0,
            raw_score=0.5,
            win_prob=0.25,
            expected_value=1.25,
        ),
        ScoredHorse(
            horse_number=3,
            horse_name="C",
            odds=8.0,
            raw_score=0.2,
            win_prob=0.20,
            expected_value=1.60,
        ),
        ScoredHorse(
            horse_number=4,
            horse_name="D",
            odds=15.0,
            raw_score=-0.5,
            win_prob=0.10,
            expected_value=1.50,
        ),
    ]


def test_harville_probability_axioms() -> None:
    """馬単・馬連・三連複の全事象合計が 1.0、ワイド全組合計が 3.0 になる公理を検証する。"""
    probs = {1: 0.45, 2: 0.25, 3: 0.20, 4: 0.10}
    nums = [1, 2, 3, 4]

    exacta_sum = sum(compute_exacta_prob(probs, a, b) for a, b in permutations(nums, 2))
    assert exacta_sum == pytest.approx(1.0, abs=1e-6)

    quinella_sum = sum(compute_quinella_prob(probs, a, b) for a, b in combinations(nums, 2))
    assert quinella_sum == pytest.approx(1.0, abs=1e-6)

    trio_sum = sum(compute_trio_prob(probs, a, b, c) for a, b, c in combinations(nums, 3))
    assert trio_sum == pytest.approx(1.0, abs=1e-6)

    # 1レースで3着以内に入るペアは常に 3C2 = 3 組存在するためワイド確率総和は 3.0
    wide_sum = sum(compute_wide_prob(probs, a, b) for a, b in combinations(nums, 2))
    assert wide_sum == pytest.approx(3.0, abs=1e-6)


def test_generate_top_exotic_candidates_with_market_odds() -> None:
    """上位連勝式候補の生成および実オッズ指定時の期待値算出を検証する。"""
    scored = _sample_scored_horses()
    candidates = generate_top_exotic_candidates(
        scored_horses=scored,
        min_expected_value=1.05,
        top_k_per_type=2,
        market_odds_map={"馬連:1-2": 4.8},
    )
    assert len(candidates) == 6  # 馬連2 + ワイド2 + 三連複2
    matched = [c for c in candidates if c.bet_type == "馬連" and c.horse_numbers == [1, 2]]
    assert len(matched) == 1
    assert matched[0].market_odds == 4.8
    assert matched[0].expected_value is not None
    assert matched[0].expected_value > 1.0


def test_dutching_synthetic_odds_and_100yen_rounding() -> None:
    """合成オッズ計算と100円単位の均等払戻配分を検証する。"""
    plan = compute_dutching_allocation(
        ticket_odds={"馬連3-5": 6.0, "馬連1-5": 12.0},
        total_budget=9_000,
    )
    # 1 / (1/6 + 1/12) = 1 / (3/12) = 4.0
    assert plan.synthetic_odds == pytest.approx(4.0, abs=1e-3)
    assert plan.allocations["馬連3-5"] == 6_000
    assert plan.allocations["馬連1-5"] == 3_000
    assert plan.expected_payout == 36_000
