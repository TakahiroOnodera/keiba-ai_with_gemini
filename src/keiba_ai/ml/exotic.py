"""Harville (1973) および Stern (1990) ガンマ減衰条件付き確率モデルによる連勝式馬券評価エンジン。

単勝推定勝率ベクトルと2・3着減衰係数 (stern_gamma) から複勝・馬単・馬連・ワイド・三連複・三連単の
理論的中確率および単勝市場オッズ由来の合成期待値（Estimated EV）を高速テンソル演算で導出し、
複数買い目購入時の合成オッズと JRA 100円単位の均等払戻（ダッチング）資金配分を計算する。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np

from keiba_ai.schemas import (
    DutchingPlan,
    ExoticTicketCandidate,
    HorseEntry,
    HybridPipelineResult,
    PortfolioTicketItem,
    RunningStyle,
    ScoredHorse,
    TicketPortfolioSheet,
)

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


_PACE_STYLE_LOADING: dict[RunningStyle, float] = {
    RunningStyle.ESCAPE: -0.35,
    RunningStyle.LEAD: -0.18,
    RunningStyle.STALK: 0.15,
    RunningStyle.CLOSER: 0.32,
}


def _infer_structural_pace_drift(
    entries: list[HorseEntry] | None,
    intraday_style_bias: float = 0.0,
) -> float:
    """先行馬比率と当日脚質バイアスから展開ペースの期待ドリフトを算出する。"""
    drift = 0.30 * min(max(intraday_style_bias, -1.0), 1.0)
    if entries:
        front_cnt = sum(
            1 for e in entries if e.running_style in (RunningStyle.ESCAPE, RunningStyle.LEAD)
        )
        front_ratio = front_cnt / max(len(entries), 1)
        # 基準先行比率 0.28 からの乖離をドリフトへ変換
        drift += min(max((front_ratio - 0.28) * 1.15, -0.35), 0.35)
    return min(max(drift, -0.50), 0.50)


def compute_monte_carlo_exotic_tables(
    probs: dict[int, float],
    entries: list[HorseEntry] | None = None,
    stern_gamma: float = 0.78,
    n_sims: int = 5_000,
    pace_sigma: float = 0.42,
    pace_drift: float | None = None,
    intraday_style_bias: float = 0.0,
    seed: int = 42,
) -> RaceExoticTables:
    """展開ペース潜在ショックを用いたモンテカルロ模擬レースにより相関付き連勝式テンソルを算出する。

    ハイペース崩壊時に差し・追込勢が『セットで台頭』する正の共分散や、
    スロー前残り時の先行ワンツー相関を捕捉し、ヒモ荒れ連勝式の過小評価を補正する。
    """
    if len(probs) < 2 or n_sims < 100:
        return compute_race_exotic_tables(probs, stern_gamma=stern_gamma)

    horse_nums = sorted(probs.keys())
    n = len(horse_nums)
    index_map = {num: idx for idx, num in enumerate(horse_nums)}
    raw_p = np.array([max(probs[num], 1e-9) for num in horse_nums], dtype=np.float64)
    p1 = raw_p / np.sum(raw_p)

    lam = np.zeros(n, dtype=np.float64)
    if entries:
        entry_by_num = {e.horse_number: e for e in entries}
        for idx, num in enumerate(horse_nums):
            ent = entry_by_num.get(num)
            if ent is not None:
                base_l = _PACE_STYLE_LOADING.get(ent.running_style, 0.0)
                apt_l = 0.02 * (ent.high_pace_aptitude - ent.slow_pace_aptitude)
                lam[idx] = min(max(base_l + apt_l, -0.65), 0.65)
        lam = lam - float(np.sum(p1 * lam))

    eff_drift = (
        _infer_structural_pace_drift(entries, intraday_style_bias=intraday_style_bias)
        if pace_drift is None
        else min(max(pace_drift, -0.60), 0.60)
    )
    rng = np.random.default_rng(seed)
    pace_shock = eff_drift + rng.standard_normal((n_sims, 1)) * pace_sigma
    log_p = np.log(p1)
    var_comp = 0.5 * ((pace_sigma * lam) ** 2)

    u1 = (log_p - var_comp)[None, :] + pace_shock * lam[None, :] + rng.gumbel(size=(n_sims, n))
    first_idx = np.argmax(u1, axis=1)

    u23 = (stern_gamma * log_p)[None, :] + pace_shock * lam[None, :] + rng.gumbel(size=(n_sims, n))
    sim_rows = np.arange(n_sims)
    u23[sim_rows, first_idx] = -1e9

    second_idx = np.argmax(u23, axis=1)
    win_counts = np.bincount(first_idx, minlength=n).astype(np.float64)
    exacta = np.zeros((n, n), dtype=np.float64)
    np.add.at(exacta, (first_idx, second_idx), 1.0)
    exacta /= float(n_sims)
    quinella = exacta + exacta.T

    wide = np.zeros((n, n), dtype=np.float64)
    trifecta = np.zeros((n, n, n), dtype=np.float64)
    trio = np.zeros((n, n, n), dtype=np.float64)

    if n >= 3:
        u23[sim_rows, second_idx] = -1e9
        third_idx = np.argmax(u23, axis=1)
        np.add.at(trifecta, (first_idx, second_idx, third_idx), 1.0)
        trifecta /= float(n_sims)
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

    win_vec = win_counts / float(n_sims)
    if n >= 8:
        place = win_vec + np.sum(exacta, axis=0) + np.sum(trifecta, axis=(0, 1))
    elif n >= 5:
        place = win_vec + np.sum(exacta, axis=0)
    else:
        place = win_vec.copy()

    return RaceExoticTables(
        horse_numbers=horse_nums,
        index_map=index_map,
        win=win_vec,
        place=np.clip(place, 0.0, 1.0),
        exacta=exacta,
        quinella=quinella,
        wide=wide,
        trifecta=trifecta,
        trio=trio,
    )


def compute_blended_exotic_tables(
    probs: dict[int, float],
    entries: list[HorseEntry] | None = None,
    stern_gamma: float = 0.78,
    mc_weight: float = 0.55,
    intraday_style_bias: float = 0.0,
    n_sims: int = 5_000,
) -> RaceExoticTables:
    """Stern テンソルと展開モンテカルロテンソルを統合し周辺精度と展開共分散を両立する。"""
    stern_tbl = compute_race_exotic_tables(probs, stern_gamma=stern_gamma)
    if not entries or len(probs) < 3 or mc_weight <= 0.0:
        return stern_tbl
    mc_tbl = compute_monte_carlo_exotic_tables(
        probs=probs,
        entries=entries,
        stern_gamma=stern_gamma,
        n_sims=n_sims,
        intraday_style_bias=intraday_style_bias,
    )
    w = min(max(mc_weight, 0.0), 1.0)
    return RaceExoticTables(
        horse_numbers=stern_tbl.horse_numbers,
        index_map=stern_tbl.index_map,
        win=(1.0 - w) * stern_tbl.win + w * mc_tbl.win,
        place=np.clip((1.0 - w) * stern_tbl.place + w * mc_tbl.place, 0.0, 1.0),
        exacta=(1.0 - w) * stern_tbl.exacta + w * mc_tbl.exacta,
        quinella=(1.0 - w) * stern_tbl.quinella + w * mc_tbl.quinella,
        wide=(1.0 - w) * stern_tbl.wide + w * mc_tbl.wide,
        trifecta=(1.0 - w) * stern_tbl.trifecta + w * mc_tbl.trifecta,
        trio=(1.0 - w) * stern_tbl.trio + w * mc_tbl.trio,
    )


def compute_race_entropy(scored_horses: list[ScoredHorse]) -> float:
    """勝率分布の正規化シャノン・エントロピー (0.0=完全1強 〜 1.0=完全均等混戦) を算出する。"""
    if len(scored_horses) <= 1:
        return 0.0
    raw = [max(h.win_prob, 1e-9) for h in scored_horses]
    total = sum(raw)
    probs = [p / total for p in raw]
    entropy = -sum(p * math.log(p) for p in probs)
    norm_ent = entropy / math.log(len(probs))
    return round(min(max(norm_ent, 0.0), 1.0), 4)


def classify_race_structure(
    scored_horses: list[ScoredHorse],
) -> tuple[float, str, str]:
    """勝率エントロピーと市場乖離から (混戦度, 構造コード, フォーメーション名) を判定する。"""
    if not scored_horses:
        return 0.0, "standard_balanced", "標準期待値ポートフォリオ"
    entropy = compute_race_entropy(scored_horses)
    top_horse = max(scored_horses, key=lambda h: h.win_prob)
    sleepers = [
        h
        for h in sorted(scored_horses, key=lambda x: (-x.rank_divergence, x.pure_rank))
        if h.rank_divergence >= 2 and h.pure_rank <= 4 and h.odds <= 50.0
    ]
    if top_horse.win_prob >= 0.28 and entropy <= 0.86 and top_horse.rank_divergence >= -1:
        return entropy, "axis_dominant", "1強・軸固定流しフォーメーション"
    if sleepers and (entropy >= 0.80 or sleepers[0].rank_divergence >= 3):
        return entropy, "sleeper_value", "穴妙味馬・複勝&ワイド狙撃フォーメーション"
    if entropy >= 0.90 and top_horse.win_prob < 0.22:
        return entropy, "wide_open", "大混戦・ワイド&馬連ボックス防衛フォーメーション"
    return entropy, "standard_balanced", "標準期待値バランス・フォーメーション"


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
    mispricing = round(mkt_odds / max(est_mkt_odds, 1.01), 3) if mkt_odds is not None else None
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
        mispricing_ratio=mispricing,
    )


def generate_top_exotic_candidates(
    scored_horses: list[ScoredHorse],
    min_expected_value: float = 1.05,
    top_k_per_type: int = 3,
    market_odds_map: dict[str, float] | None = None,
    stern_gamma: float = 1.0,
    entries: list[HorseEntry] | None = None,
    enable_pace_correlated: bool = True,
    intraday_style_bias: float = 0.0,
) -> list[ExoticTicketCandidate]:
    """馬連・ワイド・三連複の理論確率上位組み合わせ・推定市場オッズ・必要最低オッズを生成する。"""
    if len(scored_horses) < 2:
        return []

    model_probs = _normalized_prob_map(scored_horses)
    mkt_probs = _market_implied_prob_map(scored_horses)
    mc_w = 0.55 if enable_pace_correlated else 0.0
    model_tbl = compute_blended_exotic_tables(
        model_probs,
        entries=entries,
        stern_gamma=stern_gamma,
        mc_weight=mc_w,
        intraday_style_bias=intraday_style_bias,
    )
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

    # 登録済み連勝式実オッズのうち、確率上位K件外のプラスEV（券種間歪み）候補を追加拾い上げ
    if market_odds_map:
        existing_keys = {
            f"{c.bet_type}:{format_combination_key(c.bet_type, c.horse_numbers)}" for c in results
        }
        horse_map = {h.horse_number: h for h in scored_horses}
        for full_key, real_o in market_odds_map.items():
            if full_key in existing_keys or ":" not in full_key:
                continue
            bt, combo_str = full_key.split(":", 1)
            if bt == "単勝":
                continue
            parts = [int(x) for x in combo_str.split("-") if x.isdigit()]
            m = _lookup_ticket_metrics(bt, parts, horse_map, model_tbl, mkt_tbl, market_odds_map)
            if m is None:
                continue
            p_hit, _, _ = m
            mkt_m = _lookup_ticket_metrics(bt, parts, horse_map, mkt_tbl, mkt_tbl, None)
            p_mkt = mkt_m[0] if mkt_m is not None else max(p_hit, 1e-6)
            if p_hit * real_o >= min_expected_value:
                results.append(
                    _build_candidate(bt, parts, p_hit, p_mkt, min_expected_value, market_odds_map)
                )
                existing_keys.add(full_key)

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


def _lookup_ticket_metrics(
    bet_type: str,
    horse_numbers: list[int],
    horse_map: dict[int, ScoredHorse],
    model_tbl: RaceExoticTables,
    mkt_tbl: RaceExoticTables,
    market_odds_map: dict[str, float] | None = None,
) -> tuple[float, float, str] | None:
    """指定された券種・馬番組み合わせの (理論的中確率, 適用オッズ, オッズ種別) を返す。"""
    idx_of = model_tbl.index_map
    if any(n not in idx_of for n in horse_numbers):
        return None

    combo_key = format_combination_key(bet_type, horse_numbers)
    real_o = market_odds_map.get(f"{bet_type}:{combo_key}") if market_odds_map else None

    if bet_type == "単勝" and len(horse_numbers) == 1:
        h = horse_map[horse_numbers[0]]
        o_val = real_o if real_o is not None else max(h.odds, 1.01)
        return float(model_tbl.win[idx_of[h.horse_number]]), o_val, "win_real"

    if bet_type == "複勝" and len(horse_numbers) == 1:
        i = idx_of[horse_numbers[0]]
        p_mod = float(model_tbl.place[i])
        p_mkt = float(mkt_tbl.place[i])
        if real_o is not None:
            return p_mod, real_o, "real"
        return p_mod, estimate_synthetic_market_odds("複勝", p_mkt), "estimated"

    if len(horse_numbers) == 2 and len(set(horse_numbers)) == 2:
        i, j = idx_of[horse_numbers[0]], idx_of[horse_numbers[1]]
        if bet_type == "馬連":
            p_mod = float(model_tbl.quinella[i, j])
            p_mkt = float(mkt_tbl.quinella[i, j])
            if real_o is not None:
                return p_mod, real_o, "real"
            return p_mod, estimate_synthetic_market_odds("馬連", p_mkt), "estimated"
        if bet_type == "ワイド":
            p_mod = float(model_tbl.wide[i, j])
            p_mkt = float(mkt_tbl.wide[i, j])
            if real_o is not None:
                return p_mod, real_o, "real"
            return p_mod, estimate_synthetic_market_odds("ワイド", p_mkt), "estimated"
        if bet_type == "馬単":
            p_mod = float(model_tbl.exacta[i, j])
            p_mkt = float(mkt_tbl.exacta[i, j])
            if real_o is not None:
                return p_mod, real_o, "real"
            return p_mod, estimate_synthetic_market_odds("馬単", p_mkt), "estimated"

    if len(horse_numbers) == 3 and len(set(horse_numbers)) == 3:
        i, j, k = idx_of[horse_numbers[0]], idx_of[horse_numbers[1]], idx_of[horse_numbers[2]]
        if bet_type == "三連複":
            p_mod = float(model_tbl.trio[i, j, k])
            p_mkt = float(mkt_tbl.trio[i, j, k])
            if real_o is not None:
                return p_mod, real_o, "real"
            return p_mod, estimate_synthetic_market_odds("三連複", p_mkt), "estimated"
        if bet_type == "三連単":
            p_mod = float(model_tbl.trifecta[i, j, k])
            p_mkt = float(mkt_tbl.trifecta[i, j, k])
            if real_o is not None:
                return p_mod, real_o, "real"
            return p_mod, estimate_synthetic_market_odds("三連単", p_mkt), "estimated"

    return None


def _build_structure_specific_candidates(
    structure: str,
    scored: list[ScoredHorse],
    horse_map: dict[int, ScoredHorse],
    model_tbl: RaceExoticTables,
    mkt_tbl: RaceExoticTables,
    market_odds_map: dict[str, float] | None = None,
) -> list[tuple[str, list[int], float, float, float, str, str]]:
    """レース構造（1強軸 / 穴妙味 / 大混戦）に特化したフォーメーション買い目候補を生成する。"""
    by_prob = sorted(scored, key=lambda h: (-h.win_prob, h.pure_rank))
    by_pure = sorted(scored, key=lambda h: (h.pure_rank, -h.win_prob))
    pool: list[tuple[str, list[int], float, float, float, str, str]] = []

    def _add(bt: str, nums: list[int], label: str) -> None:
        m = _lookup_ticket_metrics(bt, nums, horse_map, model_tbl, mkt_tbl, market_odds_map)
        if m is None:
            return
        p_hit, est_o, o_src = m
        if est_o <= 150.0 and p_hit >= 0.012:
            pool.append((bt, nums, p_hit, max(est_o, 1.05), p_hit * est_o, label, o_src))

    if structure == "axis_dominant" and len(by_prob) >= 2:
        axis = by_prob[0]
        partners = [h for h in by_pure if h.horse_number != axis.horse_number][:3]
        if axis.odds >= 1.5:
            _add("単勝", [axis.horse_number], f"1強不動軸 {axis.horse_name} 単勝")
        for pt in partners:
            _add("馬単", [axis.horse_number, pt.horse_number], f"1強1着固定→{pt.horse_name}")
            _add("馬連", [axis.horse_number, pt.horse_number], f"1強軸流し({pt.horse_name})")
        if len(partners) >= 2:
            _add(
                "三連複",
                [axis.horse_number, partners[0].horse_number, partners[1].horse_number],
                "1強軸・純粋ML上位本線三連複",
            )

    elif structure == "sleeper_value":
        sleepers = [
            h
            for h in sorted(scored, key=lambda x: (-x.rank_divergence, x.pure_rank))
            if h.rank_divergence >= 2 and h.pure_rank <= 4 and h.odds <= 50.0
        ]
        if sleepers:
            sl = sleepers[0]
            anchors = [h for h in by_prob if h.horse_number != sl.horse_number][:3]
            _add(
                "複勝",
                [sl.horse_number],
                f"穴妙味+{sl.rank_divergence} ({sl.horse_name}) 複勝押さえ",
            )
            if sl.odds <= 35.0:
                _add("単勝", [sl.horse_number], f"穴妙味+{sl.rank_divergence} 単勝一撃")
            for anc in anchors[:2]:
                _add(
                    "ワイド",
                    [sl.horse_number, anc.horse_number],
                    f"穴妙味×実力上位({anc.horse_name}) ワイド本線",
                )
                _add(
                    "馬連",
                    [sl.horse_number, anc.horse_number],
                    f"穴妙味×実力上位({anc.horse_name}) 馬連ボーナス",
                )

    elif structure == "wide_open" and len(by_pure) >= 3:
        box_horses = by_pure[:4]
        for h1, h2 in combinations(box_horses[:3], 2):
            _add("ワイド", [h1.horse_number, h2.horse_number], "混戦・純粋ML上位ワイドBOX")
            _add("馬連", [h1.horse_number, h2.horse_number], "混戦・純粋ML上位馬連BOX")
        _add(
            "三連複",
            [box_horses[0].horse_number, box_horses[1].horse_number, box_horses[2].horse_number],
            "混戦・純粋MLトップ3三連複",
        )

    pool.sort(key=lambda x: x[4], reverse=True)
    return pool


def build_ticket_portfolio_sheet(
    pipeline_result: HybridPipelineResult,
    total_budget: int = 5_000,
    mode: str = "formation",
    min_expected_value: float = 1.05,
    max_tickets: int = 5,
    stern_gamma: float = 0.78,
    entries: list[HorseEntry] | None = None,
    market_odds_map: dict[str, float] | None = None,
) -> TicketPortfolioSheet:
    """推論結果・混戦度エントロピー・総予算から JRA 100円単位の馬券購入シートを構築する。"""
    if total_budget < 100:
        raise ValueError("総予算は100円以上で指定してください。")
    resolved_mode = mode if mode in ("formation", "kelly", "dutching", "gemini") else "formation"
    total_units = total_budget // 100
    scored = pipeline_result.scored_horses
    entropy, race_structure, formation_label = classify_race_structure(scored)
    if not scored:
        return TicketPortfolioSheet(
            race_id=pipeline_result.race_id,
            race_name=pipeline_result.race_name,
            mode=resolved_mode,
            ev_gate_passed=False,
            total_budget=total_budget,
            allocated_total=0,
            synthetic_odds=0.0,
            expected_return_yen=0,
            expected_roi_pct=0.0,
            race_entropy=entropy,
            race_structure=race_structure,
            formation_label=formation_label,
            items=[],
        )

    horse_map = {h.horse_number: h for h in scored}
    model_probs = _normalized_prob_map(scored)
    mkt_probs = _market_implied_prob_map(scored)
    model_tbl = compute_blended_exotic_tables(
        model_probs,
        entries=entries,
        stern_gamma=stern_gamma,
    )
    mkt_tbl = compute_race_exotic_tables(mkt_probs, stern_gamma=stern_gamma)

    raw_candidates: list[tuple[str, list[int], float, float, float, str, float, str]] = []

    if (
        resolved_mode == "gemini"
        and pipeline_result.strategy is not None
        and pipeline_result.strategy.tickets
    ):
        for t in pipeline_result.strategy.tickets:
            metrics = _lookup_ticket_metrics(
                t.bet_type, t.horse_numbers, horse_map, model_tbl, mkt_tbl, market_odds_map
            )
            if metrics is None:
                continue
            p_hit, est_odds, o_src = metrics
            raw_candidates.append(
                (
                    t.bet_type,
                    list(t.horse_numbers),
                    p_hit,
                    est_odds,
                    p_hit * est_odds,
                    t.rationale,
                    float(t.allocation_pct),
                    o_src,
                )
            )

    if not raw_candidates and resolved_mode == "formation":
        struct_pool = _build_structure_specific_candidates(
            structure=race_structure,
            scored=scored,
            horse_map=horse_map,
            model_tbl=model_tbl,
            mkt_tbl=mkt_tbl,
            market_odds_map=market_odds_map,
        )
        passing_st = [q for q in struct_pool if q[4] >= min_expected_value]
        if passing_st:
            for bt, nums, p_hit, est_o, est_ev, note, o_src in passing_st:
                raw_candidates.append((bt, nums, p_hit, est_o, est_ev, note, 0.0, o_src))

    if not raw_candidates:
        if resolved_mode == "gemini":
            resolved_mode = "kelly"
        # 定量 Playable 単勝 + Stern/MonteCarlo 連勝式候補を統合収集
        all_quant: list[tuple[str, list[int], float, float, float, str, str]] = []
        for h in scored:
            if h.odds <= 40.0 and h.win_prob >= 0.04:
                p_w = float(model_tbl.win[model_tbl.index_map[h.horse_number]])
                ev_w = p_w * max(h.odds, 1.01)
                all_quant.append(
                    (
                        "単勝",
                        [h.horse_number],
                        p_w,
                        max(h.odds, 1.01),
                        ev_w,
                        f"{h.horse_name} 単勝EV {ev_w:.2f}",
                        "win_real",
                    )
                )
        for c in pipeline_result.top_exotic_candidates:
            ckey = f"{c.bet_type}:{format_combination_key(c.bet_type, c.horse_numbers)}"
            override_o = market_odds_map.get(ckey) if market_odds_map else None
            real_o = override_o if override_o is not None else c.market_odds
            o_src = "real" if real_o is not None else "estimated"
            est_o = real_o or c.estimated_market_odds or c.min_profitable_odds
            est_ev = (
                (c.hit_prob * real_o)
                if real_o is not None
                else (c.expected_value or c.estimated_ev or (c.hit_prob * est_o))
            )
            if est_o <= 120.0 and c.hit_prob >= 0.015:
                tag = "実オッズ" if o_src == "real" else "推定"
                all_quant.append(
                    (
                        c.bet_type,
                        list(c.horse_numbers),
                        c.hit_prob,
                        max(est_o, 1.05),
                        est_ev,
                        f"的中率 {c.hit_prob * 100:.1f}% / {tag}EV {est_ev:.2f}",
                        o_src,
                    )
                )

        all_quant.sort(key=lambda x: x[4], reverse=True)
        passing = [q for q in all_quant if q[4] >= min_expected_value]
        ev_gate_passed = len(passing) > 0
        chosen = passing if ev_gate_passed else all_quant[: min(3, len(all_quant))]
        for bt, nums, p_hit, est_o, est_ev, note, o_src in chosen:
            raw_candidates.append((bt, nums, p_hit, est_o, est_ev, note, 0.0, o_src))
    else:
        ev_gate_passed = any(c[4] >= min_expected_value for c in raw_candidates)

    cap = max(1, min(max_tickets, total_units, len(raw_candidates)))
    selected = raw_candidates[:cap]
    if not selected:
        return TicketPortfolioSheet(
            race_id=pipeline_result.race_id,
            race_name=pipeline_result.race_name,
            mode=resolved_mode,
            ev_gate_passed=False,
            total_budget=total_budget,
            allocated_total=0,
            synthetic_odds=0.0,
            expected_return_yen=0,
            expected_roi_pct=0.0,
            items=[],
        )

    weights: list[float] = []
    for _bt, _nums, _p_hit, est_o, est_ev, _note, gem_pct, _o_src in selected:
        if resolved_mode == "gemini" and gem_pct > 0:
            weights.append(gem_pct)
        elif resolved_mode == "dutching":
            weights.append(1.0 / max(est_o, 1.01))
        else:
            # フラクショナル・ケリー成長率比例ウェイト (EV - 1) / (Odds - 1)
            edge = max(est_ev - 1.0, 0.02)
            weights.append(edge / max(est_o - 1.0, 0.1))

    w_sum = sum(weights) or 1.0
    norm_w = [w / w_sum for w in weights]

    # 各買い目に最低1単位（100円）を保証し、残余単位を最大剰余法（Hamilton法）で厳密配分
    rem_units = max(0, total_units - len(selected))
    exact_extras = [w * rem_units for w in norm_w]
    floor_extras = [int(x) for x in exact_extras]
    leftover = rem_units - sum(floor_extras)
    order_by_frac = sorted(
        range(len(selected)),
        key=lambda i: (exact_extras[i] - floor_extras[i], norm_w[i]),
        reverse=True,
    )
    for idx in order_by_frac[:leftover]:
        floor_extras[idx] += 1

    unit_allocs = [1 + extra for extra in floor_extras]
    items: list[PortfolioTicketItem] = []
    inv_odds_sum = 0.0
    exp_return_float = 0.0

    for (bt, nums, p_hit, est_o, est_ev, note, _gem_pct, o_src), units in zip(
        selected, unit_allocs, strict=True
    ):
        stake_yen = units * 100
        payout_yen = max(100, int(round(units * est_o * 100)))
        inv_odds_sum += 1.0 / max(est_o, 1.01)
        exp_return_float += stake_yen * est_ev
        items.append(
            PortfolioTicketItem(
                bet_type=bt,
                combination=format_combination_key(bt, nums),
                horse_numbers=nums,
                hit_prob=round(min(max(p_hit, 0.0), 1.0), 4),
                estimated_odds=round(max(est_o, 1.01), 2),
                estimated_ev=round(max(est_ev, 0.0), 3),
                stake_yen=stake_yen,
                expected_payout_yen=payout_yen,
                odds_source=o_src,
                rationale=note,
            )
        )

    allocated_total = sum(it.stake_yen for it in items)
    syn_odds = (1.0 / inv_odds_sum) if inv_odds_sum > 0 else 0.0
    exp_return_yen = int(round(exp_return_float))
    exp_roi = (exp_return_float / allocated_total * 100.0) if allocated_total > 0 else 0.0

    return TicketPortfolioSheet(
        race_id=pipeline_result.race_id,
        race_name=pipeline_result.race_name,
        mode=resolved_mode,
        ev_gate_passed=ev_gate_passed,
        total_budget=total_budget,
        allocated_total=allocated_total,
        synthetic_odds=round(syn_odds, 3),
        expected_return_yen=exp_return_yen,
        expected_roi_pct=round(exp_roi, 2),
        race_entropy=entropy,
        race_structure=race_structure,
        formation_label=formation_label,
        items=items,
    )
