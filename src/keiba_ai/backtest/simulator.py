"""JRA 100円単位の馬券購入ルールに準拠した単勝期待値・ケリー基準バックテストシミュレーター。"""

from __future__ import annotations

from typing import Literal

from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.schemas import BacktestReport, HorseEntry

BetSizingStrategy = Literal["flat", "kelly"]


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
) -> BacktestReport:
    """確定済みレース群に対して単勝バリュー投資シミュレーションを実行する。"""
    if flat_stake < 100 or flat_stake % 100 != 0:
        raise ValueError("flat_stake は 100円単位の正の整数で指定してください。")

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
        scored = predictor.score_race(entries)

        candidates = [
            s
            for s in scored
            if s.expected_value >= min_expected_value
            and s.odds <= max_odds
            and s.win_prob >= min_win_prob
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
                    odds=candidate.odds,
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
