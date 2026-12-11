"""複数期間 Expanding-Window ウォークフォワード時系列バックテストエンジン。

単一検証期間の偶然性に依存しない統計的安定性を検証するため、時系列昇順の確定レース群を
段階的に拡大する学習ウィンドウ [0 .. s_k) と非重複の未知テスト期間 [s_k .. e_k) に分割し、
各 Fold ごとにアンサンブル再学習・3段階最尤較正・単勝および5券種複合バックテストを実行する。
"""

from __future__ import annotations

from keiba_ai.backtest.simulator import (
    DEFAULT_EXOTIC_BET_TYPES,
    BetSizingStrategy,
    run_backtest,
    run_exotic_backtest,
)
from keiba_ai.ml.trainer import train_ensemble_predictor_from_races
from keiba_ai.schemas import HorseEntry, WalkForwardFoldResult, WalkForwardReport


def run_walk_forward_backtest(
    completed_races: dict[str, list[HorseEntry]],
    payout_lookup: dict[str, dict[tuple[str, str], int]] | None = None,
    num_folds: int = 4,
    initial_train_ratio: float = 0.40,
    num_boost_round: int = 80,
    min_expected_value: float = 1.05,
    strategy: BetSizingStrategy = "kelly",
    bet_types: tuple[str, ...] | list[str] = DEFAULT_EXOTIC_BET_TYPES,
) -> WalkForwardReport:
    """Expanding-Window 方式で複数期間の未知データに対する予測精度・単勝/複合回収率を検証する。"""
    if num_folds < 2:
        raise ValueError("num_folds は 2 以上で指定してください。")
    if not (0.20 <= initial_train_ratio <= 0.85):
        raise ValueError("initial_train_ratio は 0.20 〜 0.85 の範囲で指定してください。")

    sorted_ids = sorted(completed_races.keys())
    n_total = len(sorted_ids)
    init_cut = max(2, int(round(n_total * initial_train_ratio)))
    remaining = n_total - init_cut
    if remaining < num_folds:
        raise ValueError(
            f"ウォークフォワードに必要なレース数が不足です (total={n_total}, folds={num_folds})"
        )

    resolved_payouts = payout_lookup or {}
    fold_results: list[WalkForwardFoldResult] = []

    single_staked_sum = 0
    single_return_sum = 0
    single_prof_folds = 0

    exotic_staked_sum = 0
    exotic_return_sum = 0
    exotic_prof_folds = 0

    weighted_logloss_num = 0.0
    weighted_top1_num = 0.0
    total_eval_races = 0

    for fold_idx in range(num_folds):
        s_idx = init_cut + (remaining * fold_idx) // num_folds
        e_idx = init_cut + (remaining * (fold_idx + 1)) // num_folds
        test_len = e_idx - s_idx
        if test_len <= 0:
            continue

        cumulative_slice = {rid: completed_races[rid] for rid in sorted_ids[:e_idx]}
        test_slice = {rid: completed_races[rid] for rid in sorted_ids[s_idx:e_idx]}
        fold_val_ratio = test_len / e_idx

        fold_predictor, _, fold_metrics = train_ensemble_predictor_from_races(
            completed_races=cumulative_slice,
            val_ratio=fold_val_ratio,
            num_boost_round=num_boost_round,
            model_out_path=None,
        )

        single_rep = run_backtest(
            completed_races=test_slice,
            predictor=fold_predictor,
            min_expected_value=min_expected_value,
            strategy=strategy,
        )
        exotic_rep = run_exotic_backtest(
            completed_races=test_slice,
            payout_lookup=resolved_payouts,
            predictor=fold_predictor,
            bet_types=bet_types,
            min_expected_value=min_expected_value,
            strategy=strategy,
        )

        single_staked_sum += single_rep.total_staked
        single_return_sum += single_rep.total_return
        if single_rep.net_profit >= 0:
            single_prof_folds += 1

        exotic_staked_sum += exotic_rep.total_staked
        exotic_return_sum += exotic_rep.total_return
        if exotic_rep.net_profit >= 0:
            exotic_prof_folds += 1

        total_eval_races += test_len
        weighted_logloss_num += fold_metrics.val_logloss * test_len
        weighted_top1_num += fold_metrics.val_top1_accuracy * test_len

        fold_results.append(
            WalkForwardFoldResult(
                fold_index=fold_idx + 1,
                train_races=s_idx,
                test_races=test_len,
                period_start_race_id=sorted_ids[s_idx],
                period_end_race_id=sorted_ids[e_idx - 1],
                val_logloss=fold_metrics.val_logloss,
                val_top1_accuracy=fold_metrics.val_top1_accuracy,
                single_bet_races=single_rep.bet_races,
                single_roi_pct=single_rep.roi_pct,
                single_net_profit=single_rep.net_profit,
                exotic_bet_races=exotic_rep.bet_races,
                exotic_roi_pct=exotic_rep.roi_pct,
                exotic_net_profit=exotic_rep.net_profit,
            )
        )

    mean_ll = (weighted_logloss_num / total_eval_races) if total_eval_races > 0 else 0.0
    mean_t1 = (weighted_top1_num / total_eval_races) if total_eval_races > 0 else 0.0
    single_roi = (single_return_sum / single_staked_sum * 100.0) if single_staked_sum > 0 else 0.0
    exotic_roi = (exotic_return_sum / exotic_staked_sum * 100.0) if exotic_staked_sum > 0 else 0.0

    return WalkForwardReport(
        strategy=strategy,
        num_folds=len(fold_results),
        initial_train_ratio=initial_train_ratio,
        min_expected_value=min_expected_value,
        total_available_races=n_total,
        total_evaluated_races=total_eval_races,
        mean_val_logloss=round(mean_ll, 4),
        mean_top1_accuracy=round(mean_t1, 4),
        single_total_staked=single_staked_sum,
        single_total_return=single_return_sum,
        single_net_profit=single_return_sum - single_staked_sum,
        single_overall_roi_pct=round(single_roi, 2),
        single_profitable_folds=single_prof_folds,
        exotic_total_staked=exotic_staked_sum,
        exotic_total_return=exotic_return_sum,
        exotic_net_profit=exotic_return_sum - exotic_staked_sum,
        exotic_overall_roi_pct=round(exotic_roi, 2),
        exotic_profitable_folds=exotic_prof_folds,
        folds=fold_results,
    )
