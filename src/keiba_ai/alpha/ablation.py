"""市場ハック施策群の単体有効性・Leave-One-Out寄与度を比較検証し不要施策の廃止判定を支援する基盤。"""

from __future__ import annotations

from typing import TYPE_CHECKING

from keiba_ai.alpha.engine import build_in_memory_intraday_index
from keiba_ai.backtest.simulator import (
    DEFAULT_EXOTIC_BET_TYPES,
    BetSizingStrategy,
    run_backtest,
    run_exotic_backtest,
)
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.schemas import (
    AblationStudyReport,
    AblationVariantMetrics,
    AlphaHackConfig,
    HorseEntry,
    ScoreMode,
)

if TYPE_CHECKING:
    from keiba_ai.data.repository import RaceDataRepository

_SINGLE_MODULE_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "intraday_bias",
        "enable_intraday_track_bias",
        "① 当日リアルタイム馬場バイアス補正",
    ),
    (
        "crowd_shield",
        "enable_crowd_ai_shield",
        "② 大衆AIプロキシ逆張り・過剰人気トラップ除去",
    ),
    (
        "trouble_notes",
        "enable_trouble_notes_alpha",
        "③ 前走制裁・不利備考＆馬具条件触媒補正",
    ),
    (
        "odds_momentum",
        "enable_odds_momentum_guard",
        "④ 時系列スマートマネー＆直前AIオッズ縮小防衛",
    ),
    (
        "pace_exotics",
        "enable_pace_correlated_exotics",
        "⑤ 先行圧・馬場適応型 展開相関モンテカルロ連勝式",
    ),
    (
        "selectivity_gate",
        "enable_market_selectivity_gate",
        "⑥ 超効率市場見送り＆非効率カオス優位選別ゲート",
    ),
)


def run_ablation_study(
    completed_races: dict[str, list[HorseEntry]],
    payout_lookup: dict[str, dict[tuple[str, str], int]] | None,
    predictor: QuantitativePredictor,
    min_expected_value: float = 1.05,
    strategy: BetSizingStrategy = "flat",
    flat_stake: int = 1_000,
    score_mode: ScoreMode = "benter",
    bet_types: tuple[str, ...] | list[str] = DEFAULT_EXOTIC_BET_TYPES,
    max_alpha_logit_delta: float = 0.22,
    include_leave_one_out: bool = True,
    repository: RaceDataRepository | None = None,
) -> AblationStudyReport:
    """ベースライン(全OFF)・各施策単体ON・全施策ON・Leave-One-Outを一括比較し廃止候補を自動判定する。"""
    eff_payouts = payout_lookup or {}
    has_payouts = any(rid in eff_payouts for rid in completed_races)
    intraday_index = build_in_memory_intraday_index(completed_races)

    configs_to_test: list[tuple[str, str, AlphaHackConfig]] = [
        (
            "baseline_off",
            "ベースライン（市場ハック全施策 OFF）",
            AlphaHackConfig.all_disabled(max_delta=max_alpha_logit_delta),
        )
    ]

    for mod_key, field_name, desc in _SINGLE_MODULE_SPECS:
        single_cfg = AlphaHackConfig.all_disabled(max_delta=max_alpha_logit_delta).model_copy(
            update={field_name: True}
        )
        configs_to_test.append((f"only_{mod_key}", f"単体ON: {desc}", single_cfg))

    all_on_cfg = AlphaHackConfig.all_enabled(max_delta=max_alpha_logit_delta)
    configs_to_test.append(("all_enabled", "全市場ハック施策 ON（統合構成）", all_on_cfg))

    if include_leave_one_out:
        for mod_key, field_name, desc in _SINGLE_MODULE_SPECS:
            loo_cfg = all_on_cfg.model_copy(update={field_name: False})
            configs_to_test.append(
                (f"without_{mod_key}", f"除外検証(LOO): {desc} のみOFF", loo_cfg)
            )

    raw_metrics: list[AblationVariantMetrics] = []
    payout_matched = 0

    for var_name, var_desc, cfg in configs_to_test:
        win_rep = run_backtest(
            completed_races=completed_races,
            predictor=predictor,
            min_expected_value=min_expected_value,
            strategy=strategy,
            flat_stake=flat_stake,
            score_mode=score_mode,
            alpha_config=cfg,
            repository=repository,
            intraday_index=intraday_index,
        )
        ex_races = 0
        ex_bets = 0
        ex_hit = 0.0
        ex_roi = 0.0
        ex_net = 0
        if has_payouts:
            ex_rep = run_exotic_backtest(
                completed_races=completed_races,
                payout_lookup=eff_payouts,
                predictor=predictor,
                bet_types=bet_types,
                min_expected_value=min_expected_value,
                strategy=strategy,
                flat_stake=flat_stake,
                score_mode=score_mode,
                alpha_config=cfg,
                repository=repository,
                intraday_index=intraday_index,
            )
            payout_matched = ex_rep.payout_matched_races
            ex_races = ex_rep.bet_races
            ex_bets = ex_rep.total_bets
            ex_hit = ex_rep.hit_rate
            ex_roi = ex_rep.roi_pct
            ex_net = ex_rep.net_profit

        raw_metrics.append(
            AblationVariantMetrics(
                variant_name=var_name,
                description=var_desc,
                enabled_modules=list(cfg.enabled_module_names()),
                win_bet_races=win_rep.bet_races,
                win_bets=win_rep.total_bets,
                win_hit_rate=win_rep.hit_rate,
                win_roi_pct=win_rep.roi_pct,
                win_net_profit=win_rep.net_profit,
                win_max_drawdown=win_rep.max_drawdown,
                exotic_bet_races=ex_races,
                exotic_bets=ex_bets,
                exotic_hit_rate=ex_hit,
                exotic_roi_pct=ex_roi,
                exotic_net_profit=ex_net,
            )
        )

    base_m = raw_metrics[0]
    variants: list[AblationVariantMetrics] = [
        m.model_copy(
            update={
                "win_roi_delta_pct": round(m.win_roi_pct - base_m.win_roi_pct, 2),
                "exotic_roi_delta_pct": round(m.exotic_roi_pct - base_m.exotic_roi_pct, 2),
            }
        )
        for m in raw_metrics
    ]
    by_name = {m.variant_name: m for m in variants}
    all_m = by_name["all_enabled"]

    keep_mods: list[str] = []
    disable_mods: list[str] = []
    for mod_key, _field, _desc in _SINGLE_MODULE_SPECS:
        only_m = by_name[f"only_{mod_key}"]
        without_m = by_name.get(f"without_{mod_key}")
        # 複合馬券払戻がある場合は複合ROI（pace_exotics含む全体評価）と単勝ROIの双方で寄与判定
        single_gain = (
            only_m.exotic_roi_delta_pct
            if (has_payouts and mod_key == "pace_exotics")
            else max(
                only_m.win_roi_delta_pct, only_m.exotic_roi_delta_pct if has_payouts else -999.0
            )
        )
        loo_gain = 0.0
        if without_m is not None:
            win_loo = all_m.win_roi_pct - without_m.win_roi_pct
            ex_loo = (all_m.exotic_roi_pct - without_m.exotic_roi_pct) if has_payouts else win_loo
            loo_gain = (
                ex_loo if (has_payouts and mod_key == "pace_exotics") else max(win_loo, ex_loo)
            )

        if single_gain < -0.10 and loo_gain <= 0.0:
            disable_mods.append(mod_key)
        elif single_gain > 0.0 or loo_gain > 0.0:
            keep_mods.append(mod_key)

    if disable_mods:
        dis_csv = ",".join(disable_mods)
        summary = (
            f"検証結果: マイナス寄与が確認された施策 [{dis_csv}] は "
            f"`--disable-alpha {dis_csv}` または .env での false 設定による廃止を推奨します。"
        )
    elif keep_mods:
        summary = (
            f"検証結果: 有効寄与が確認された施策 [{','.join(keep_mods)}] の継続運用を推奨します。"
        )
    else:
        summary = "検証結果: 現データセットではベースラインと同等（サンプル蓄積後に再検証を推奨）。"

    return AblationStudyReport(
        score_mode=score_mode,
        evaluated_races=len(completed_races),
        payout_matched_races=payout_matched,
        min_expected_value=min_expected_value,
        variants=variants,
        recommended_keep_modules=keep_mods,
        recommended_disable_modules=disable_mods,
        recommendation_summary=summary,
    )
