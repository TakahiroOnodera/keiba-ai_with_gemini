"""時系列分割を用いた LightGBM 二値分類 × LambdaMART ランキングアンサンブル学習パイプライン。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize, minimize_scalar

from keiba_ai.ml.predictor import (
    QuantitativePredictor,
    build_feature_matrix,
    compute_race_history_maturity,
    extract_ensemble_feature_importances,
    finish_position_to_relevance,
    softmax_probabilities,
    train_lightgbm_binary_model,
    train_lightgbm_lambdarank_model,
)
from keiba_ai.schemas import HorseEntry, ScoreMode, TrainingMetrics

_RELEVANCE_GAINS: tuple[float, ...] = (0.0, 1.0, 2.5, 5.0, 8.0, 14.0)


def _compute_binary_logloss(labels: np.ndarray, probs: np.ndarray) -> float:
    """二値分類の LogLoss を数値安定に計算する。"""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    loss = -(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped))
    return float(np.mean(loss))


def _compute_race_ndcg_at_3(entries: list[HorseEntry], scores: np.ndarray) -> float | None:
    """1レースにおける予測スコア順の NDCG@3 を算出する。"""
    gains = [_RELEVANCE_GAINS[finish_position_to_relevance(e.finish_position)] for e in entries]
    k = min(3, len(entries))
    ideal_sorted = sorted(gains, reverse=True)[:k]
    idcg = sum(g / math.log2(idx + 2) for idx, g in enumerate(ideal_sorted))
    if idcg <= 0.0:
        return None

    pred_order = np.argsort(-scores)[:k]
    dcg = sum(
        gains[int(pos_idx)] / math.log2(rank_idx + 2) for rank_idx, pos_idx in enumerate(pred_order)
    )
    return min(max(dcg / idcg, 0.0), 1.0)


def split_train_val_race_ids(
    completed_races: dict[str, list[HorseEntry]],
    val_ratio: float = 0.25,
) -> tuple[list[str], list[str]]:
    """確定済みレースIDを時系列昇順で学習用とホールドアウト検証用に分割する。"""
    sorted_race_ids = sorted(completed_races.keys())
    if len(sorted_race_ids) < 2:
        raise ValueError("学習と検証には最低2レース以上の確定結果データが必要です。")

    val_count = max(1, int(round(len(sorted_race_ids) * val_ratio)))
    val_count = min(val_count, len(sorted_race_ids) - 1)
    split_idx = len(sorted_race_ids) - val_count
    return sorted_race_ids[:split_idx], sorted_race_ids[split_idx:]


def select_validation_races(
    completed_races: dict[str, list[HorseEntry]],
    val_ratio: float = 0.25,
) -> dict[str, list[HorseEntry]]:
    """学習に使用していない未知（Out-of-Sample）の後半検証レース辞書のみを抽出する。"""
    _, val_ids = split_train_val_race_ids(completed_races, val_ratio=val_ratio)
    return {rid: completed_races[rid] for rid in val_ids}


def _fit_fundamental_ensemble(
    binary_booster: lgb.Booster,
    rank_booster: lgb.Booster,
    calib_races: list[list[HorseEntry]],
) -> tuple[float, float]:
    """純粋ML段階にて Plackett-Luce 上位3着順序尤度でアンサンブル重みを最尤推定する。"""
    if len(calib_races) < 10:
        return 0.55, 0.45

    eps = 1e-6
    samples: list[tuple[np.ndarray, np.ndarray, int, int, int]] = []
    for entries in calib_races:
        if len(entries) < 4:
            continue
        feats = build_feature_matrix(entries)
        raw_b = np.clip(np.asarray(binary_booster.predict(feats), dtype=np.float64), eps, 1.0 - eps)
        b_log = np.log(raw_b / np.sum(raw_b) + eps)
        raw_r = np.asarray(rank_booster.predict(feats), dtype=np.float64)
        r_z = (raw_r - np.mean(raw_r)) / (np.std(raw_r) + 1e-6)

        idx_by_pos: dict[int, int] = {}
        for idx, entry in enumerate(entries):
            if entry.finish_position in (1, 2, 3) and entry.finish_position not in idx_by_pos:
                idx_by_pos[entry.finish_position] = idx
        if len(idx_by_pos) == 3:
            samples.append((b_log, r_z, idx_by_pos[1], idx_by_pos[2], idx_by_pos[3]))

    if len(samples) < 10:
        return 0.55, 0.45

    def _plackett_luce_nll(params: np.ndarray) -> float:
        wb, wr = float(params[0]), float(params[1])
        nll = 0.0
        for b_log, r_z, i1, i2, i3 in samples:
            p = softmax_probabilities(wb * b_log + wr * r_z)
            p1 = float(p[i1])
            p2 = float(p[i2]) / max(1.0 - p1, 1e-12)
            p3 = float(p[i3]) / max(1.0 - p1 - float(p[i2]), 1e-12)
            nll -= float(np.log(max(p1, 1e-12)) + np.log(max(p2, 1e-12)) + np.log(max(p3, 1e-12)))
        return nll / len(samples)

    res = minimize(
        _plackett_luce_nll,
        x0=np.array([0.55, 0.45]),
        bounds=[(0.05, 2.50), (0.05, 2.50)],
        method="L-BFGS-B",
    )
    if res.success:
        return float(res.x[0]), float(res.x[1])
    return 0.55, 0.45


def _fit_benter_calibration(
    pure_predictor: QuantitativePredictor,
    calib_races: list[list[HorseEntry]],
    alpha_bounds: tuple[float, float] = (0.10, 1.25),
    beta_bounds: tuple[float, float] = (0.45, 1.20),
) -> tuple[float, float]:
    """較正分割上で温度較正済み純粋ML勝率と市場確率の Benter 係数 (alpha, beta) を最尤推定する。"""
    if len(calib_races) < 5:
        return 0.22, 0.92

    eps = 1e-6
    race_fund_logs: list[np.ndarray] = []
    race_mkt_logs: list[np.ndarray] = []
    race_winners: list[np.ndarray] = []

    for entries in calib_races:
        pure_p, _ = pure_predictor.score_pure_probs(entries)
        inv_o = np.array([1.0 / max(e.odds, 1.01) for e in entries], dtype=np.float64)
        mkt_p = inv_o / np.sum(inv_o)
        win_mask = np.array([1.0 if e.finish_position == 1 else 0.0 for e in entries])
        if np.sum(win_mask) > 0:
            race_fund_logs.append(np.log(pure_p + eps))
            race_mkt_logs.append(np.log(mkt_p + eps))
            race_winners.append(win_mask)

    if not race_winners:
        return 0.22, 0.92

    def _neg_log_likelihood(params: np.ndarray) -> float:
        alpha, beta = float(params[0]), float(params[1])
        nll = 0.0
        for f_log, m_log, w_mask in zip(race_fund_logs, race_mkt_logs, race_winners, strict=True):
            probs = softmax_probabilities(alpha * f_log + beta * m_log)
            nll -= float(np.sum(w_mask * np.log(probs + eps)))
        return nll / len(race_winners)

    res = minimize(
        _neg_log_likelihood,
        x0=np.array([0.28, 0.85]),
        bounds=[alpha_bounds, beta_bounds],
        method="L-BFGS-B",
    )
    if res.success:
        return float(res.x[0]), float(res.x[1])
    return 0.22, 0.92


def _fit_pure_logit_scale(
    pure_predictor: QuantitativePredictor,
    calib_races: list[list[HorseEntry]],
) -> float:
    """市場オッズを一切使わず、純粋MLロジット単独での1着対数尤度を最大化する温度係数を推定する。"""
    if len(calib_races) < 5:
        return 1.0

    eps = 1e-6
    race_logits: list[np.ndarray] = []
    race_winners: list[np.ndarray] = []
    for entries in calib_races:
        _, raw_logits = pure_predictor.score_fundamental_probs(entries)
        win_mask = np.array([1.0 if e.finish_position == 1 else 0.0 for e in entries])
        if np.sum(win_mask) > 0:
            race_logits.append(raw_logits)
            race_winners.append(win_mask)

    if not race_winners:
        return 1.0

    def _pure_nll(scale: float) -> float:
        nll = 0.0
        for logits, w_mask in zip(race_logits, race_winners, strict=True):
            probs = softmax_probabilities(scale * logits)
            nll -= float(np.sum(w_mask * np.log(probs + eps)))
        return nll / len(race_winners)

    res = minimize_scalar(_pure_nll, bounds=(0.30, 2.50), method="bounded")
    if res.success:
        return float(res.x)
    return 1.0


def _fit_stern_gamma(
    predictor: QuantitativePredictor,
    calib_races: list[list[HorseEntry]],
    score_mode: ScoreMode = "benter",
) -> float:
    """較正分割の2・3着確定着順に対する条件付き対数尤度から Stern 減衰係数 gamma を最尤推定する。"""
    top3_samples: list[tuple[np.ndarray, int, int, int]] = []
    for entries in calib_races:
        if len(entries) < 4:
            continue
        pos_by_num = {e.horse_number: e.finish_position for e in entries}
        scored = sorted(
            predictor.score_race(entries, mode=score_mode),
            key=lambda s: s.horse_number,
        )
        probs = np.array([max(s.win_prob, 1e-9) for s in scored], dtype=np.float64)
        probs /= np.sum(probs)

        idx_by_pos: dict[int, int] = {}
        for idx, s in enumerate(scored):
            pos = pos_by_num.get(s.horse_number)
            if pos in (1, 2, 3) and pos not in idx_by_pos:
                idx_by_pos[pos] = idx
        if len(idx_by_pos) == 3:
            top3_samples.append((probs, idx_by_pos[1], idx_by_pos[2], idx_by_pos[3]))

    if len(top3_samples) < 10:
        return 1.0

    def _neg_cond_loglik(gamma: float) -> float:
        nll = 0.0
        for probs, i1, i2, i3 in top3_samples:
            w = np.power(probs, gamma)
            w_sum = float(np.sum(w))
            denom2 = max(w_sum - float(w[i1]), 1e-12)
            p2 = float(w[i2]) / denom2
            denom3 = max(denom2 - float(w[i2]), 1e-12)
            p3 = float(w[i3]) / denom3
            nll -= float(np.log(max(p2, 1e-12)) + np.log(max(p3, 1e-12)))
        return nll / len(top3_samples)

    res = minimize_scalar(_neg_cond_loglik, bounds=(0.45, 1.15), method="bounded")
    if res.success:
        return float(res.x)
    return 1.0


def train_ensemble_predictor_from_races(
    completed_races: dict[str, list[HorseEntry]],
    val_ratio: float = 0.25,
    num_boost_round: int = 80,
    model_out_path: Path | None = None,
) -> tuple[QuantitativePredictor, lgb.Booster, TrainingMetrics]:
    """確定済みレース群を時系列分割し、3段階較正済みのアンサンブル予測器・Booster・指標を返す。"""
    train_ids, val_ids = split_train_val_race_ids(completed_races, val_ratio=val_ratio)

    # 学習セット末尾（最大1200R）を確率較正用に分離（検証セット完全非接触）
    if len(train_ids) >= 25:
        calib_count = min(int(len(train_ids) * 0.20), 1200)
        calib_cut = len(train_ids) - calib_count
        subtrain_ids = train_ids[:calib_cut]
        calib_ids = train_ids[calib_cut:]
    else:
        subtrain_ids = train_ids
        calib_ids = []

    train_x_list: list[np.ndarray] = []
    train_y_bin_list: list[np.ndarray] = []
    train_y_rank_list: list[np.ndarray] = []
    train_w_list: list[np.ndarray] = []
    group_sizes: list[int] = []

    years_present = [int(rid[:4]) for rid in subtrain_ids if len(rid) >= 4 and rid[:4].isdigit()]
    max_yr = max(years_present) if years_present else 2026

    for rid in subtrain_ids:
        entries = completed_races[rid]
        n_ent = len(entries)
        yr_val = int(rid[:4]) if (len(rid) >= 4 and rid[:4].isdigit()) else max_yr
        recency_w = max(0.35, 0.85 ** max(0, max_yr - yr_val))
        train_x_list.append(build_feature_matrix(entries))
        bin_labels = np.array(
            [1.0 if e.finish_position == 1 else 0.0 for e in entries],
            dtype=np.float64,
        )
        rank_labels = np.array(
            [finish_position_to_relevance(e.finish_position) for e in entries],
            dtype=np.int32,
        )
        train_y_bin_list.append(bin_labels)
        train_y_rank_list.append(rank_labels)
        train_w_list.append(np.full(n_ent, recency_w, dtype=np.float64))
        group_sizes.append(n_ent)

    train_x = np.vstack(train_x_list)
    train_y_bin = np.concatenate(train_y_bin_list)
    train_y_rank = np.concatenate(train_y_rank_list)
    train_weights = np.concatenate(train_w_list)

    binary_booster = train_lightgbm_binary_model(
        features=train_x,
        labels=train_y_bin,
        num_boost_round=num_boost_round,
        sample_weights=train_weights,
    )
    rank_booster = train_lightgbm_lambdarank_model(
        features=train_x,
        relevance_labels=train_y_rank,
        group_sizes=group_sizes,
        num_boost_round=num_boost_round,
        sample_weights=train_weights,
    )

    calib_entries_list = [completed_races[rid] for rid in calib_ids]
    calib_sources = (
        calib_entries_list
        if len(calib_entries_list) >= 10
        else [completed_races[rid] for rid in train_ids]
    )

    # 第1段階: 純粋MLアンサンブル重み (Binary vs LambdaMART) の Plackett-Luce 最尤推定
    bin_weight, rnk_weight = _fit_fundamental_ensemble(
        binary_booster=binary_booster,
        rank_booster=rank_booster,
        calib_races=calib_sources,
    )
    pure_ens_predictor = QuantitativePredictor(
        booster=binary_booster,
        rank_booster=rank_booster,
        binary_weight=bin_weight,
        rank_weight=rnk_weight,
    )

    # 第1.5段階: 純粋ML単独モード用の温度スケーリング係数 (pure_logit_scale) の最尤推定
    pure_logit_scale = _fit_pure_logit_scale(
        pure_predictor=pure_ens_predictor,
        calib_races=calib_sources,
    )
    calibrated_pure_predictor = QuantitativePredictor(
        booster=binary_booster,
        rank_booster=rank_booster,
        binary_weight=bin_weight,
        rank_weight=rnk_weight,
        pure_logit_scale=pure_logit_scale,
    )
    pure_stern_gamma = _fit_stern_gamma(
        calibrated_pure_predictor,
        calib_sources,
        score_mode="pure",
    )

    # 第2段階: 履歴充実度連動・条件付き Benter 係数 (mature vs cold) の最尤推定
    mature_calib = [r for r in calib_sources if compute_race_history_maturity(r) >= 0.5]
    cold_calib = [r for r in calib_sources if compute_race_history_maturity(r) < 0.5]

    fund_alpha, market_beta = _fit_benter_calibration(
        pure_predictor=calibrated_pure_predictor,
        calib_races=mature_calib if len(mature_calib) >= 15 else calib_sources,
        alpha_bounds=(0.12, 1.25),
        beta_bounds=(0.45, 1.15),
    )
    if len(cold_calib) >= 15:
        fund_alpha_cold, market_beta_cold = _fit_benter_calibration(
            pure_predictor=calibrated_pure_predictor,
            calib_races=cold_calib,
            alpha_bounds=(0.05, 0.85),
            beta_bounds=(0.60, 1.25),
        )
    else:
        fund_alpha_cold = round(max(0.08, fund_alpha * 0.45), 5)
        market_beta_cold = round(min(1.05, market_beta + 0.12), 5)

    benter_predictor = QuantitativePredictor(
        booster=binary_booster,
        rank_booster=rank_booster,
        binary_weight=bin_weight,
        rank_weight=rnk_weight,
        fund_alpha=fund_alpha,
        market_beta=market_beta,
        fund_alpha_cold=fund_alpha_cold,
        market_beta_cold=market_beta_cold,
        pure_logit_scale=pure_logit_scale,
    )

    # 第3段階: Stern 2・3着減衰係数 (gamma) の最尤推定
    stern_gamma = _fit_stern_gamma(benter_predictor, calib_sources, score_mode="benter")

    predictor = QuantitativePredictor(
        booster=binary_booster,
        rank_booster=rank_booster,
        binary_weight=bin_weight,
        rank_weight=rnk_weight,
        fund_alpha=fund_alpha,
        market_beta=market_beta,
        fund_alpha_cold=fund_alpha_cold,
        market_beta_cold=market_beta_cold,
        stern_gamma=stern_gamma,
        pure_logit_scale=pure_logit_scale,
        pure_stern_gamma=pure_stern_gamma,
        val_ratio=val_ratio,
    )

    raw_train_preds = np.asarray(binary_booster.predict(train_x), dtype=np.float64)
    train_logloss = _compute_binary_logloss(train_y_bin, raw_train_preds)

    val_probs_all: list[float] = []
    val_pure_probs_all: list[float] = []
    val_labels_all: list[float] = []
    top1_hits = 0
    pure_ml_top1_hits = 0
    ndcg_scores: list[float] = []

    for rid in val_ids:
        entries = completed_races[rid]
        winner_nums = {e.horse_number for e in entries if e.finish_position == 1}

        pure_probs, _ = predictor.score_pure_probs(entries)
        pure_top_idx = int(np.argmax(pure_probs))
        if entries[pure_top_idx].horse_number in winner_nums:
            pure_ml_top1_hits += 1

        race_ndcg = _compute_race_ndcg_at_3(entries, pure_probs)
        if race_ndcg is not None:
            ndcg_scores.append(race_ndcg)

        scored = predictor.score_race(entries, mode="benter")
        prob_by_num = {s.horse_number: s.win_prob for s in scored}
        pure_by_num = {s.horse_number: s.pure_win_prob for s in scored}

        top_prob_horse = max(scored, key=lambda s: s.win_prob)
        if top_prob_horse.horse_number in winner_nums:
            top1_hits += 1

        for entry in entries:
            val_probs_all.append(prob_by_num[entry.horse_number])
            val_pure_probs_all.append(pure_by_num[entry.horse_number])
            val_labels_all.append(1.0 if entry.finish_position == 1 else 0.0)

    val_y_arr = np.asarray(val_labels_all, dtype=np.float64)
    val_p_arr = np.asarray(val_probs_all, dtype=np.float64)
    val_pure_arr = np.asarray(val_pure_probs_all, dtype=np.float64)
    val_logloss = _compute_binary_logloss(val_y_arr, val_p_arr)
    val_pure_logloss = _compute_binary_logloss(val_y_arr, val_pure_arr)
    val_brier = float(np.mean((val_p_arr - val_y_arr) ** 2))
    val_top1_acc = top1_hits / len(val_ids)
    val_pure_top1_acc = pure_ml_top1_hits / len(val_ids)
    val_ndcg3 = float(np.mean(ndcg_scores)) if ndcg_scores else 0.0

    importances = extract_ensemble_feature_importances(
        binary_booster=binary_booster,
        rank_booster=rank_booster,
        binary_weight=bin_weight,
        rank_weight=rnk_weight,
    )
    saved_path_str: str | None = None
    if model_out_path is not None:
        model_out_path.parent.mkdir(parents=True, exist_ok=True)
        binary_booster.save_model(str(model_out_path))
        rank_path = Path(f"{model_out_path}.rank.txt")
        rank_booster.save_model(str(rank_path))
        calib_path = Path(f"{model_out_path}.calib.json")
        calib_path.write_text(
            json.dumps(
                {
                    "ensemble_binary_weight": round(bin_weight, 5),
                    "ensemble_rank_weight": round(rnk_weight, 5),
                    "pure_logit_scale": round(pure_logit_scale, 5),
                    "pure_stern_gamma": round(pure_stern_gamma, 5),
                    "fund_alpha": round(fund_alpha, 5),
                    "market_beta": round(market_beta, 5),
                    "fund_alpha_cold": round(fund_alpha_cold, 5),
                    "market_beta_cold": round(market_beta_cold, 5),
                    "stern_gamma": round(stern_gamma, 5),
                    "val_ratio": round(val_ratio, 5),
                    "feature_importances": [item.model_dump() for item in importances],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        saved_path_str = str(model_out_path)

    metrics = TrainingMetrics(
        num_train_races=len(train_ids),
        num_val_races=len(val_ids),
        train_logloss=round(train_logloss, 4),
        val_logloss=round(val_logloss, 4),
        val_brier_score=round(val_brier, 4),
        val_top1_accuracy=round(val_top1_acc, 4),
        val_pure_ml_top1_accuracy=round(val_pure_top1_acc, 4),
        val_pure_ml_logloss=round(val_pure_logloss, 4),
        val_ndcg_at_3=round(val_ndcg3, 4),
        ensemble_binary_weight=round(bin_weight, 4),
        ensemble_rank_weight=round(rnk_weight, 4),
        pure_logit_scale=round(pure_logit_scale, 4),
        pure_stern_gamma=round(pure_stern_gamma, 4),
        benter_alpha=round(fund_alpha, 4),
        benter_beta=round(market_beta, 4),
        benter_alpha_cold=round(fund_alpha_cold, 4),
        benter_beta_cold=round(market_beta_cold, 4),
        stern_gamma=round(stern_gamma, 4),
        feature_importances=importances,
        model_path=saved_path_str,
    )
    return predictor, binary_booster, metrics


def train_and_evaluate_from_races(
    completed_races: dict[str, list[HorseEntry]],
    val_ratio: float = 0.25,
    num_boost_round: int = 80,
    model_out_path: Path | None = None,
) -> tuple[lgb.Booster, TrainingMetrics]:
    """確定済みレース辞書を時系列分割し、Binary × LambdaMART アンサンブルを3段階較正で学習する。"""
    _, binary_booster, metrics = train_ensemble_predictor_from_races(
        completed_races=completed_races,
        val_ratio=val_ratio,
        num_boost_round=num_boost_round,
        model_out_path=model_out_path,
    )
    return binary_booster, metrics
