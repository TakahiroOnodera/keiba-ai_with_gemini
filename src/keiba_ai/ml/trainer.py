"""レース単位の時系列分割（データリーク防止）を用いた LightGBM 学習・評価パイプライン。"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize, minimize_scalar

from keiba_ai.ml.predictor import (
    QuantitativePredictor,
    build_feature_matrix,
    extract_feature_importances,
    softmax_probabilities,
    train_lightgbm_binary_model,
)
from keiba_ai.schemas import HorseEntry, TrainingMetrics


def _compute_binary_logloss(labels: np.ndarray, probs: np.ndarray) -> float:
    """二値分類の LogLoss を数値安定に計算する。"""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    loss = -(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped))
    return float(np.mean(loss))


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


def _fit_benter_calibration(
    booster: lgb.Booster,
    calib_races: list[list[HorseEntry]],
) -> tuple[float, float]:
    """学習末尾の較正分割上で Benter 条件付きロジット係数 (alpha, beta) を最尤推定する。"""
    if len(calib_races) < 5:
        return 0.20, 1.05

    eps = 1e-6
    race_fund_logs: list[np.ndarray] = []
    race_mkt_logs: list[np.ndarray] = []
    race_winners: list[np.ndarray] = []

    for entries in calib_races:
        feats = build_feature_matrix(entries)
        raw_p = np.clip(np.asarray(booster.predict(feats), dtype=np.float64), eps, 1.0 - eps)
        fund_p = raw_p / np.sum(raw_p)
        inv_o = np.array([1.0 / max(e.odds, 1.01) for e in entries], dtype=np.float64)
        mkt_p = inv_o / np.sum(inv_o)
        win_mask = np.array([1.0 if e.finish_position == 1 else 0.0 for e in entries])
        if np.sum(win_mask) > 0:
            race_fund_logs.append(np.log(fund_p + eps))
            race_mkt_logs.append(np.log(mkt_p + eps))
            race_winners.append(win_mask)

    if not race_winners:
        return 0.20, 1.05

    def _neg_log_likelihood(params: np.ndarray) -> float:
        alpha, beta = float(params[0]), float(params[1])
        nll = 0.0
        for f_log, m_log, w_mask in zip(race_fund_logs, race_mkt_logs, race_winners, strict=True):
            probs = softmax_probabilities(alpha * f_log + beta * m_log)
            nll -= float(np.sum(w_mask * np.log(probs + eps)))
        return nll / len(race_winners)

    res = minimize(
        _neg_log_likelihood,
        x0=np.array([0.25, 0.95]),
        bounds=[(0.15, 1.5), (0.70, 1.25)],
        method="L-BFGS-B",
    )
    if res.success:
        return float(res.x[0]), float(res.x[1])
    return 0.20, 1.05


def _fit_stern_gamma(
    predictor: QuantitativePredictor,
    calib_races: list[list[HorseEntry]],
) -> float:
    """較正分割の2・3着確定着順に対する条件付き対数尤度から Stern 減衰係数 gamma を最尤推定する。"""
    top3_samples: list[tuple[np.ndarray, int, int, int]] = []
    for entries in calib_races:
        if len(entries) < 4:
            continue
        pos_by_num = {e.horse_number: e.finish_position for e in entries}
        scored = sorted(predictor.score_race(entries), key=lambda s: s.horse_number)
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


def train_and_evaluate_from_races(
    completed_races: dict[str, list[HorseEntry]],
    val_ratio: float = 0.25,
    num_boost_round: int = 60,
    model_out_path: Path | None = None,
) -> tuple[lgb.Booster, TrainingMetrics]:
    """確定済みレース辞書を時系列順（race_id 昇順）に学習・検証分割し、モデルを学習・評価する。"""
    train_ids, val_ids = split_train_val_race_ids(completed_races, val_ratio=val_ratio)

    # 学習セット末尾 20% を Benter 確率較正用に分離（検証セットは完全非接触）
    if len(train_ids) >= 25:
        calib_cut = int(len(train_ids) * 0.80)
        subtrain_ids = train_ids[:calib_cut]
        calib_ids = train_ids[calib_cut:]
    else:
        subtrain_ids = train_ids
        calib_ids = []

    train_x_list: list[np.ndarray] = []
    train_y_list: list[np.ndarray] = []

    for rid in subtrain_ids:
        entries = completed_races[rid]
        train_x_list.append(build_feature_matrix(entries))
        labels = np.array(
            [1.0 if e.finish_position == 1 else 0.0 for e in entries],
            dtype=np.float64,
        )
        train_y_list.append(labels)

    train_x = np.vstack(train_x_list)
    train_y = np.concatenate(train_y_list)

    booster = train_lightgbm_binary_model(
        features=train_x,
        labels=train_y,
        num_boost_round=num_boost_round,
    )

    calib_entries_list = [completed_races[rid] for rid in calib_ids]
    fund_alpha, market_beta = _fit_benter_calibration(
        booster,
        calib_entries_list,
    )

    raw_train_preds = np.asarray(booster.predict(train_x), dtype=np.float64)
    train_logloss = _compute_binary_logloss(train_y, raw_train_preds)

    base_predictor = QuantitativePredictor(
        booster=booster,
        fund_alpha=fund_alpha,
        market_beta=market_beta,
    )
    stern_sources = (
        calib_entries_list
        if len(calib_entries_list) >= 10
        else [completed_races[rid] for rid in train_ids]
    )
    stern_gamma = _fit_stern_gamma(base_predictor, stern_sources)

    predictor = QuantitativePredictor(
        booster=booster,
        fund_alpha=fund_alpha,
        market_beta=market_beta,
        stern_gamma=stern_gamma,
    )
    val_probs_all: list[float] = []
    val_labels_all: list[float] = []
    top1_hits = 0

    for rid in val_ids:
        entries = completed_races[rid]
        scored = predictor.score_race(entries)
        prob_by_num = {s.horse_number: s.win_prob for s in scored}

        top_prob_horse = max(scored, key=lambda s: s.win_prob)
        winner_nums = {e.horse_number for e in entries if e.finish_position == 1}
        if top_prob_horse.horse_number in winner_nums:
            top1_hits += 1

        for entry in entries:
            val_probs_all.append(prob_by_num[entry.horse_number])
            val_labels_all.append(1.0 if entry.finish_position == 1 else 0.0)

    val_y_arr = np.asarray(val_labels_all, dtype=np.float64)
    val_p_arr = np.asarray(val_probs_all, dtype=np.float64)
    val_logloss = _compute_binary_logloss(val_y_arr, val_p_arr)
    val_brier = float(np.mean((val_p_arr - val_y_arr) ** 2))
    val_top1_acc = top1_hits / len(val_ids)

    importances = extract_feature_importances(booster)
    saved_path_str: str | None = None
    if model_out_path is not None:
        model_out_path.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(model_out_path))
        calib_path = Path(f"{model_out_path}.calib.json")
        calib_path.write_text(
            json.dumps(
                {
                    "fund_alpha": round(fund_alpha, 5),
                    "market_beta": round(market_beta, 5),
                    "stern_gamma": round(stern_gamma, 5),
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
        benter_alpha=round(fund_alpha, 4),
        benter_beta=round(market_beta, 4),
        stern_gamma=round(stern_gamma, 4),
        feature_importances=importances,
        model_path=saved_path_str,
    )
    return booster, metrics
