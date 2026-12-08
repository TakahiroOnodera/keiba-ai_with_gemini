"""レース単位の時系列分割（データリーク防止）を用いた LightGBM 学習・評価パイプライン。"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np

from keiba_ai.ml.predictor import (
    QuantitativePredictor,
    build_feature_matrix,
    train_lightgbm_binary_model,
)
from keiba_ai.schemas import HorseEntry, TrainingMetrics


def _compute_binary_logloss(labels: np.ndarray, probs: np.ndarray) -> float:
    """二値分類の LogLoss を数値安定に計算する。"""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    loss = -(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped))
    return float(np.mean(loss))


def train_and_evaluate_from_races(
    completed_races: dict[str, list[HorseEntry]],
    val_ratio: float = 0.25,
    num_boost_round: int = 60,
    model_out_path: Path | None = None,
) -> tuple[lgb.Booster, TrainingMetrics]:
    """確定済みレース辞書を時系列順（race_id 昇順）に学習・検証分割し、モデルを学習・評価する。"""
    sorted_race_ids = sorted(completed_races.keys())
    if len(sorted_race_ids) < 2:
        raise ValueError("学習と検証には最低2レース以上の確定結果データが必要です。")

    val_count = max(1, int(round(len(sorted_race_ids) * val_ratio)))
    val_count = min(val_count, len(sorted_race_ids) - 1)
    split_idx = len(sorted_race_ids) - val_count

    train_ids = sorted_race_ids[:split_idx]
    val_ids = sorted_race_ids[split_idx:]

    train_x_list: list[np.ndarray] = []
    train_y_list: list[np.ndarray] = []

    for rid in train_ids:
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

    raw_train_preds = np.asarray(booster.predict(train_x), dtype=np.float64)
    train_logloss = _compute_binary_logloss(train_y, raw_train_preds)

    predictor = QuantitativePredictor(booster=booster)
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

    saved_path_str: str | None = None
    if model_out_path is not None:
        model_out_path.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(model_out_path))
        saved_path_str = str(model_out_path)

    metrics = TrainingMetrics(
        num_train_races=len(train_ids),
        num_val_races=len(val_ids),
        train_logloss=round(train_logloss, 4),
        val_logloss=round(val_logloss, 4),
        val_brier_score=round(val_brier, 4),
        val_top1_accuracy=round(val_top1_acc, 4),
        model_path=saved_path_str,
    )
    return booster, metrics
