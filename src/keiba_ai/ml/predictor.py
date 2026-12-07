"""LightGBM による定量勝率予測および単勝期待値（EV）計算エンジン。

学習済み LightGBM Booster が指定された場合はモデル推論を実行し、
未学習の初期フェーズ（コールドスタート時）は標準化特徴量のロジット合成で較正勝率を算出する。
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np

from keiba_ai.schemas import HorseEntry, RunningStyle, ScoredHorse

_STYLE_ENCODING: dict[RunningStyle, float] = {
    RunningStyle.ESCAPE: 0.0,
    RunningStyle.LEAD: 1.0,
    RunningStyle.STALK: 2.0,
    RunningStyle.CLOSER: 3.0,
}


def build_feature_matrix(entries: list[HorseEntry]) -> np.ndarray:
    """出走馬リストから LightGBM 入力用の数値特徴量行列 (N, 5) を生成する。"""
    if not entries:
        raise ValueError("出走馬リストが空のため特徴量行列を生成できません。")

    rows: list[list[float]] = []
    for entry in entries:
        implied_prob = 1.0 / entry.odds
        rows.append(
            [
                entry.speed_index,
                -entry.last_3f_avg,
                -entry.weight_carried,
                _STYLE_ENCODING[entry.running_style],
                implied_prob,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def train_lightgbm_binary_model(
    features: np.ndarray,
    labels: np.ndarray,
    num_boost_round: int = 50,
) -> lgb.Booster:
    """過去レース特徴量と1着フラグ (0/1) から LightGBM 二値分類モデルを学習する。"""
    train_set = lgb.Dataset(features, label=labels)
    params: dict[str, object] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 2,
        "verbosity": -1,
        "seed": 42,
    }
    return lgb.train(params, train_set, num_boost_round=num_boost_round)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """数値安定性を確保したソフトマックス関数でレース内勝率合計を 1.0 に正規化する。"""
    shifted = logits - np.max(logits)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


class QuantitativePredictor:
    """定量スコアおよび単勝期待値（EV）を算出する予測器。"""

    def __init__(
        self,
        booster: lgb.Booster | None = None,
        model_path: Path | None = None,
    ) -> None:
        if booster is not None:
            self._booster: lgb.Booster | None = booster
        elif model_path is not None and model_path.exists():
            self._booster = lgb.Booster(model_file=str(model_path))
        else:
            self._booster = None

    def score_race(self, entries: list[HorseEntry]) -> list[ScoredHorse]:
        """出走馬の推定勝率と期待値を算出し、期待値の降順で返却する。"""
        features = build_feature_matrix(entries)

        if self._booster is not None:
            raw_preds = np.asarray(self._booster.predict(features), dtype=np.float64)
            eps = 1e-6
            clipped = np.clip(raw_preds, eps, 1.0 - eps)
            raw_logits = np.log(clipped / (1.0 - clipped))
        else:
            # コールドスタート用ベースライン: スピード指数・上がり3F・斤量を標準化して合成
            speed = features[:, 0]
            neg_last3f = features[:, 1]
            neg_weight = features[:, 2]

            speed_z = (speed - np.mean(speed)) / (np.std(speed) + 1e-6)
            last3f_z = (neg_last3f - np.mean(neg_last3f)) / (np.std(neg_last3f) + 1e-6)
            weight_z = (neg_weight - np.mean(neg_weight)) / (np.std(neg_weight) + 1e-6)
            raw_logits = 0.60 * speed_z + 0.30 * last3f_z + 0.10 * weight_z

        win_probs = _softmax(raw_logits)

        scored: list[ScoredHorse] = []
        for entry, raw_val, prob in zip(entries, raw_logits, win_probs, strict=True):
            prob_f = float(prob)
            ev = prob_f * entry.odds
            scored.append(
                ScoredHorse(
                    horse_number=entry.horse_number,
                    horse_name=entry.horse_name,
                    odds=entry.odds,
                    raw_score=round(float(raw_val), 4),
                    win_prob=round(prob_f, 4),
                    expected_value=round(ev, 4),
                )
            )

        return sorted(scored, key=lambda item: item.expected_value, reverse=True)
