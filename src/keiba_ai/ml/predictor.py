"""LightGBM による定量勝率予測および単勝期待値（EV）計算エンジン。

オッズ（市場確率）を特徴量から意図的に除外し、レース内相対Zスコアおよび先行馬比率（ペース負荷）に基づく
ファンダメンタル勝率を推定することで、市場オッズとの歪み（プラス期待値）を検出する。
"""

from __future__ import annotations

import json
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

FEATURE_NAMES: tuple[str, ...] = (
    "speed_index",
    "speed_index_z",
    "neg_last_3f",
    "last_3f_z",
    "neg_weight",
    "weight_diff",
    "style_code",
    "front_runner_ratio",
)


def build_feature_matrix(entries: list[HorseEntry]) -> np.ndarray:
    """出走馬リストからレース内相対特徴量を含む行列 (N, 8) を生成する。"""
    if not entries:
        raise ValueError("出走馬リストが空のため特徴量行列を生成できません。")

    speeds = np.array([e.speed_index for e in entries], dtype=np.float64)
    neg_last3f = np.array([-e.last_3f_avg for e in entries], dtype=np.float64)
    weights = np.array([e.weight_carried for e in entries], dtype=np.float64)

    speed_z = (speeds - np.mean(speeds)) / (np.std(speeds) + 1e-6)
    last3f_z = (neg_last3f - np.mean(neg_last3f)) / (np.std(neg_last3f) + 1e-6)
    weight_diff = np.mean(weights) - weights

    front_count = sum(
        1 for e in entries if e.running_style in (RunningStyle.ESCAPE, RunningStyle.LEAD)
    )
    front_ratio = front_count / len(entries)

    rows: list[list[float]] = []
    for idx, entry in enumerate(entries):
        rows.append(
            [
                float(speeds[idx]),
                float(speed_z[idx]),
                float(neg_last3f[idx]),
                float(last3f_z[idx]),
                float(-weights[idx]),
                float(weight_diff[idx]),
                _STYLE_ENCODING[entry.running_style],
                front_ratio,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def train_lightgbm_binary_model(
    features: np.ndarray,
    labels: np.ndarray,
    num_boost_round: int = 60,
) -> lgb.Booster:
    """過去レース特徴量と1着フラグ (0/1) から正則化付き LightGBM 二値分類モデルを学習する。"""
    n_samples = int(features.shape[0])
    adaptive_min_leaf = max(2, min(200, n_samples // 150))
    train_set = lgb.Dataset(
        features,
        label=labels,
        feature_name=list(FEATURE_NAMES),
    )
    params: dict[str, object] = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": adaptive_min_leaf,
        "lambda_l2": 10.0 if n_samples >= 500 else 0.0,
        "feature_fraction": 0.85 if n_samples >= 500 else 1.0,
        "num_threads": 1,
        "verbosity": -1,
        "seed": 42,
    }
    return lgb.train(params, train_set, num_boost_round=num_boost_round)


def softmax_probabilities(logits: np.ndarray) -> np.ndarray:
    """数値安定性を確保したソフトマックス関数でレース内勝率合計を 1.0 に正規化する。"""
    shifted = logits - np.max(logits)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


class QuantitativePredictor:
    """定量スコアおよび単勝期待値（EV）を算出する予測器（Benter 条件付きロジット較正対応）。"""

    def __init__(
        self,
        booster: lgb.Booster | None = None,
        model_path: Path | None = None,
        fund_alpha: float = 0.20,
        market_beta: float = 1.05,
    ) -> None:
        self._fund_alpha = fund_alpha
        self._market_beta = market_beta

        if booster is not None:
            self._booster: lgb.Booster | None = booster
        elif model_path is not None and model_path.exists():
            self._booster = lgb.Booster(model_file=str(model_path))
            calib_path = Path(f"{model_path}.calib.json")
            if calib_path.exists():
                calib_data = json.loads(calib_path.read_text(encoding="utf-8"))
                self._fund_alpha = float(calib_data.get("fund_alpha", fund_alpha))
                self._market_beta = float(calib_data.get("market_beta", market_beta))
        else:
            self._booster = None

    @property
    def is_trained(self) -> bool:
        """学習済み LightGBM モデルがロードされているかを返す。"""
        return self._booster is not None

    def score_race(self, entries: list[HorseEntry]) -> list[ScoredHorse]:
        """出走馬の推定勝率と期待値を算出し、期待値の降順で返却する。"""
        features = build_feature_matrix(entries)

        if self._booster is not None:
            raw_preds = np.asarray(self._booster.predict(features), dtype=np.float64)
            eps = 1e-6
            clipped = np.clip(raw_preds, eps, 1.0 - eps)
            raw_logits = np.log(clipped / (1.0 - clipped))
            fund_probs = clipped / np.sum(clipped)

            # Benter (1994) 条件付きロジット統合: 学習済み係数 (alpha, beta) で大穴バイアスを較正
            inv_odds = np.array([1.0 / max(e.odds, 1.01) for e in entries], dtype=np.float64)
            market_probs = inv_odds / np.sum(inv_odds)
            blended_log = self._fund_alpha * np.log(fund_probs + eps) + self._market_beta * np.log(
                market_probs + eps
            )
            win_probs = softmax_probabilities(blended_log)
        else:
            # コールドスタート用ベースライン: レース内相対Zスコアと斤量差を合成
            speed_z = features[:, 1]
            last3f_z = features[:, 3]
            weight_diff = features[:, 5]
            raw_logits = 0.60 * speed_z + 0.30 * last3f_z + 0.10 * weight_diff
            win_probs = softmax_probabilities(raw_logits)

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
