"""LightGBM による26次元ドメイン特徴量（展開ペース・コーナー隊列バイアス統合）勝率予測エンジン。

オッズ（市場確率）を特徴量から除外し、スピード指数・上がり3F・対レース上がり優位・ハイ/スローペース適性・
3〜4角進出度・前走外回し距離ロス・斤量馬体重比・枠順・休養・芝ダ/距離適性・騎手/調教師勝率の26次元特徴量で推定する。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np

from keiba_ai.schemas import FeatureImportanceItem, HorseEntry, RunningStyle, ScoredHorse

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
    "weight_to_body_ratio",
    "style_code",
    "front_runner_ratio",
    "bracket_pos_norm",
    "horse_weight",
    "body_weight_diff",
    "abs_body_weight_diff",
    "log_rest_days",
    "is_optimal_rotation",
    "surface_aptitude",
    "distance_aptitude",
    "jockey_win_rate",
    "trainer_win_rate",
    "closing_kick_index",
    "closing_kick_z",
    "high_pace_aptitude",
    "slow_pace_aptitude",
    "pace_scenario_match",
    "corner_gain_index",
    "prev_outside_loss",
)

FEATURE_LABELS_JA: dict[str, str] = {
    "speed_index": "過去走スピード指数",
    "speed_index_z": "レース内相対スピード指数 (Z)",
    "neg_last_3f": "直近平均上がり3F性能",
    "last_3f_z": "レース内相対上がり3F (Z)",
    "neg_weight": "負担重量（斤量）",
    "weight_diff": "レース平均斤量差",
    "weight_to_body_ratio": "斤量対馬体重比",
    "style_code": "脚質区分",
    "front_runner_ratio": "先行馬比率（ペース負荷）",
    "bracket_pos_norm": "枠順内外バイアス位置",
    "horse_weight": "当日馬体重 (kg)",
    "body_weight_diff": "馬体重増減 (kg)",
    "abs_body_weight_diff": "馬体重変動幅 (|増減|)",
    "log_rest_days": "前走からの休養日数 (対数)",
    "is_optimal_rotation": "好ローテフラグ（中2〜6週）",
    "surface_aptitude": "芝・ダート別過去適性",
    "distance_aptitude": "距離帯別過去適性",
    "jockey_win_rate": "騎手直近勝率",
    "trainer_win_rate": "調教師直近勝率",
    "closing_kick_index": "対レース上がり3F優位指数",
    "closing_kick_z": "レース内相対上がり優位 (Z)",
    "high_pace_aptitude": "前傾ハイペース耐性指数",
    "slow_pace_aptitude": "後傾スロー瞬発戦適性指数",
    "pace_scenario_match": "想定ペース×適性シナジー",
    "corner_gain_index": "3角〜直線ポジション進出度",
    "prev_outside_loss": "前走コーナー外回しロス補正",
}


def build_feature_matrix(entries: list[HorseEntry]) -> np.ndarray:
    """出走馬リストから26次元の競馬ドメイン特徴量行列 (N, 26) を生成する。"""
    if not entries:
        raise ValueError("出走馬リストが空のため特徴量行列を生成できません。")

    n_runners = len(entries)
    speeds = np.array([e.speed_index for e in entries], dtype=np.float64)
    neg_last3f = np.array([-e.last_3f_avg for e in entries], dtype=np.float64)
    weights = np.array([e.weight_carried for e in entries], dtype=np.float64)
    kicks = np.array([e.closing_kick_index for e in entries], dtype=np.float64)

    speed_z = (speeds - np.mean(speeds)) / (np.std(speeds) + 1e-6)
    last3f_z = (neg_last3f - np.mean(neg_last3f)) / (np.std(neg_last3f) + 1e-6)
    kick_z = (kicks - np.mean(kicks)) / (np.std(kicks) + 1e-6)
    weight_diff = np.mean(weights) - weights

    front_count = sum(
        1 for e in entries if e.running_style in (RunningStyle.ESCAPE, RunningStyle.LEAD)
    )
    front_ratio = front_count / n_runners
    high_pace_weight = 1.0 / (1.0 + math.exp(-6.0 * (front_ratio - 0.30)))

    rows: list[list[float]] = []
    for idx, entry in enumerate(entries):
        if entry.bracket_number >= 1:
            bracket_norm = (entry.bracket_number - 1.0) / 7.0
        else:
            bracket_norm = (entry.horse_number - 1.0) / max(n_runners - 1.0, 1.0)

        body_w = max(entry.horse_weight, 350.0)
        w_ratio = entry.weight_carried / body_w
        rest_days = max(entry.days_since_last_race, 0)
        optimal_rot = 1.0 if 14 <= rest_days <= 45 else 0.0

        pace_match = (
            high_pace_weight * entry.high_pace_aptitude
            + (1.0 - high_pace_weight) * entry.slow_pace_aptitude
        )

        rows.append(
            [
                float(speeds[idx]),
                float(speed_z[idx]),
                float(neg_last3f[idx]),
                float(last3f_z[idx]),
                float(-weights[idx]),
                float(weight_diff[idx]),
                float(w_ratio),
                _STYLE_ENCODING[entry.running_style],
                front_ratio,
                float(bracket_norm),
                float(body_w),
                float(entry.horse_weight_diff),
                float(abs(entry.horse_weight_diff)),
                math.log1p(rest_days),
                optimal_rot,
                float(entry.surface_aptitude_index),
                float(entry.distance_aptitude_index),
                float(entry.jockey_win_rate),
                float(entry.trainer_win_rate),
                float(entry.closing_kick_index),
                float(kick_z[idx]),
                float(entry.high_pace_aptitude),
                float(entry.slow_pace_aptitude),
                float(pace_match),
                float(entry.corner_gain_index),
                float(entry.prev_outside_loss),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def extract_feature_importances(booster: lgb.Booster) -> list[FeatureImportanceItem]:
    """学習済み LightGBM Booster から Gain 寄与率（%）降順の特徴量重要度リストを生成する。"""
    gains = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
    splits = np.asarray(booster.feature_importance(importance_type="split"), dtype=np.int64)
    names = booster.feature_name()

    total_gain = float(np.sum(gains))
    items: list[FeatureImportanceItem] = []
    for name, gain_val, split_val in zip(names, gains, splits, strict=True):
        pct = (float(gain_val) / total_gain * 100.0) if total_gain > 0.0 else 0.0
        items.append(
            FeatureImportanceItem(
                feature_name=name,
                label_ja=FEATURE_LABELS_JA.get(name, name),
                gain_pct=round(pct, 2),
                split_count=int(split_val),
            )
        )
    return sorted(items, key=lambda x: x.gain_pct, reverse=True)


def train_lightgbm_binary_model(
    features: np.ndarray,
    labels: np.ndarray,
    num_boost_round: int = 80,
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
    """定量スコア・単勝期待値（EV）・特徴量重要度を管理する予測器。"""

    def __init__(
        self,
        booster: lgb.Booster | None = None,
        model_path: Path | None = None,
        fund_alpha: float = 0.20,
        market_beta: float = 1.00,
        stern_gamma: float = 1.00,
    ) -> None:
        self._fund_alpha = fund_alpha
        self._market_beta = market_beta
        self._stern_gamma = stern_gamma

        if booster is not None:
            self._booster: lgb.Booster | None = booster
        elif model_path is not None and model_path.exists():
            loaded = lgb.Booster(model_file=str(model_path))
            if loaded.num_feature() == len(FEATURE_NAMES):
                self._booster = loaded
                calib_path = Path(f"{model_path}.calib.json")
                if calib_path.exists():
                    calib_data = json.loads(calib_path.read_text(encoding="utf-8"))
                    self._fund_alpha = float(calib_data.get("fund_alpha", fund_alpha))
                    self._market_beta = float(calib_data.get("market_beta", market_beta))
                    self._stern_gamma = float(calib_data.get("stern_gamma", stern_gamma))
            else:
                self._booster = None
        else:
            self._booster = None

    @property
    def is_trained(self) -> bool:
        """学習済み LightGBM モデルがロードされているかを返す。"""
        return self._booster is not None

    @property
    def stern_gamma(self) -> float:
        """現在適用されている2・3着条件付き確率の Stern 減衰係数 gamma を返す。"""
        return self._stern_gamma

    @property
    def calibration_params(self) -> dict[str, float]:
        """現在適用されている Benter ロジット統合係数および Stern 減衰係数を返す。"""
        return {
            "fund_alpha": round(self._fund_alpha, 4),
            "market_beta": round(self._market_beta, 4),
            "stern_gamma": round(self._stern_gamma, 4),
        }

    def get_feature_importances(self) -> list[FeatureImportanceItem]:
        """ロード済みモデルの特徴量重要度一覧を返す（未学習時は空リスト）。"""
        if self._booster is None:
            return []
        return extract_feature_importances(self._booster)

    def score_race(self, entries: list[HorseEntry]) -> list[ScoredHorse]:
        """出走馬の推定勝率と期待値を算出し、期待値の降順で返却する。"""
        features = build_feature_matrix(entries)

        if self._booster is not None:
            raw_preds = np.asarray(self._booster.predict(features), dtype=np.float64)
            eps = 1e-6
            clipped = np.clip(raw_preds, eps, 1.0 - eps)
            raw_logits = np.log(clipped / (1.0 - clipped))
            fund_probs = clipped / np.sum(clipped)

            inv_odds = np.array([1.0 / max(e.odds, 1.01) for e in entries], dtype=np.float64)
            market_probs = inv_odds / np.sum(inv_odds)
            blended_log = self._fund_alpha * np.log(fund_probs + eps) + self._market_beta * np.log(
                market_probs + eps
            )
            win_probs = softmax_probabilities(blended_log)
        else:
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
