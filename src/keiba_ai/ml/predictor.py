"""LightGBM 二値分類 × LambdaMART 着順ランキング学習の41次元アンサンブル予測エンジン。

市場オッズを特徴量から除外した41次元ドメイン特徴量（血統・上がり3F順位・展開ペース・コーナー隊列・開催場形状×馬場含水×枠順バイアス）を用い、
1着特化の Binary モデルと全着順序列を学習する LambdaMART (lambdarank) モデルをアンサンブル統合する。
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np

from keiba_ai.schemas import (
    FeatureImportanceItem,
    HorseEntry,
    RunningStyle,
    ScoredHorse,
    ScoreMode,
)

_STYLE_ENCODING: dict[RunningStyle, float] = {
    RunningStyle.ESCAPE: 0.0,
    RunningStyle.LEAD: 1.0,
    RunningStyle.STALK: 2.0,
    RunningStyle.CLOSER: 3.0,
}

_TIGHT_VENUES: tuple[str, ...] = ("中山", "福島", "小倉", "札幌", "函館")
_WIDE_VENUES: tuple[str, ...] = ("東京", "新潟")
_TRACK_MOISTURE_MAP: dict[str, float] = {
    "良": 0.0,
    "稍重": 1.0,
    "稍": 1.0,
    "重": 2.0,
    "不良": 3.0,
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
    "is_turf",
    "track_moisture_code",
    "course_tightness",
    "inside_rail_advantage",
    "jockey_win_rate_delta",
    "distance_change_km",
    "prev_class_diff",
    "shortening_front_synergy",
    "horse_age",
    "is_female",
    "prev_last3f_rank_pct",
    "recent3_top2_last3f_rate",
    "sire_cond_win_rate",
    "bms_cond_win_rate",
    "sire_closing_kick_avg",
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
    "is_turf": "芝コースフラグ",
    "track_moisture_code": "馬場含水悪化度",
    "course_tightness": "小回り・短直線コース度",
    "inside_rail_advantage": "小回り内枠×先行バイアス",
    "jockey_win_rate_delta": "鞍上強化・乗り替わりショック (Δ勝率)",
    "distance_change_km": "距離延長・短縮ショック (km)",
    "prev_class_diff": "前走競走格差 (相手緩和/昇級壁)",
    "shortening_front_synergy": "距離短縮×先行押し切りシナジー",
    "horse_age": "馬齢 (歳・3歳成長/高齢減衰)",
    "is_female": "牝馬フラグ",
    "prev_last3f_rank_pct": "前走レース内上がり3F順位率",
    "recent3_top2_last3f_rate": "直近3走上がり3F・2位以内率",
    "sire_cond_win_rate": "父産駒・芝ダ距離別勝率",
    "bms_cond_win_rate": "母父産駒・芝ダ距離別勝率",
    "sire_closing_kick_avg": "父産駒・馬場別上がり優位指数",
}

_SEX_AGE_REGEX = re.compile(r"([牡牝セ騸])\s*(\d{1,2})")


def _extract_horse_age_and_female(entry: HorseEntry) -> tuple[float, float]:
    """性齢フィールドまたはメモから (馬齢, 牝馬フラグ) を抽出する。"""
    src = entry.sex_age or entry.qualitative_note
    m = _SEX_AGE_REGEX.search(src)
    if m:
        sex_ch = m.group(1)
        age_val = float(min(max(int(m.group(2)), 2), 12))
        return age_val, (1.0 if sex_ch == "牝" else 0.0)

    rname = entry.race_name
    if "2歳" in rname or "新馬" in rname:
        fallback_age = 2.0
    elif "3歳" in rname and "以上" not in rname and "上" not in rname:
        fallback_age = 3.0
    else:
        fallback_age = 4.0
    fallback_fem = 1.0 if ("牝" in rname and "牡" not in rname) else 0.0
    return fallback_age, fallback_fem


def compute_race_history_maturity(entries: list[HorseEntry]) -> float:
    """レース内の過去走履歴保有馬比率 (0.0=全員初出走新馬 〜 1.0=全員経験馬) を算出する。"""
    if not entries:
        return 0.0
    experienced = sum(
        1
        for e in entries
        if abs(e.speed_index - 88.0) > 1e-4
        or abs(e.surface_aptitude_index) > 1e-4
        or abs(e.distance_aptitude_index) > 1e-4
        or "直近" in e.qualitative_note
        or "過去" in e.qualitative_note
    )
    return experienced / len(entries)


def _infer_course_tightness(course: str) -> float:
    """開催コース名から小回り・短直線度 (1.0=小回り急コーナー, 0.5=標準, 0.0=大箱長直線) を返す。"""
    if any(v in course for v in _TIGHT_VENUES):
        return 1.0
    if any(v in course for v in _WIDE_VENUES):
        return 0.0
    return 0.5


def build_feature_matrix(entries: list[HorseEntry]) -> np.ndarray:
    """出走馬リストから41次元の競馬ドメイン特徴量行列 (N, 41) を生成する。"""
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
        is_turf = 1.0 if "芝" in entry.course else 0.0
        moisture = _TRACK_MOISTURE_MAP.get(entry.track_condition.strip(), 0.0)
        tightness = _infer_course_tightness(entry.course)
        is_front_runner = (
            1.0 if entry.running_style in (RunningStyle.ESCAPE, RunningStyle.LEAD) else 0.0
        )
        inside_adv = (tightness - 0.3) * (1.0 - 2.0 * bracket_norm) + (
            0.5 * tightness * is_front_runner
        )
        dist_km = entry.distance_change_m / 1000.0
        shortening_synergy = max(0.0, -entry.distance_change_m / 400.0) * (
            1.0 if is_front_runner > 0.5 else 0.3
        )
        horse_age, is_female = _extract_horse_age_and_female(entry)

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
                float(is_turf),
                float(moisture),
                float(tightness),
                float(inside_adv),
                float(entry.jockey_win_rate_delta),
                float(dist_km),
                float(entry.prev_class_diff),
                float(shortening_synergy),
                float(horse_age),
                float(is_female),
                float(entry.prev_last3f_rank_pct),
                float(entry.recent3_top2_last3f_rate),
                float(entry.sire_cond_win_rate),
                float(entry.bms_cond_win_rate),
                float(entry.sire_closing_kick_avg),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def finish_position_to_relevance(finish_position: int | None) -> int:
    """確定着順を LambdaMART (lambdarank) 用の非負整数関連度グレード (0..5) に変換する。"""
    if finish_position is None or finish_position <= 0:
        return 0
    if finish_position == 1:
        return 5
    if finish_position == 2:
        return 4
    if finish_position == 3:
        return 3
    if finish_position in (4, 5):
        return 2
    if finish_position in (6, 7, 8):
        return 1
    return 0


def extract_feature_importances(booster: lgb.Booster) -> list[FeatureImportanceItem]:
    """学習済み単一 LightGBM Booster から Gain 寄与率（%）降順の特徴量重要度リストを生成する。"""
    return extract_ensemble_feature_importances(booster)


def extract_ensemble_feature_importances(
    binary_booster: lgb.Booster,
    rank_booster: lgb.Booster | None = None,
    binary_weight: float = 1.0,
    rank_weight: float = 0.0,
) -> list[FeatureImportanceItem]:
    """二値分類および LambdaMART 両モデルの重み付き統合 Gain 寄与率（%）リストを生成する。"""
    b_gains = np.asarray(
        binary_booster.feature_importance(importance_type="gain"), dtype=np.float64
    )
    b_splits = np.asarray(
        binary_booster.feature_importance(importance_type="split"), dtype=np.int64
    )
    names = binary_booster.feature_name()

    b_total = float(np.sum(b_gains))
    b_pct = (b_gains / b_total * 100.0) if b_total > 0.0 else np.zeros_like(b_gains)

    if rank_booster is not None and rank_booster.num_feature() == len(names) and rank_weight > 0.0:
        r_gains = np.asarray(
            rank_booster.feature_importance(importance_type="gain"), dtype=np.float64
        )
        r_splits = np.asarray(
            rank_booster.feature_importance(importance_type="split"), dtype=np.int64
        )
        r_total = float(np.sum(r_gains))
        r_pct = (r_gains / r_total * 100.0) if r_total > 0.0 else np.zeros_like(r_gains)

        w_sum = max(binary_weight + rank_weight, 1e-9)
        wb = binary_weight / w_sum
        wr = rank_weight / w_sum
        blended_pct = wb * b_pct + wr * r_pct
        total_splits = b_splits + r_splits
    else:
        blended_pct = b_pct
        total_splits = b_splits

    items: list[FeatureImportanceItem] = []
    for name, pct_val, split_val in zip(names, blended_pct, total_splits, strict=True):
        items.append(
            FeatureImportanceItem(
                feature_name=name,
                label_ja=FEATURE_LABELS_JA.get(name, name),
                gain_pct=round(float(pct_val), 2),
                split_count=int(split_val),
            )
        )
    return sorted(items, key=lambda x: x.gain_pct, reverse=True)


def train_lightgbm_binary_model(
    features: np.ndarray,
    labels: np.ndarray,
    num_boost_round: int = 80,
    sample_weights: np.ndarray | None = None,
) -> lgb.Booster:
    """過去レース特徴量と1着フラグ (0/1) から正則化付き LightGBM 二値分類モデルを学習する。"""
    n_samples = int(features.shape[0])
    adaptive_min_leaf = max(2, min(200, n_samples // 150))
    train_set = lgb.Dataset(
        features,
        label=labels,
        weight=sample_weights,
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


def train_lightgbm_lambdarank_model(
    features: np.ndarray,
    relevance_labels: np.ndarray,
    group_sizes: list[int],
    num_boost_round: int = 80,
    sample_weights: np.ndarray | None = None,
) -> lgb.Booster:
    """レース単位のグループ化と着順関連度 (0..5) を用いて LambdaMART ランキングモデルを学習する。"""
    n_samples = int(features.shape[0])
    adaptive_min_leaf = max(2, min(200, n_samples // 150))
    rank_set = lgb.Dataset(
        features,
        label=np.asarray(relevance_labels, dtype=np.int32),
        group=group_sizes,
        weight=sample_weights,
        feature_name=list(FEATURE_NAMES),
    )
    params: dict[str, object] = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [1, 3],
        "label_gain": [0.0, 1.0, 2.5, 5.0, 8.0, 14.0],
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": adaptive_min_leaf,
        "lambda_l2": 10.0 if n_samples >= 500 else 0.0,
        "feature_fraction": 0.85 if n_samples >= 500 else 1.0,
        "num_threads": 1,
        "verbosity": -1,
        "seed": 142,
    }
    return lgb.train(params, rank_set, num_boost_round=num_boost_round)


def softmax_probabilities(logits: np.ndarray) -> np.ndarray:
    """数値安定性を確保したソフトマックス関数でレース内勝率合計を 1.0 に正規化する。"""
    shifted = logits - np.max(logits)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


class QuantitativePredictor:
    """二値分類 × LambdaMART アンサンブルスコア・単勝期待値・特徴量重要度を管理する予測器。"""

    def __init__(
        self,
        booster: lgb.Booster | None = None,
        model_path: Path | None = None,
        fund_alpha: float = 0.20,
        market_beta: float = 1.00,
        stern_gamma: float = 1.00,
        rank_booster: lgb.Booster | None = None,
        binary_weight: float = 1.0,
        rank_weight: float = 0.0,
        pure_logit_scale: float = 1.0,
        pure_stern_gamma: float = 1.0,
        val_ratio: float = 0.25,
        fund_alpha_cold: float | None = None,
        market_beta_cold: float | None = None,
    ) -> None:
        self._fund_alpha = fund_alpha
        self._market_beta = market_beta
        self._fund_alpha_cold = fund_alpha if fund_alpha_cold is None else fund_alpha_cold
        self._market_beta_cold = market_beta if market_beta_cold is None else market_beta_cold
        self._stern_gamma = stern_gamma
        self._binary_weight = binary_weight
        self._rank_weight = rank_weight
        self._pure_logit_scale = pure_logit_scale
        self._pure_stern_gamma = pure_stern_gamma
        self._val_ratio = val_ratio
        self._rank_booster: lgb.Booster | None = rank_booster

        if booster is not None:
            self._booster: lgb.Booster | None = booster
            if self._rank_booster is not None and self._rank_weight <= 0.0:
                self._binary_weight = 0.55
                self._rank_weight = 0.45
        elif model_path is not None and model_path.exists():
            loaded = lgb.Booster(model_file=str(model_path))
            if loaded.num_feature() in (36, len(FEATURE_NAMES)):
                self._booster = loaded
                rank_path = Path(f"{model_path}.rank.txt")
                if rank_path.exists():
                    loaded_rank = lgb.Booster(model_file=str(rank_path))
                    if loaded_rank.num_feature() in (36, len(FEATURE_NAMES)):
                        self._rank_booster = loaded_rank
                        self._binary_weight = 0.55
                        self._rank_weight = 0.45

                calib_path = Path(f"{model_path}.calib.json")
                if calib_path.exists():
                    calib_data = json.loads(calib_path.read_text(encoding="utf-8"))
                    self._fund_alpha = float(calib_data.get("fund_alpha", fund_alpha))
                    self._market_beta = float(calib_data.get("market_beta", market_beta))
                    self._fund_alpha_cold = float(
                        calib_data.get("fund_alpha_cold", self._fund_alpha)
                    )
                    self._market_beta_cold = float(
                        calib_data.get("market_beta_cold", self._market_beta)
                    )
                    self._stern_gamma = float(calib_data.get("stern_gamma", stern_gamma))
                    if "ensemble_binary_weight" in calib_data:
                        self._binary_weight = float(calib_data["ensemble_binary_weight"])
                    if "ensemble_rank_weight" in calib_data:
                        self._rank_weight = float(calib_data["ensemble_rank_weight"])
                    if "pure_logit_scale" in calib_data:
                        self._pure_logit_scale = float(calib_data["pure_logit_scale"])
                    if "pure_stern_gamma" in calib_data:
                        self._pure_stern_gamma = float(calib_data["pure_stern_gamma"])
                    else:
                        self._pure_stern_gamma = self._stern_gamma
                    if "val_ratio" in calib_data:
                        self._val_ratio = min(max(float(calib_data["val_ratio"]), 0.01), 0.80)
            else:
                self._booster = None
                self._rank_booster = None
        else:
            self._booster = None
            self._rank_booster = None

    @property
    def is_trained(self) -> bool:
        """学習済み LightGBM モデルがロードされているかを返す。"""
        return self._booster is not None

    @property
    def has_rank_model(self) -> bool:
        """LambdaMART ランキング学習モデルがアンサンブル有効かを返す。"""
        return self._rank_booster is not None and self._rank_weight > 0.0

    @property
    def stern_gamma(self) -> float:
        """現在適用されている2・3着条件付き確率の Stern 減衰係数 gamma を返す。"""
        return self._stern_gamma

    def stern_gamma_for_mode(self, mode: ScoreMode = "benter") -> float:
        """推論モード (benter / pure) に対応する Stern 減衰係数 gamma を返す。"""
        return self._pure_stern_gamma if mode == "pure" else self._stern_gamma

    @property
    def val_ratio(self) -> float:
        """モデル学習時にホールドアウトされた時系列検証比率 (val_ratio) を返す。"""
        return self._val_ratio

    @property
    def calibration_params(self) -> dict[str, float]:
        """現在適用されているアンサンブル重み・Pure温度係数・Benter係数・Stern減衰係数を返す。"""
        return {
            "ensemble_binary_weight": round(self._binary_weight, 4),
            "ensemble_rank_weight": round(self._rank_weight if self._rank_booster else 0.0, 4),
            "pure_logit_scale": round(self._pure_logit_scale, 4),
            "pure_stern_gamma": round(self._pure_stern_gamma, 4),
            "fund_alpha": round(self._fund_alpha, 4),
            "market_beta": round(self._market_beta, 4),
            "fund_alpha_cold": round(self._fund_alpha_cold, 4),
            "market_beta_cold": round(self._market_beta_cold, 4),
            "stern_gamma": round(self._stern_gamma, 4),
            "val_ratio": round(self._val_ratio, 4),
        }

    def get_feature_importances(self) -> list[FeatureImportanceItem]:
        """ロード済みアンサンブルモデルの特徴量重要度一覧を返す（未学習時は空リスト）。"""
        if self._booster is None:
            return []
        return extract_ensemble_feature_importances(
            binary_booster=self._booster,
            rank_booster=self._rank_booster,
            binary_weight=self._binary_weight,
            rank_weight=self._rank_weight,
        )

    def score_fundamental_probs(self, entries: list[HorseEntry]) -> tuple[np.ndarray, np.ndarray]:
        """市場オッズを一切使用しない純粋MLアンサンブルの勝率ベクトルと生ロジットを返す。"""
        features = build_feature_matrix(entries)
        if self._booster is None:
            speed_z = features[:, 1]
            last3f_z = features[:, 3]
            weight_diff = features[:, 5]
            raw_logits = 0.60 * speed_z + 0.30 * last3f_z + 0.10 * weight_diff
            return softmax_probabilities(raw_logits), raw_logits

        eps = 1e-6
        b_feats = features[:, : self._booster.num_feature()]
        raw_bin = np.asarray(self._booster.predict(b_feats), dtype=np.float64)
        clipped = np.clip(raw_bin, eps, 1.0 - eps)
        bin_probs = clipped / np.sum(clipped)
        bin_log = np.log(bin_probs + eps)

        if self._rank_booster is not None and self._rank_weight > 0.0:
            r_feats = features[:, : self._rank_booster.num_feature()]
            raw_rank = np.asarray(self._rank_booster.predict(r_feats), dtype=np.float64)
            rank_z = (raw_rank - np.mean(raw_rank)) / (np.std(raw_rank) + 1e-6)
            fund_logits = self._binary_weight * bin_log + self._rank_weight * rank_z
            return softmax_probabilities(fund_logits), fund_logits

        raw_logits = np.log(clipped / (1.0 - clipped))
        return bin_probs, raw_logits

    def score_pure_probs(self, entries: list[HorseEntry]) -> tuple[np.ndarray, np.ndarray]:
        """市場オッズを一切参照せず、温度スケーリング較正済みの純粋ML勝率と生ロジットを返す。"""
        fund_probs, raw_logits = self.score_fundamental_probs(entries)
        if self._booster is None:
            return fund_probs, raw_logits
        scaled_logits = self._pure_logit_scale * raw_logits
        return softmax_probabilities(scaled_logits), raw_logits

    def score_race(
        self,
        entries: list[HorseEntry],
        mode: ScoreMode = "benter",
    ) -> list[ScoredHorse]:
        """出走馬の推定勝率・純粋ML評価・市場乖離度を算出し、期待値の降順で返却する。

        mode="pure" の場合は勝率算出から市場オッズを100%遮断し、純粋ML勝率を win_prob とする。
        mode="benter" の場合は純粋ML勝率と市場オッズ暗示確率を Benter ロジット統合する。
        """
        pure_probs, raw_logits = self.score_pure_probs(entries)

        if mode == "pure" or self._booster is None:
            win_probs = pure_probs
        else:
            eps = 1e-6
            maturity = compute_race_history_maturity(entries)
            eff_alpha = maturity * self._fund_alpha + (1.0 - maturity) * self._fund_alpha_cold
            eff_beta = maturity * self._market_beta + (1.0 - maturity) * self._market_beta_cold
            inv_odds = np.array([1.0 / max(e.odds, 1.01) for e in entries], dtype=np.float64)
            market_probs = inv_odds / np.sum(inv_odds)
            blended_log = eff_alpha * np.log(pure_probs + eps) + eff_beta * np.log(
                market_probs + eps
            )
            win_probs = softmax_probabilities(blended_log)

        pure_order = sorted(
            range(len(entries)),
            key=lambda i: (-float(pure_probs[i]), entries[i].horse_number),
        )
        pure_rank_by_idx = {idx: rank + 1 for rank, idx in enumerate(pure_order)}

        market_order = sorted(
            range(len(entries)),
            key=lambda i: (entries[i].odds, entries[i].horse_number),
        )
        market_rank_by_idx = {idx: rank + 1 for rank, idx in enumerate(market_order)}

        scored: list[ScoredHorse] = []
        for idx, (entry, raw_val, prob, p_pure) in enumerate(
            zip(entries, raw_logits, win_probs, pure_probs, strict=True)
        ):
            prob_f = float(prob)
            pure_f = float(p_pure)
            p_rank = pure_rank_by_idx[idx]
            m_rank = market_rank_by_idx[idx]
            ev = prob_f * entry.odds
            scored.append(
                ScoredHorse(
                    horse_number=entry.horse_number,
                    horse_name=entry.horse_name,
                    odds=entry.odds,
                    raw_score=round(float(raw_val), 4),
                    win_prob=round(prob_f, 4),
                    expected_value=round(ev, 4),
                    pure_win_prob=round(pure_f, 4),
                    pure_rank=p_rank,
                    market_rank=m_rank,
                    rank_divergence=m_rank - p_rank,
                )
            )

        return sorted(
            scored,
            key=lambda item: (item.expected_value, item.pure_win_prob),
            reverse=True,
        )
