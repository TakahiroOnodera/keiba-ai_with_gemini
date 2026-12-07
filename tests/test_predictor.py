"""LightGBM 定量予測器および特徴量生成のユニットテスト。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.ml.predictor import (
    QuantitativePredictor,
    build_feature_matrix,
    train_lightgbm_binary_model,
)

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_entries.csv"


def test_cold_start_quantitative_scoring() -> None:
    """未学習時のベースライン推論で勝率合計が 1.0 かつ期待値降順となることを検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        repo.ingest_csv(SAMPLE_CSV)
        entries = repo.get_race_entries("202612270611")
    finally:
        repo.close()

    predictor = QuantitativePredictor()
    scored = predictor.score_race(entries)

    assert len(scored) == 6
    total_prob = sum(item.win_prob for item in scored)
    assert total_prob == pytest.approx(1.0, abs=1e-3)

    evs = [item.expected_value for item in scored]
    assert evs == sorted(evs, reverse=True)


def test_lightgbm_trained_booster_scoring() -> None:
    """学習済み LightGBM Booster を注入した推論フローを検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        repo.ingest_csv(SAMPLE_CSV)
        entries = repo.get_race_entries("202612270611")
    finally:
        repo.close()

    base_features = build_feature_matrix(entries)
    # 合成学習データ（3レース分 = 18サンプル）を構築して LightGBM 二値分類を学習
    train_x = np.vstack([base_features, base_features, base_features])
    train_y = np.array([0, 0, 1, 0, 1, 0] * 3, dtype=np.float64)

    booster = train_lightgbm_binary_model(train_x, train_y, num_boost_round=15)
    predictor = QuantitativePredictor(booster=booster)
    scored = predictor.score_race(entries)

    assert len(scored) == 6
    assert sum(item.win_prob for item in scored) == pytest.approx(1.0, abs=1e-3)
    assert all(item.expected_value > 0.0 for item in scored)
