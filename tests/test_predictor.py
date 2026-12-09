"""LightGBM 定量予測器・レース内相対特徴量・時系列学習パイプラインのテスト。"""

from __future__ import annotations

from pathlib import Path

import pytest

from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.ml.predictor import (
    FEATURE_NAMES,
    QuantitativePredictor,
    build_feature_matrix,
    finish_position_to_relevance,
)
from keiba_ai.ml.trainer import train_and_evaluate_from_races

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_entries.csv"
HIST_CSV = Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_historical_results.csv"


def test_cold_start_quantitative_scoring_and_features() -> None:
    """26次元展開統合特徴量の生成および未学習時の勝率正規化・EV降順ソートを検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        repo.ingest_csv(SAMPLE_CSV)
        entries = repo.get_race_entries("202612270611")
    finally:
        repo.close()

    matrix = build_feature_matrix(entries)
    assert matrix.shape == (6, len(FEATURE_NAMES))

    predictor = QuantitativePredictor()
    assert predictor.is_trained is False
    scored = predictor.score_race(entries)

    assert len(scored) == 6
    total_prob = sum(item.win_prob for item in scored)
    assert total_prob == pytest.approx(1.0, abs=1e-3)

    evs = [item.expected_value for item in scored]
    assert evs == sorted(evs, reverse=True)


def test_time_split_trainer_and_model_persistence(tmp_path: Path) -> None:
    """過去確定レースからの時系列分割学習・モデル保存・再読込推論を検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        repo.ingest_csv(HIST_CSV)
        completed = repo.get_completed_races()
        sample_entries = completed["202610010511"]
    finally:
        repo.close()

    model_file = tmp_path / "lgbm_test.txt"
    _, metrics = train_and_evaluate_from_races(
        completed_races=completed,
        val_ratio=0.25,
        num_boost_round=30,
        model_out_path=model_file,
    )

    assert model_file.exists()
    assert metrics.num_train_races == 6
    assert metrics.num_val_races == 2
    assert 0.0 <= metrics.val_top1_accuracy <= 1.0
    assert len(FEATURE_NAMES) == 26
    assert len(metrics.feature_importances) == len(FEATURE_NAMES)
    assert sum(item.gain_pct for item in metrics.feature_importances) == pytest.approx(
        100.0, abs=0.2
    )

    reloaded_predictor = QuantitativePredictor(model_path=model_file)
    assert reloaded_predictor.is_trained is True
    assert reloaded_predictor.has_rank_model is True
    assert Path(f"{model_file}.rank.txt").exists()
    assert 0.0 <= metrics.val_ndcg_at_3 <= 1.0
    assert 0.0 <= metrics.val_pure_ml_top1_accuracy <= 1.0
    assert metrics.ensemble_rank_weight > 0.0
    assert len(reloaded_predictor.get_feature_importances()) == len(FEATURE_NAMES)
    fund_probs, _ = reloaded_predictor.score_fundamental_probs(sample_entries)
    assert float(fund_probs.sum()) == pytest.approx(1.0, abs=1e-5)
    scored = reloaded_predictor.score_race(sample_entries)
    assert sum(item.win_prob for item in scored) == pytest.approx(1.0, abs=1e-3)


def test_relevance_grade_monotonicity() -> None:
    """LambdaMART 着順関連度ラベルの単調減少特性を検証する。"""
    assert (
        finish_position_to_relevance(1)
        > finish_position_to_relevance(2)
        > finish_position_to_relevance(3)
        > finish_position_to_relevance(4)
        > finish_position_to_relevance(7)
        > finish_position_to_relevance(12)
        == 0
    )
    assert finish_position_to_relevance(None) == 0
