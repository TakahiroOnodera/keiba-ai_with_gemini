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
    assert len(FEATURE_NAMES) == 34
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


def test_venue_tightness_moisture_and_rail_bias_features() -> None:
    """開催場形状（中山 vs 東京）・芝ダ・馬場含水悪化度・内枠先行バイアスの抽出を検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        repo.ingest_csv(SAMPLE_CSV)
        中山_entries = repo.get_race_entries("202612270611")
    finally:
        repo.close()

    mat_nakayama = build_feature_matrix(中山_entries)
    idx_turf = FEATURE_NAMES.index("is_turf")
    idx_moist = FEATURE_NAMES.index("track_moisture_code")
    idx_tight = FEATURE_NAMES.index("course_tightness")
    idx_rail = FEATURE_NAMES.index("inside_rail_advantage")

    # 中山芝2500m (良): 芝=1.0, 良=0.0, 小回り度=1.0, 最内1番の方が大外6番より内枠バイアス大
    assert float(mat_nakayama[0, idx_turf]) == 1.0
    assert float(mat_nakayama[0, idx_moist]) == 0.0
    assert float(mat_nakayama[0, idx_tight]) == 1.0
    assert float(mat_nakayama[0, idx_rail]) > float(mat_nakayama[-1, idx_rail])

    tokyo_mud = [
        e.model_copy(update={"course": "東京ダ1600m", "track_condition": "不良"})
        for e in 中山_entries
    ]
    mat_tokyo = build_feature_matrix(tokyo_mud)
    assert float(mat_tokyo[0, idx_turf]) == 0.0
    assert float(mat_tokyo[0, idx_moist]) == 3.0
    assert float(mat_tokyo[0, idx_tight]) == 0.0


def test_pure_ml_mode_strict_odds_invariance_and_divergence(tmp_path: Path) -> None:
    """Pure ML モードの勝率・順位がオッズ変動に対し完全不変であることを検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        repo.ingest_csv(HIST_CSV)
        completed = repo.get_completed_races()
        sample_entries = completed["202610010511"]
    finally:
        repo.close()

    model_file = tmp_path / "lgbm_pure.txt"
    train_and_evaluate_from_races(
        completed_races=completed,
        val_ratio=0.25,
        num_boost_round=25,
        model_out_path=model_file,
    )
    predictor = QuantitativePredictor(model_path=model_file)

    scored_pure_a = {s.horse_number: s for s in predictor.score_race(sample_entries, mode="pure")}
    # 1番の単勝オッズを 1.2倍 → 120.0倍へ極端に変更しても Pure ML 勝率・順位は一切変化しない
    mutated_entries = [
        e.model_copy(update={"odds": 120.0 if idx == 0 else 2.0 + idx})
        for idx, e in enumerate(sample_entries)
    ]
    scored_pure_b = {s.horse_number: s for s in predictor.score_race(mutated_entries, mode="pure")}
    scored_benter_b = {
        s.horse_number: s for s in predictor.score_race(mutated_entries, mode="benter")
    }

    target_num = sample_entries[0].horse_number
    assert scored_pure_a[target_num].win_prob == scored_pure_b[target_num].win_prob
    assert scored_pure_a[target_num].pure_win_prob == scored_pure_b[target_num].pure_win_prob
    assert scored_pure_a[target_num].pure_rank == scored_pure_b[target_num].pure_rank
    assert scored_pure_b[target_num].market_rank == len(mutated_entries)
    assert (
        scored_pure_b[target_num].rank_divergence
        == scored_pure_b[target_num].market_rank - scored_pure_b[target_num].pure_rank
    )
    # 一方 Benter モードではオッズ 120倍の市場情報を取り込むため純粋ML勝率より低く補正される
    assert scored_benter_b[target_num].win_prob != scored_pure_b[target_num].win_prob


def test_class_and_shock_features_extraction() -> None:
    """鞍上強化・距離短縮×先行シナジー・前走競走格差の34次元特徴量抽出を検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        repo.ingest_csv(SAMPLE_CSV)
        base_entries = repo.get_race_entries("202612270611")
    finally:
        repo.close()

    shocked = [
        base_entries[0].model_copy(
            update={
                "jockey_win_rate_delta": 0.14,
                "distance_change_m": -400.0,
                "prev_class_diff": 2.0,
            }
        ),
        *base_entries[1:],
    ]
    mat = build_feature_matrix(shocked)
    assert mat.shape[1] == 34
    idx_jd = FEATURE_NAMES.index("jockey_win_rate_delta")
    idx_dk = FEATURE_NAMES.index("distance_change_km")
    idx_cd = FEATURE_NAMES.index("prev_class_diff")
    idx_sf = FEATURE_NAMES.index("shortening_front_synergy")

    assert float(mat[0, idx_jd]) == pytest.approx(0.14)
    assert float(mat[0, idx_dk]) == pytest.approx(-0.4)
    assert float(mat[0, idx_cd]) == pytest.approx(2.0)
    assert float(mat[0, idx_sf]) > 0.0
