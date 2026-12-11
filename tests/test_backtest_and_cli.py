"""ROI バックテストシミュレーターおよび統合 CLI サブコマンドのテスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from keiba_ai.__main__ import run_cli
from keiba_ai.backtest.simulator import compute_kelly_stake, run_backtest, run_exotic_backtest
from keiba_ai.backtest.walk_forward import run_walk_forward_backtest
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.ml.predictor import QuantitativePredictor

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_entries.csv"
HIST_CSV = Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_historical_results.csv"
PAYOUTS_CSV = (
    Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_historical_payouts.csv"
)


def test_kelly_stake_calculation_rules() -> None:
    """ケリー基準の100円単位丸め・マイナス期待値見送り・上限キャップを検証する。"""
    # 期待値マイナス (0.10 * 5.0 = 0.50 < 1.0) の場合は賭け金 0 円
    assert compute_kelly_stake(win_prob=0.10, odds=5.0, bankroll=100_000) == 0

    # プラス期待値かつ上限キャップ 5% (100,000 * 0.05 = 5,000円) 以下に制御されること
    stake = compute_kelly_stake(
        win_prob=0.50,
        odds=4.0,
        bankroll=100_000,
        kelly_fraction=0.50,
        max_bet_fraction=0.05,
    )
    assert stake == 5_000
    assert stake % 100 == 0


def test_backtest_flat_and_kelly_execution() -> None:
    """確定結果データに対する定額・ケリー双方のバックテスト集計整合性を検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        repo.ingest_csv(HIST_CSV)
        completed = repo.get_completed_races()
    finally:
        repo.close()

    predictor = QuantitativePredictor()
    flat_report = run_backtest(
        completed_races=completed,
        predictor=predictor,
        min_expected_value=1.05,
        strategy="flat",
        flat_stake=1_000,
    )
    assert flat_report.total_races == 8
    assert flat_report.total_bets > 0
    assert flat_report.total_staked == flat_report.total_bets * 1_000
    assert flat_report.net_profit == flat_report.total_return - flat_report.total_staked

    kelly_report = run_backtest(
        completed_races=completed,
        predictor=predictor,
        min_expected_value=1.05,
        strategy="kelly",
    )
    assert kelly_report.total_races == 8
    assert kelly_report.total_staked % 100 == 0


def test_cli_train_backtest_and_predict_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI の train -> backtest -> predict (--dry-run) 一連フローを検証する。"""
    temp_db = tmp_path / "cli_test.duckdb"
    temp_model = tmp_path / "cli_lgbm.txt"
    monkeypatch.setenv("KEIBA_DUCKDB_PATH", str(temp_db))

    train_json = run_cli(
        ["train", "--csv", str(HIST_CSV), "--model-out", str(temp_model), "--rounds", "20"]
    )
    train_data = json.loads(train_json)
    assert train_data["num_train_races"] == 6
    assert temp_model.exists()

    bt_json = run_cli(
        [
            "backtest",
            "--csv",
            str(HIST_CSV),
            "--model-file",
            str(temp_model),
            "--strategy",
            "flat",
        ]
    )
    bt_data = json.loads(bt_json)
    assert bt_data["total_races"] == 8

    # サブコマンド省略時の後方互換ドライランも検証
    pred_json = run_cli(
        [
            "--csv",
            str(SAMPLE_CSV),
            "--race-id",
            "202612270611",
            "--model-file",
            str(temp_model),
            "--dry-run",
        ]
    )
    pred_data = json.loads(pred_json)
    assert pred_data["race_id"] == "202612270611"
    assert len(pred_data["scored_horses"]) == 6


def test_exotic_multi_ticket_backtest_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """公式確定払戻テーブルを用いた複合馬券バックテストおよび backtest-exotic CLI を検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        repo.ingest_csv(HIST_CSV)
        ingested_payouts = repo.ingest_bulk_payouts_csv(PAYOUTS_CSV)
        assert ingested_payouts > 0
        completed = repo.get_completed_races()
        payout_lookup = repo.get_payout_lookup()
    finally:
        repo.close()

    predictor = QuantitativePredictor(stern_gamma=0.75)
    report = run_exotic_backtest(
        completed_races=completed,
        payout_lookup=payout_lookup,
        predictor=predictor,
        bet_types=["単勝", "複勝", "ワイド", "馬連", "三連複"],
        min_expected_value=1.02,
        strategy="flat",
        flat_stake=1_000,
    )
    assert report.total_races == 8
    assert report.payout_matched_races == 8
    assert report.stern_gamma == pytest.approx(0.75, abs=1e-4)
    assert report.total_bets == sum(b.total_bets for b in report.breakdown_by_type)
    assert report.total_staked == sum(b.total_staked for b in report.breakdown_by_type)
    assert report.total_return == sum(b.total_return for b in report.breakdown_by_type)
    assert report.net_profit == report.total_return - report.total_staked

    temp_db = tmp_path / "exotic_cli.duckdb"
    monkeypatch.setenv("KEIBA_DUCKDB_PATH", str(temp_db))
    cli_json = run_cli(
        [
            "backtest-exotic",
            "--csv",
            str(HIST_CSV),
            "--payouts-csv",
            str(PAYOUTS_CSV),
            "--split",
            "all",
            "--strategy",
            "kelly",
            "--stern-gamma",
            "0.80",
        ]
    )
    cli_data = json.loads(cli_json)
    assert cli_data["payout_matched_races"] == 8
    assert cli_data["stern_gamma"] == pytest.approx(0.80, abs=1e-4)


def test_expanding_window_walk_forward_backtest_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expanding-Window ウォークフォワード検証の時系列非重複性・累積学習拡大・CLI を検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        repo.ingest_csv(HIST_CSV)
        repo.ingest_bulk_payouts_csv(PAYOUTS_CSV)
        completed = repo.get_completed_races()
        payout_lookup = repo.get_payout_lookup()
    finally:
        repo.close()

    wf = run_walk_forward_backtest(
        completed_races=completed,
        payout_lookup=payout_lookup,
        num_folds=3,
        initial_train_ratio=0.40,
        num_boost_round=15,
        min_expected_value=1.02,
        strategy="flat",
    )
    assert wf.num_folds == 3
    assert wf.total_available_races == 8
    assert wf.total_evaluated_races == sum(f.test_races for f in wf.folds)
    # 累積学習ウィンドウが Fold ごとに厳密拡大し、テスト期間が時系列で非重複であること
    assert wf.folds[0].train_races < wf.folds[1].train_races < wf.folds[2].train_races
    assert wf.folds[0].period_end_race_id < wf.folds[1].period_start_race_id
    assert wf.folds[1].period_end_race_id < wf.folds[2].period_start_race_id

    temp_db = tmp_path / "wf_cli.duckdb"
    monkeypatch.setenv("KEIBA_DUCKDB_PATH", str(temp_db))
    wf_cli = json.loads(
        run_cli(
            [
                "walk-forward",
                "--csv",
                str(HIST_CSV),
                "--payouts-csv",
                str(PAYOUTS_CSV),
                "--folds",
                "2",
                "--rounds",
                "12",
                "--strategy",
                "kelly",
            ]
        )
    )
    assert wf_cli["num_folds"] == 2
    assert len(wf_cli["folds"]) == 2
