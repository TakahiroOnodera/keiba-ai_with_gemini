"""連勝式実オッズ・券種間オッズ歪み検知および実戦ベット台帳・自動精算の統合テスト。"""

from __future__ import annotations

import json
from pathlib import Path

from keiba_ai.__main__ import run_cli
from keiba_ai.config import Settings
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import parse_exotic_odds_html, parse_exotic_odds_spec
from keiba_ai.web.server import DashboardApp

SAMPLE_SHUTUBA_HTML = (
    Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_shutuba.html"
)
SAMPLE_RESULT_HTML = (
    Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_race_result.html"
)


def test_parse_exotic_odds_spec_and_html_conservative_lower_bound() -> None:
    """範囲オッズの下限値採用・順不同正規化および HTML オッズ表抽出を検証する。"""
    recs = parse_exotic_odds_spec(
        race_id="202612280611",
        spec="馬連 4-1 = 14.8, ワイド1-4=3.9-4.6, 複勝4=2.1 - 2.9, 三連単4→1→2=85.4",
    )
    by_key = {(r.bet_type, r.combination): r.odds for r in recs}
    assert by_key[("馬連", "1-4")] == 14.8
    assert by_key[("ワイド", "1-4")] == 3.9
    assert by_key[("複勝", "4")] == 2.1
    assert by_key[("三連単", "4-1-2")] == 85.4

    odds_html = """
    <html><body>
      <table>
        <tr><th>組合せ</th><th>オッズ</th></tr>
        <tr><td>1 - 4</td><td>5.2 - 6.1</td></tr>
        <tr><td>2 - 4</td><td>9.5 - 11.0</td></tr>
      </table>
    </body></html>
    """
    html_recs = parse_exotic_odds_html(
        odds_html,
        race_id="202612280611",
        default_bet_type="ワイド",
    )
    assert len(html_recs) == 2
    assert html_recs[0].combination == "1-4"
    assert html_recs[0].odds == 5.2


def test_real_odds_mispricing_and_ledger_auto_settlement_e2e(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    """実オッズ歪み検知 -> 購入シート台帳記録 -> 確定結果取込での自動精算を検証する。"""
    db_file = tmp_path / "ledger_e2e.duckdb"
    if hasattr(monkeypatch, "setenv"):
        monkeypatch.setenv("KEIBA_DUCKDB_PATH", str(db_file))

    # 1. 共同通信杯サンプルと同じ馬番 (1,4) を含む事前出馬表を race_id=202602150511 で登録
    run_cli(["import-html", "--html", str(SAMPLE_SHUTUBA_HTML), "--race-id", "202602150511"])

    repo = RaceDataRepository(db_path=db_file)
    app = DashboardApp(
        settings=Settings(duckdb_path=db_file), repository=repo, auto_seed_samples=False
    )
    try:
        # 2. 連勝式実オッズ（馬連1-4=25.0倍・ワイド1-4=12.0倍の割安歪みオッズ）を API 経由で登録
        mo_code, _, mo_json = app.handle_post(
            "/api/market-odds",
            {
                "race_id": "202602150511",
                "odds_spec": "馬連1-4=25.0, ワイド1-4=12.0-14.5, 単勝4=19.0",
            },
        )
        assert mo_code == 200
        assert json.loads(mo_json)["ingested_market_odds"] == 3

        pr_code, _, pr_json = app.handle_post(
            "/api/predict",
            {"race_id": "202602150511", "dry_run": True, "score_mode": "benter"},
        )
        assert pr_code == 200
        pr_data = json.loads(pr_json)
        matched_q = [
            c
            for c in pr_data["top_exotic_candidates"]
            if c["bet_type"] == "馬連" and c["horse_numbers"] == [1, 4]
        ]
        assert len(matched_q) == 1
        assert matched_q[0]["market_odds"] == 25.0
        assert matched_q[0]["mispricing_ratio"] is not None

        # 3. 100円単位購入シートを取得し、実オッズ採用を確認して実戦台帳へロック記録
        pf_code, _, pf_json = app.handle_post(
            "/api/portfolio",
            {"race_id": "202602150511", "total_budget": 4_000, "mode": "kelly"},
        )
        assert pf_code == 200
        pf_sheet = json.loads(pf_json)
        assert any(it["odds_source"] == "real" for it in pf_sheet["items"])

        rec_code, _, rec_json = app.handle_post(
            "/api/ledger/record",
            {"sheet": pf_sheet, "score_mode": "benter"},
        )
        assert rec_code == 200
        assert json.loads(rec_json)["recorded_tickets"] >= 1

        # 結果確定前は全件 pending 状態であること
        lg_pre_code, _, lg_pre_json = app.handle_get("/api/ledger")
        assert lg_pre_code == 200
        lg_pre = json.loads(lg_pre_json)
        assert lg_pre["pending_bets"] >= 1
        assert lg_pre["settled_bets"] == 0
        assert lg_pre["pending_stake_yen"] == 4_000
    finally:
        app.close()

    # 4. レース終了後に確定結果 HTML を取込 -> 台帳が自動精算されることを検証
    run_cli(["import-result-html", "--html", str(SAMPLE_RESULT_HTML), "--race-id", "202602150511"])

    lg_post = json.loads(run_cli(["ledger-status"]))
    assert lg_post["pending_bets"] == 0
    assert lg_post["settled_bets"] >= 1
    assert lg_post["total_staked_yen"] == 4_000
    assert lg_post["hits"] >= 1
    assert lg_post["total_return_yen"] > 0
    assert len(lg_post["by_mode"]) == 1
    assert lg_post["by_mode"][0]["mode_key"] == "benter"
    assert len(lg_post["equity_curve"]) == 1


def test_out_of_order_pit_rebuild_and_custom_val_ratio(tmp_path: Path) -> None:
    """逆順バックフィル後の PIT 一括再構築と train --val-ratio の検証境界同期を検証する。"""
    db_file = tmp_path / "pit_rebuild.duckdb"
    model_file = tmp_path / "custom_lgbm.txt"

    # 1. 新しい日付 (202612010511) を先に取込 -> 時点では過去走0件のため speed_index=88.0
    run_cli(
        [
            "--db",
            str(db_file),
            "import-result-html",
            "--html",
            str(SAMPLE_RESULT_HTML),
            "--race-id",
            "202612010511",
        ]
    )
    repo = RaceDataRepository(db_path=db_file)
    try:
        before_entries = repo.get_race_entries("202612010511")
        assert all(abs(e.speed_index - 88.0) < 1e-6 for e in before_entries)
    finally:
        repo.close()

    # 2. 後から過去レース (202610150511) を逆順バックフィルし、rebuild-features を実行
    run_cli(
        [
            "--db",
            str(db_file),
            "import-result-html",
            "--html",
            str(SAMPLE_RESULT_HTML),
            "--race-id",
            "202610150511",
        ]
    )
    rb_out = json.loads(run_cli(["--db", str(db_file), "rebuild-features", "--since", "20261001"]))
    assert rb_out["rebuilt_races"] == 2
    assert rb_out["matched_horses"] >= 4

    repo2 = RaceDataRepository(db_path=db_file)
    try:
        earlier_entries = repo2.get_race_entries("202610150511")
        later_entries = repo2.get_race_entries("202612010511")
        # 先行レースはリークゼロ（過去走なし 88.0）、後続レースは実績テレメトリ反映済み
        assert all(abs(e.speed_index - 88.0) < 1e-6 for e in earlier_entries)
        assert any(abs(e.speed_index - 88.0) > 0.5 for e in later_entries)
    finally:
        repo2.close()

    # 3. カスタム --val-ratio 0.20 がモデル較正 JSON と backtest に引き継がれること
    train_out = json.loads(
        run_cli(
            [
                "--db",
                str(db_file),
                "train",
                "--rounds",
                "15",
                "--val-ratio",
                "0.20",
                "--model-out",
                str(model_file),
            ]
        )
    )
    assert train_out["num_val_races"] >= 1
    fi_out = json.loads(run_cli(["feature-importance", "--model-file", str(model_file)]))
    assert abs(fi_out["calibration"]["val_ratio"] - 0.20) < 1e-4

    bt_val = json.loads(
        run_cli(
            [
                "--db",
                str(db_file),
                "backtest",
                "--skip-ingest",
                "--split",
                "val",
                "--model-file",
                str(model_file),
            ]
        )
    )
    assert bt_val["total_races"] == train_out["num_val_races"]
