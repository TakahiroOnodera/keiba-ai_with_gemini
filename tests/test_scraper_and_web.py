"""出馬表 HTML パーサー（EUC-JP/UTF-8）および Web クオンツダッシュボードのテスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from keiba_ai.__main__ import run_cli
from keiba_ai.config import Settings
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import (
    RateLimitedHtmlFetcher,
    decode_race_html,
    parse_shutuba_html,
    parse_shutuba_html_file,
)
from keiba_ai.schemas import RunningStyle
from keiba_ai.web.server import DashboardApp

SAMPLE_HTML = Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_shutuba.html"
SAMPLE_RESULT_HTML = (
    Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_race_result.html"
)


def test_parse_sample_shutuba_html_and_euc_jp_decoding() -> None:
    """サンプル出馬表 HTML の抽出および EUC-JP エンコードバイト列の自動判別を検証する。"""
    entries = parse_shutuba_html_file(SAMPLE_HTML, race_id="202612280611")
    assert len(entries) == 4
    assert entries[0].race_name == "ホープフルSサンプル"
    assert entries[0].course == "中山芝2000m"
    assert entries[0].track_condition == "良"
    assert entries[0].running_style == RunningStyle.LEAD
    assert entries[3].running_style == RunningStyle.CLOSER
    assert entries[3].odds == 18.6

    # 国内競馬サイトで一般的な EUC-JP バイト列のデコード・パース検証
    euc_bytes = SAMPLE_HTML.read_text(encoding="utf-8").encode("euc_jp")
    decoded = decode_race_html(euc_bytes)
    euc_entries = parse_shutuba_html(decoded, race_id="202612280612")
    assert len(euc_entries) == 4
    assert euc_entries[1].horse_name == "マジックサンズ風"


def test_rate_limited_fetcher_guardrails() -> None:
    """レート制限フェッチャーの最小間隔バリデーションおよび不正スキーム拒否を検証する。"""
    with pytest.raises(ValueError, match="1.0 秒以上"):
        RateLimitedHtmlFetcher(min_interval_sec=0.2)

    fetcher = RateLimitedHtmlFetcher(min_interval_sec=1.5)
    with pytest.raises(ValueError, match="http:// または https://"):
        fetcher.fetch_and_parse("file:///etc/passwd", race_id="20260000")


def test_dashboard_app_routes_and_cli_extensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Web ダッシュボードの全 REST エンドポイントおよび import-html / dutching CLI を検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    app = DashboardApp(
        settings=Settings(),
        repository=repo,
        auto_seed_samples=True,
    )
    try:
        status, ctype, html_body = app.handle_get("/")
        assert status == 200
        assert "text/html" in ctype
        assert "Keiba AI with Gemini" in html_body

        r_status, _, races_json = app.handle_get("/api/races")
        assert r_status == 200
        races_data = json.loads(races_json)
        assert len(races_data["races"]) >= 9  # サンプル出馬表 + 過去8R + HTMLサンプル

        p_status, _, pred_json = app.handle_post(
            "/api/predict",
            {"race_id": "202612280611", "dry_run": True},
        )
        assert p_status == 200
        pred_data = json.loads(pred_json)
        assert pred_data["race_name"] == "ホープフルSサンプル"
        assert pred_data["score_mode"] == "benter"
        assert len(pred_data["top_exotic_candidates"]) > 0

        pp_status, _, pred_pure_json = app.handle_post(
            "/api/predict",
            {"race_id": "202612280611", "dry_run": True, "score_mode": "pure"},
        )
        assert pp_status == 200
        pred_pure_data = json.loads(pred_pure_json)
        assert pred_pure_data["score_mode"] == "pure"
        assert "pure_rank" in pred_pure_data["scored_horses"][0]
        assert "rank_divergence" in pred_pure_data["scored_horses"][0]

        d_status, _, dutch_json = app.handle_post(
            "/api/dutching",
            {"ticket_odds": {"馬連1-4": 8.0, "ワイド1-4": 3.5}, "total_budget": 5_000},
        )
        assert d_status == 200
        dutch_data = json.loads(dutch_json)
        assert dutch_data["synthetic_odds"] > 2.0

        bt_status, _, bt_json = app.handle_get("/api/backtest?strategy=kelly")
        assert bt_status == 200
        assert json.loads(bt_json)["total_races"] == 8

        btp_status, _, btp_json = app.handle_get("/api/backtest?strategy=kelly&score_mode=pure")
        assert btp_status == 200
        assert json.loads(btp_json)["score_mode"] == "pure"

        bte_status, _, bte_json = app.handle_get("/api/backtest-exotic?strategy=kelly")
        assert bte_status == 200
        bte_data = json.loads(bte_json)
        assert bte_data["payout_matched_races"] == 8
        assert len(bte_data["breakdown_by_type"]) == 5

        fi_status, _, fi_json = app.handle_get("/api/feature-importance")
        assert fi_status == 200
        assert "features" in json.loads(fi_json)

        wf_status, _, wf_json = app.handle_get("/api/walk-forward?strategy=kelly&folds=2")
        assert wf_status == 200
        wf_data = json.loads(wf_json)
        assert wf_data["num_folds"] == 2
        assert len(wf_data["folds"]) == 2
        assert wf_data["total_evaluated_races"] > 0

        pf_status, _, pf_json = app.handle_post(
            "/api/portfolio",
            {"race_id": "202612280611", "total_budget": 5_000, "mode": "kelly", "max_tickets": 4},
        )
        assert pf_status == 200
        pf_data = json.loads(pf_json)
        assert pf_data["allocated_total"] == 5_000
        assert len(pf_data["items"]) >= 1
        assert all(it["stake_yen"] >= 100 and it["stake_yen"] % 100 == 0 for it in pf_data["items"])

        # Gemini 推奨チケット付き pipeline_result を渡した際の gemini 配分モード検証
        pred_with_strategy = dict(pred_data)
        pred_with_strategy["strategy"] = {
            "race_id": "202612280611",
            "pace_analysis": "先行有利のミドルペース想定",
            "top_pick_horse_number": 1,
            "value_pick_horse_numbers": [2, 4],
            "risk_factors": ["出遅れリスク"],
            "tickets": [
                {
                    "bet_type": "単勝",
                    "horse_numbers": [1],
                    "allocation_pct": 60,
                    "rationale": "本命",
                },
                {
                    "bet_type": "馬連",
                    "horse_numbers": [1, 2],
                    "allocation_pct": 40,
                    "rationale": "本線",
                },
            ],
        }
        pfg_status, _, pfg_json = app.handle_post(
            "/api/portfolio",
            {
                "race_id": "202612280611",
                "total_budget": 3_000,
                "mode": "gemini",
                "pipeline_result": pred_with_strategy,
            },
        )
        assert pfg_status == 200
        pfg_data = json.loads(pfg_json)
        assert pfg_data["mode"] == "gemini"
        assert pfg_data["allocated_total"] == 3_000
        assert [it["stake_yen"] for it in pfg_data["items"]] == [1_800, 1_200]
    finally:
        app.close()

    # CLI の import-html -> predict (--skip-ingest --dry-run) & dutching サブコマンド検証
    temp_db = tmp_path / "html_cli.duckdb"
    monkeypatch.setenv("KEIBA_DUCKDB_PATH", str(temp_db))

    imp_out = json.loads(
        run_cli(["import-html", "--html", str(SAMPLE_HTML), "--race-id", "202612289999"])
    )
    assert imp_out["ingested_horses"] == 4

    pred_out = json.loads(
        run_cli(
            [
                "predict",
                "--race-id",
                "202612289999",
                "--skip-ingest",
                "--dry-run",
                "--score-mode",
                "pure",
            ]
        )
    )
    assert pred_out["race_name"] == "ホープフルSサンプル"
    assert pred_out["score_mode"] == "pure"

    dutch_cli_out = json.loads(
        run_cli(["dutching", "--budget", "6000", "--odds", "単勝4=18.6,ワイド1-4=4.5"])
    )
    assert dutch_cli_out["allocated_total"] > 0

    # 確定結果 HTML (202602150511) の取込 -> 次走 (202612289999) の Feature Store 履歴ヒット検証
    res_imp = json.loads(
        run_cli(
            [
                "import-result-html",
                "--html",
                str(SAMPLE_RESULT_HTML),
                "--race-id",
                "202602150511",
            ]
        )
    )
    assert res_imp["ingested_completed_horses"] == 4
    enr_out = json.loads(run_cli(["enrich", "--race-id", "202612289999", "--overwrite"]))
    # クロワデュノール風が確定結果HTMLと出馬表HTMLの両方に存在するため履歴ヒット
    assert enr_out["matched_horses"] >= 1
