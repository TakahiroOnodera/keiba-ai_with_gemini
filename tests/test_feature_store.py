"""DuckDB ローカル特徴量ストアのゼロリーク自動補完・最小CSV推論・HTML拡張のテスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from keiba_ai.__main__ import run_cli
from keiba_ai.config import Settings
from keiba_ai.data.feature_store import DuckDBFeatureStore
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import parse_shutuba_html
from keiba_ai.schemas import HorseEntry, RunningStyle
from keiba_ai.web.server import DashboardApp


def _seed_history_entries() -> list[HorseEntry]:
    return [
        HorseEntry(
            race_id="202601050611",
            race_name="過去戦1",
            course="中山芝2000m",
            track_condition="良",
            horse_number=1,
            horse_name="テストエース",
            jockey_name="ルメール",
            weight_carried=57.0,
            odds=2.4,
            last_3f_avg=34.1,
            speed_index=97.0,
            running_style=RunningStyle.LEAD,
            finish_position=1,
            horse_weight=488.0,
            closing_kick_index=0.85,
            high_pace_aptitude=4.2,
            slow_pace_aptitude=2.5,
            corner_gain_index=0.25,
            prev_outside_loss=2.0,
        ),
        HorseEntry(
            race_id="202601050611",
            race_name="過去戦1",
            course="中山芝2000m",
            track_condition="良",
            horse_number=2,
            horse_name="ライバルホース",
            jockey_name="川田",
            weight_carried=57.0,
            odds=4.0,
            last_3f_avg=34.8,
            speed_index=92.0,
            running_style=RunningStyle.STALK,
            finish_position=4,
            horse_weight=466.0,
        ),
        HorseEntry(
            race_id="202602010511",
            race_name="過去戦2",
            course="東京芝2000m",
            track_condition="良",
            horse_number=1,
            horse_name="テストエース",
            jockey_name="ルメール",
            weight_carried=57.5,
            odds=1.9,
            last_3f_avg=33.6,
            speed_index=99.0,
            running_style=RunningStyle.LEAD,
            finish_position=1,
            horse_weight=490.0,
            closing_kick_index=1.10,
            high_pace_aptitude=5.0,
            slow_pace_aptitude=3.1,
            corner_gain_index=0.30,
            prev_outside_loss=1.5,
        ),
        HorseEntry(
            race_id="202602010511",
            race_name="過去戦2",
            course="東京芝2000m",
            track_condition="良",
            horse_number=2,
            horse_name="ライバルホース",
            jockey_name="川田",
            weight_carried=57.0,
            odds=5.2,
            last_3f_avg=34.4,
            speed_index=93.0,
            running_style=RunningStyle.STALK,
            finish_position=3,
            horse_weight=464.0,
        ),
        # 未来レース (202605010511): 202603150611 の補完時に絶対参照されてはならない
        HorseEntry(
            race_id="202605010511",
            race_name="未来戦",
            course="東京芝2000m",
            track_condition="良",
            horse_number=1,
            horse_name="テストエース",
            jockey_name="ルメール",
            weight_carried=58.0,
            odds=1.5,
            last_3f_avg=39.9,
            speed_index=55.0,
            running_style=RunningStyle.CLOSER,
            finish_position=12,
            horse_weight=530.0,
            prev_outside_loss=5.0,
        ),
    ]


def test_feature_store_point_in_time_zero_leakage_enrichment(tmp_path: Path) -> None:
    """当該 race_id 以前の確定履歴のみから特徴量が復元され、未来走がリークしないことを検証する。"""
    minimal_csv = tmp_path / "minimal_card.csv"
    minimal_csv.write_text(
        "レースID,コース,馬番,馬名,騎手,単勝オッズ\n"
        "202603150611,中山芝2000m,1,テストエース,ルメール,2.2\n"
        "202603150611,中山芝2000m,2,フレッシュルーキー,新人騎手,15.0\n",
        encoding="utf-8",
    )

    repo = RaceDataRepository(db_path=":memory:")
    try:
        repo.ingest_entries(_seed_history_entries())
        repo.ingest_csv(minimal_csv, allow_minimal=True)

        store = DuckDBFeatureStore(repo)
        summary = store.enrich_race_in_db("202603150611")
        assert summary.total_runners == 2
        assert summary.matched_horses == 1
        assert summary.cold_start_horses == 1
        assert summary.matched_jockeys == 1

        enriched = repo.get_race_entries("202603150611")
        ace = enriched[0]
        rookie = enriched[1]

        # 2026-02-01 -> 2026-03-15 = 中42日（未来戦 2026-05-01 は完全非参照）
        assert ace.days_since_last_race == 42
        assert ace.horse_weight == pytest.approx(490.0)
        assert ace.running_style == RunningStyle.LEAD
        assert ace.speed_index > 95.0
        assert ace.surface_aptitude_index > 0.0
        assert ace.distance_aptitude_index > 0.0
        assert ace.closing_kick_index > 0.8
        assert ace.high_pace_aptitude > 4.0
        assert ace.prev_outside_loss == pytest.approx(1.5)
        # ルメールは過去2戦2勝 -> 経験ベイズ縮小により 0.07 より有意に高い勝率へ更新
        assert ace.jockey_win_rate > 0.15
        assert "過去2走" in ace.qualitative_note

        # 未出走馬・未登録騎手は安全なコールドスタート初期値を維持
        assert rookie.speed_index == pytest.approx(88.0)
        assert rookie.jockey_win_rate == pytest.approx(0.07)
    finally:
        repo.close()


def test_bare_html_body_weight_parsing_and_cli_web_enrich(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """指数列を持たない生 HTML 出馬表の自動特徴量補完・CLI・Web API を検証する。"""
    bare_html = """
    <html><body>
      <h1 class="RaceName">弥生賞ディープ記念</h1>
      <div class="RaceData01">中山芝2000m / 馬場:稍</div>
      <table>
        <tr><th>枠</th><th>馬番</th><th>馬名</th><th>騎手</th><th>斤量</th><th>オッズ</th><th>馬体重(増減)</th></tr>
        <tr><td>3</td><td>5</td><td>テストエース</td><td>ルメール</td><td>57.0</td><td>2.1</td><td>492(+2)</td></tr>
        <tr><td>6</td><td>11</td><td>ライバルホース</td><td>川田</td><td>57.0</td><td>4.8</td><td>460(-4)</td></tr>
      </table>
    </body></html>
    """
    html_file = tmp_path / "bare_shutuba.html"
    html_file.write_text(bare_html, encoding="utf-8")

    parsed = parse_shutuba_html(bare_html, race_id="202603080611")
    assert parsed[0].bracket_number == 3
    assert parsed[0].horse_weight == pytest.approx(492.0)
    assert parsed[0].horse_weight_diff == pytest.approx(2.0)
    assert parsed[1].horse_weight == pytest.approx(460.0)
    assert parsed[1].horse_weight_diff == pytest.approx(-4.0)

    db_path = tmp_path / "fs_cli.duckdb"
    monkeypatch.setenv("KEIBA_DUCKDB_PATH", str(db_path))

    seed_repo = RaceDataRepository(db_path=db_path)
    try:
        seed_repo.ingest_entries(_seed_history_entries())
    finally:
        seed_repo.close()

    # import-html 実行時に自動で DuckDB Feature Store 補完が走ることを検証
    imp_out = json.loads(
        run_cli(["import-html", "--html", str(html_file), "--race-id", "202603080611"])
    )
    assert imp_out["ingested_horses"] == 2
    assert imp_out["matched_horses"] == 2
    assert imp_out["matched_jockeys"] == 2

    # 最小 CSV + predict --enrich --dry-run のワンコマンド推論を検証
    min_csv = tmp_path / "quick_race.csv"
    min_csv.write_text(
        "race_id,course,horse_number,horse_name,jockey_name,odds\n"
        "202603220611,中山芝2000m,1,テストエース,ルメール,2.5\n"
        "202603220611,中山芝2000m,2,ライバルホース,川田,3.8\n",
        encoding="utf-8",
    )
    pred_out = json.loads(
        run_cli(
            [
                "predict",
                "--csv",
                str(min_csv),
                "--race-id",
                "202603220611",
                "--enrich",
                "--dry-run",
            ]
        )
    )
    assert pred_out["race_id"] == "202603220611"
    assert len(pred_out["scored_horses"]) == 2

    # Web API POST /api/enrich エンドポイント検証
    web_repo = RaceDataRepository(db_path=db_path)
    app = DashboardApp(settings=Settings(duckdb_path=db_path), repository=web_repo)
    try:
        status, _, body = app.handle_post("/api/enrich", {"race_id": "202603220611"})
        assert status == 200
        enr_data = json.loads(body)
        assert enr_data["matched_horses"] == 2
    finally:
        app.close()
