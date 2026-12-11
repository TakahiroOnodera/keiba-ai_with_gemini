"""JRA 過去全レース再開対応クローラー・全券種払戻パーサー・ゼロリークテレメトリ分離のテスト。"""

from __future__ import annotations

import json
from pathlib import Path

from keiba_ai.__main__ import run_cli
from keiba_ai.config import Settings
from keiba_ai.data.crawler import HistoricalJraCrawler
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import (
    CrawlCircuitBreakerError,
    decode_race_html,
    parse_full_race_result_html,
    parse_kaisai_dates_from_calendar_html,
    parse_race_ids_from_list_html,
)
from keiba_ai.web.server import DashboardApp

SAMPLE_RESULT_HTML = (
    Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_race_result.html"
)


class _FakeArchiveFetcher:
    """オフラインでカレンダー・開催日一覧・レース結果を返し呼び出し回数を記録するモックフェッチャー。"""

    def __init__(self, pages: dict[str, str], trigger_429_on: str | None = None) -> None:
        self._pages = pages
        self._trigger_429_on = trigger_429_on
        self.call_counts: dict[str, int] = {}

    def fetch_html_text(self, url: str) -> str:
        self.call_counts[url] = self.call_counts.get(url, 0) + 1
        if self._trigger_429_on and self._trigger_429_on in url:
            raise CrawlCircuitBreakerError(f"HTTP 429 rate limited: {url}")
        if url not in self._pages:
            raise KeyError(f"Unmapped test URL: {url}")
        return self._pages[url]


def test_parse_full_result_payouts_laps_and_zero_leakage_telemetry() -> None:
    """複勝<br>・ワイド<ul><li>を含む全券種払戻・ラップ・外回し深度・事前シェル分離を検証する。"""
    html_text = decode_race_html(SAMPLE_RESULT_HTML.read_bytes())
    parsed = parse_full_race_result_html(
        html_text=html_text,
        race_id="202602150511",
        site_race_id="202605010611",
    )

    assert parsed.is_obstacle is False
    assert parsed.course == "東京芝1800m"
    assert parsed.distance_m == 1800
    assert parsed.race_class_code == 5  # G3
    assert parsed.race_pace_diff == 1.6  # 前半36.0s - 後半34.4s = +1.6s スロー

    # 事前シェルはターゲットリーク防止のため初期値 (88.0 / 35.5) にリセットされていること
    assert len(parsed.pre_race_entries) == 4
    assert all(e.speed_index == 88.0 and e.last_3f_avg == 35.5 for e in parsed.pre_race_entries)

    # 一方テレメトリには実績指数（G3クラス補正+4.5込み）・実績上がり・外回し深度が保持されること
    tel_by_num = {t.horse_number: t for t in parsed.telemetry}
    assert tel_by_num[4].realized_speed_fig > 98.0
    assert tel_by_num[4].realized_last3f == 33.4
    assert tel_by_num[8].realized_outside_loss == 1.0

    # 単勝1 + 複勝3 + 馬連1 + ワイド3 + 三連複1 + 三連単1 = 計10件の確定払戻抽出
    assert len(parsed.payouts) == 10
    payout_map = {(p.bet_type, p.combination): p.payout_yen for p in parsed.payouts}
    assert payout_map[("単勝", "4")] == 180
    assert payout_map[("複勝", "1")] == 170
    assert payout_map[("複勝", "6")] == 210
    assert payout_map[("ワイド", "1-4")] == 210
    assert payout_map[("ワイド", "1-6")] == 540
    assert payout_map[("三連単", "4-1-6")] == 2850


def test_calendar_and_race_list_jra_filtering() -> None:
    """カレンダー日付抽出および地方競馬ID (場コード44等) の自動除外・時系列ID変換を検証する。"""
    cal_html = """
    <a href="/top/race_list.html?kaisai_date=20210801">8/1</a>
    <a href="/race/list/20210807/">8/7</a>
    """
    assert parse_kaisai_dates_from_calendar_html(cal_html) == ["20210801", "20210807"]

    list_html = """
    <a href="../race/result.html?race_id=202104030611">新潟11R</a>
    <a href="/race/202101010601/">札幌1R</a>
    <a href="../race/result.html?race_id=202144080111">大井11R(NAR除外対象)</a>
    """
    pairs = parse_race_ids_from_list_html(list_html, kaisai_date="20210801")
    assert pairs == [
        ("202101010601", "202108010101"),
        ("202104030611", "202108010411"),
    ]


def test_resumable_crawler_checkpoints_causal_telemetry_and_circuit_breaker(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    """中断再開（チェックポイント）・障害除外・次走へのゼロリーク実績伝播・429安全停止を検証する。"""
    sample_flat_html = decode_race_html(SAMPLE_RESULT_HTML.read_bytes())
    obstacle_html = """
    <html><body>
      <h1 class="RaceName">新潟ジャンプS</h1>
      <div class="RaceData01">新潟障芝3250m / 馬場:良</div>
    </body></html>
    """
    pages = {
        "https://race.netkeiba.com/top/calendar.html?year=2021&month=8": (
            '<a href="?kaisai_date=20210801">1</a><a href="?kaisai_date=20210807">7</a>'
        ),
        "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date=20210801": (
            '<a href="?race_id=202104030608">障</a>'
            '<a href="?race_id=202105040110">平地1</a>'
            '<a href="?race_id=202105040111">平地2</a>'
        ),
        "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date=20210807": (
            '<a href="?race_id=202105040311">平地3(次走)</a>'
        ),
        "https://db.netkeiba.com/race/202104030608/": obstacle_html,
        "https://db.netkeiba.com/race/202105040110/": sample_flat_html,
        "https://db.netkeiba.com/race/202105040111/": sample_flat_html,
        "https://db.netkeiba.com/race/202105040311/": sample_flat_html,
    }

    repo = RaceDataRepository(db_path=tmp_path / "crawl_test.duckdb")
    try:
        fetcher1 = _FakeArchiveFetcher(pages)
        crawler1 = HistoricalJraCrawler(repository=repo, fetcher=fetcher1)

        # バッチ1: max_races=1 で実行 -> 同日障害1件スキップ + 平地1件登録し同日2件目で上限停止
        b1 = crawler1.crawl_period(start_date="2021-08-01", end_date="2021-08-10", max_races=1)
        assert b1.newly_ingested_races == 1
        assert b1.skipped_obstacle_races == 1
        assert b1.stopped_reason == "max_races_reached"
        assert fetcher1.call_counts["https://db.netkeiba.com/race/202105040110/"] == 1

        # バッチ2: 同一期間で再開 -> 同日取得済みの2件をスキップして残りの平地2件を取得完了
        fetcher2 = _FakeArchiveFetcher(pages)
        crawler2 = HistoricalJraCrawler(repository=repo, fetcher=fetcher2)
        b2 = crawler2.crawl_period(start_date="2021-08-01", end_date="2021-08-10", max_races=10)
        assert b2.newly_ingested_races == 2
        assert b2.skipped_already_done == 2
        assert b2.stopped_reason is None
        assert "https://db.netkeiba.com/race/202105040110/" not in fetcher2.call_counts

        # バッチ3: 全日程完了後の再実行 -> DAY チェックポイントにより開催日一覧すら取得せず完了
        fetcher3 = _FakeArchiveFetcher(pages)
        crawler3 = HistoricalJraCrawler(repository=repo, fetcher=fetcher3)
        b3 = crawler3.crawl_period(start_date="2021-08-01", end_date="2021-08-10", max_races=10)
        assert b3.newly_ingested_races == 0
        assert (
            "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date=20210801"
            not in fetcher3.call_counts
        )

        # 次走 (202108070511) の事前特徴量が初走テレメトリ実績から自動補完されたか検証
        second_race_entries = {e.horse_number: e for e in repo.get_race_entries("202108070511")}
        assert second_race_entries[4].speed_index > 95.0
        assert second_race_entries[8].prev_outside_loss == 1.0
        assert second_race_entries[4].slow_pace_aptitude > 5.0

        prog = repo.get_crawl_progress_summary()
        assert prog.db_total_completed_races == 3
        assert prog.crawled_done_count == 3
        assert prog.crawled_skipped_obstacle_count == 1
        assert prog.by_year == {"2021": 3}

        # サーキットブレーカー検証: 429 発生時は例外クラッシュせずチェックポイント保持のまま安全停止
        fetcher_cb = _FakeArchiveFetcher(pages, trigger_429_on="year=2022")
        crawler_cb = HistoricalJraCrawler(repository=repo, fetcher=fetcher_cb)
        b_cb = crawler_cb.crawl_period(start_date="2022-01-01", end_date="2022-01-31", max_races=5)
        assert b_cb.stopped_reason is not None
        assert "circuit_breaker" in b_cb.stopped_reason
    finally:
        repo.close()

    # Dashboard /api/crawl-status および CLI crawl-status の疎通確認
    app_repo = RaceDataRepository(db_path=":memory:")
    app = DashboardApp(settings=Settings(), repository=app_repo, auto_seed_samples=True)
    try:
        st_code, _, st_body = app.handle_get("/api/crawl-status")
        assert st_code == 200
        assert json.loads(st_body)["db_total_completed_races"] == 8
    finally:
        app.close()

    if hasattr(monkeypatch, "setenv"):
        monkeypatch.setenv("KEIBA_DUCKDB_PATH", str(tmp_path / "crawl_test.duckdb"))
        cli_status = json.loads(run_cli(["crawl-status"]))
        assert cli_status["crawled_done_count"] == 3
