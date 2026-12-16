"""2021年8月以降の JRA 過去全レース結果・確定払戻・ラップ/隊列を段階収集する再開対応クローラー。

対象サーバーへの負荷を最小化するため最小リクエスト間隔（デフォルト 2.5秒以上）と
サーキットブレーカー（403 / 429 / CAPTCHA 検知時の即時安全停止）を厳格に遵守し、
月単位・開催日単位・レース単位の3階層チェックポイントにより中断箇所から 0 リクエストで高速再開する。
"""

from __future__ import annotations

import heapq
import sys
from datetime import UTC, date, datetime
from typing import Protocol

from keiba_ai.config import Settings
from keiba_ai.data.feature_store import DuckDBFeatureStore
from keiba_ai.data.repository import RaceDataRepository, normalize_pedigree_horse_name
from keiba_ai.data.scraper import (
    CrawlCircuitBreakerError,
    ParsedFullRaceResult,
    RateLimitedHtmlFetcher,
    parse_full_race_result_html,
    parse_kaisai_dates_from_calendar_html,
    parse_race_ids_from_list_html,
    parse_shutuba_past_pedigrees,
)
from keiba_ai.gemini.analyzer import GeminiRaceAnalyzer
from keiba_ai.review.engine import run_race_review
from keiba_ai.schemas import CrawlBatchSummary, PedigreeCrawlSummary


class HtmlTextProviderProtocol(Protocol):
    """レート制限付き HTML テキスト取得プロトコル（オフライン単体テストでのモック注入用）。"""

    def fetch_html_text(self, url: str) -> str: ...


def ingest_single_result_html(
    repository: RaceDataRepository,
    feature_store: DuckDBFeatureStore,
    html_text: str,
    norm_race_id: str,
    site_race_id: str | None = None,
    settings: Settings | None = None,
    analyzer: GeminiRaceAnalyzer | None = None,
    auto_review: bool = True,
) -> ParsedFullRaceResult:
    """1レース分の確定結果 HTML を事前補完・テレメトリ・払戻・自動回顧へ分離して DB 格納する。"""
    parsed = parse_full_race_result_html(
        html_text=html_text,
        race_id=norm_race_id,
        site_race_id=site_race_id,
    )
    if not parsed.is_obstacle and parsed.pre_race_entries:
        enriched, _ = feature_store.enrich_entries(
            parsed.pre_race_entries,
            overwrite_core_stats=True,
        )
        repository.ingest_entries(enriched)
        repository.ingest_telemetry(parsed.telemetry)
        if parsed.payouts:
            repository.ingest_payouts(parsed.payouts)
            repository.settle_pending_ledger_bets()
        if auto_review:
            run_race_review(
                repository=repository,
                race_id=norm_race_id,
                analyzer=analyzer,
                settings=settings,
                prefer_gemini=None,
            )
    return parsed


def _iter_year_months(start_dt: date, end_dt: date) -> list[tuple[int, int]]:
    items: list[tuple[int, int]] = []
    yr, mo = start_dt.year, start_dt.month
    while (yr, mo) <= (end_dt.year, end_dt.month):
        items.append((yr, mo))
        if mo == 12:
            yr += 1
            mo = 1
        else:
            mo += 1
    return items


class HistoricalJraCrawler:
    """レート制限・3階層チェックポイント再開対応の JRA 過去全レースクローラー。"""

    def __init__(
        self,
        repository: RaceDataRepository,
        fetcher: HtmlTextProviderProtocol | None = None,
        min_interval_sec: float = 2.5,
        settings: Settings | None = None,
        analyzer: GeminiRaceAnalyzer | None = None,
        calendar_url_template: str = (
            "https://race.netkeiba.com/top/calendar.html?year={year}&month={month}"
        ),
        day_list_url_template: str = (
            "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={kaisai_date}"
        ),
        fallback_day_list_url_template: str = ("https://db.netkeiba.com/race/list/{kaisai_date}/"),
        result_url_template: str = "https://db.netkeiba.com/race/{site_race_id}/",
        fallback_result_url_template: str = (
            "https://race.netkeiba.com/race/result.html?race_id={site_race_id}"
        ),
    ) -> None:
        if min_interval_sec < 1.5 and fetcher is None:
            raise ValueError(
                "公開サイト保護のため min_interval_sec は 1.5 秒以上で指定してください。"
            )
        self._repository = repository
        self._feature_store = DuckDBFeatureStore(repository)
        self._settings = settings
        self._analyzer = analyzer
        self._fetcher: HtmlTextProviderProtocol = fetcher or RateLimitedHtmlFetcher(
            min_interval_sec=min_interval_sec
        )
        self._calendar_tpl = calendar_url_template
        self._day_list_tpl = day_list_url_template
        self._fallback_day_list_tpl = fallback_day_list_url_template
        self._result_tpl = result_url_template
        self._fallback_result_tpl = fallback_result_url_template

    def _discover_month_dates(self, year: int, month: int) -> list[str]:
        url = self._calendar_tpl.format(year=year, month=month)
        html_text = self._fetcher.fetch_html_text(url)
        prefix = f"{year:04d}{month:02d}"
        return [d for d in parse_kaisai_dates_from_calendar_html(html_text) if d.startswith(prefix)]

    def _discover_day_races(self, kaisai_date: str) -> list[tuple[str, str]]:
        primary_url = self._day_list_tpl.format(kaisai_date=kaisai_date)
        html_text = self._fetcher.fetch_html_text(primary_url)
        pairs = parse_race_ids_from_list_html(html_text, kaisai_date=kaisai_date)
        if pairs:
            return pairs
        fb_url = self._fallback_day_list_tpl.format(kaisai_date=kaisai_date)
        fb_html = self._fetcher.fetch_html_text(fb_url)
        return parse_race_ids_from_list_html(fb_html, kaisai_date=kaisai_date)

    def _fetch_result_html(self, site_race_id: str) -> str:
        primary_url = self._result_tpl.format(site_race_id=site_race_id)
        html_text = self._fetcher.fetch_html_text(primary_url)
        if (
            ("着順" in html_text and ("馬番" in html_text or "馬名" in html_text))
            or "RaceData01" in html_text
            or "racedata" in html_text
        ):
            return html_text
        fb_url = self._fallback_result_tpl.format(site_race_id=site_race_id)
        return self._fetcher.fetch_html_text(fb_url)

    def crawl_period(
        self,
        start_date: str = "2021-08-01",
        end_date: str | None = None,
        max_races: int = 100,
        progress_every: int = 20,
    ) -> CrawlBatchSummary:
        """指定期間を時系列昇順で走査し、未取得の確定レースを最大 max_races 件取得する。

        max_races <= 0 を指定した場合は期間内の全レースを制限なしで連続取得する。
        """
        today_utc = datetime.now(UTC).date()
        resolved_end = end_date or today_utc.isoformat()
        start_dt = date.fromisoformat(start_date)
        end_dt = date.fromisoformat(resolved_end)
        if start_dt > end_dt:
            raise ValueError(
                f"start_date ({start_date}) は end_date ({resolved_end}) 以下にしてください。"
            )

        start_ymd = start_dt.strftime("%Y%m%d")
        end_ymd = end_dt.strftime("%Y%m%d")

        done_checkpoints = self._repository.get_completed_checkpoint_ids()
        existing_norm_ids = self._repository.get_existing_completed_norm_race_ids()

        discovered_races = 0
        newly_ingested = 0
        skipped_done = 0
        skipped_obstacle = 0
        failed_races = 0
        ingested_runners = 0
        ingested_payouts = 0
        last_date: str | None = None
        stopped_reason: str | None = None

        try:
            for yr, mo in _iter_year_months(start_dt, end_dt):
                month_cp_key = f"MONTH:{yr:04d}{mo:02d}"
                is_full_month_in_range = (
                    date(yr, mo, 1) >= start_dt
                    and (yr, mo) < (end_dt.year, end_dt.month)
                    and (yr, mo) < (today_utc.year, today_utc.month)
                )
                if is_full_month_in_range and month_cp_key in done_checkpoints:
                    continue

                month_dates = self._discover_month_dates(yr, mo)
                in_range_dates = [d for d in month_dates if start_ymd <= d <= end_ymd]
                month_all_days_complete = True

                for kaisai_dt in in_range_dates:
                    day_cp_key = f"DAY:{kaisai_dt}"
                    if day_cp_key in done_checkpoints:
                        continue

                    day_pairs = self._discover_day_races(kaisai_dt)
                    discovered_races += len(day_pairs)
                    day_all_races_complete = len(day_pairs) > 0

                    for site_rid, norm_rid in day_pairs:
                        if site_rid in done_checkpoints or norm_rid in existing_norm_ids:
                            skipped_done += 1
                            if site_rid not in done_checkpoints:
                                self._repository.record_crawl_checkpoint(
                                    site_race_id=site_rid,
                                    norm_race_id=norm_rid,
                                    kaisai_date=kaisai_dt,
                                    status="done",
                                )
                                done_checkpoints.add(site_rid)
                            continue

                        if max_races > 0 and newly_ingested >= max_races:
                            stopped_reason = "max_races_reached"
                            day_all_races_complete = False
                            month_all_days_complete = False
                            break

                        try:
                            raw_html = self._fetch_result_html(site_rid)
                            parsed = ingest_single_result_html(
                                repository=self._repository,
                                feature_store=self._feature_store,
                                html_text=raw_html,
                                norm_race_id=norm_rid,
                                site_race_id=site_rid,
                                settings=self._settings,
                                analyzer=self._analyzer,
                            )
                            last_date = kaisai_dt
                            if parsed.is_obstacle:
                                skipped_obstacle += 1
                                self._repository.record_crawl_checkpoint(
                                    site_race_id=site_rid,
                                    norm_race_id=norm_rid,
                                    kaisai_date=kaisai_dt,
                                    status="skipped_obstacle",
                                )
                                done_checkpoints.add(site_rid)
                            else:
                                newly_ingested += 1
                                ingested_runners += len(parsed.pre_race_entries)
                                ingested_payouts += len(parsed.payouts)
                                self._repository.record_crawl_checkpoint(
                                    site_race_id=site_rid,
                                    norm_race_id=norm_rid,
                                    kaisai_date=kaisai_dt,
                                    status="done",
                                )
                                done_checkpoints.add(site_rid)
                                existing_norm_ids.add(norm_rid)
                                if progress_every > 0 and newly_ingested % progress_every == 0:
                                    cap_lbl = str(max_races) if max_races > 0 else "all"
                                    print(
                                        f"[crawl] {newly_ingested}/{cap_lbl}R ingested "
                                        f"| date={kaisai_dt} | runners={ingested_runners} "
                                        f"| payouts={ingested_payouts}",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                        except CrawlCircuitBreakerError:
                            raise
                        except Exception as exc:
                            failed_races += 1
                            day_all_races_complete = False
                            month_all_days_complete = False
                            self._repository.record_crawl_checkpoint(
                                site_race_id=site_rid,
                                norm_race_id=norm_rid,
                                kaisai_date=kaisai_dt,
                                status="failed",
                                error_message=str(exc),
                            )

                    if day_all_races_complete and kaisai_dt < today_utc.strftime("%Y%m%d"):
                        self._repository.record_crawl_checkpoint(
                            site_race_id=day_cp_key,
                            norm_race_id=day_cp_key,
                            kaisai_date=kaisai_dt,
                            status="done",
                        )
                        done_checkpoints.add(day_cp_key)

                    if stopped_reason is not None:
                        break

                if stopped_reason is not None:
                    break

                if (
                    is_full_month_in_range
                    and month_all_days_complete
                    and len(month_dates) == len(in_range_dates)
                ):
                    self._repository.record_crawl_checkpoint(
                        site_race_id=month_cp_key,
                        norm_race_id=month_cp_key,
                        kaisai_date=f"{yr:04d}{mo:02d}01",
                        status="done",
                    )
                    done_checkpoints.add(month_cp_key)

        except CrawlCircuitBreakerError as cb_exc:
            stopped_reason = f"circuit_breaker: {cb_exc}"

        return CrawlBatchSummary(
            start_date=start_date,
            end_date=resolved_end,
            discovered_races=discovered_races,
            newly_ingested_races=newly_ingested,
            skipped_already_done=skipped_done,
            skipped_obstacle_races=skipped_obstacle,
            failed_races=failed_races,
            ingested_runners=ingested_runners,
            ingested_payouts=ingested_payouts,
            last_processed_date=last_date,
            stopped_reason=stopped_reason,
        )


def crawl_pedigrees_greedy(
    repository: RaceDataRepository,
    fetcher: HtmlTextProviderProtocol | None = None,
    since_date: str = "2024-01-01",
    max_races: int = 1200,
    min_uncovered: int = 3,
    min_interval_sec: float = 1.5,
    progress_every: int = 25,
    url_template: str = "https://race.netkeiba.com/race/shutuba_past.html?race_id={site_race_id}",
) -> PedigreeCrawlSummary:
    """貪欲集合被覆を用いて最小リクエスト数で確定出走馬の血統マスタを一括収集する。"""
    if min_interval_sec < 1.5 and fetcher is None:
        raise ValueError("公開サイト保護のため min_interval_sec は 1.5 秒以上で指定してください。")

    eff_fetcher: HtmlTextProviderProtocol = fetcher or RateLimitedHtmlFetcher(
        min_interval_sec=min_interval_sec
    )
    since_ymd = since_date.strip().replace("-", "")
    race_map, attempted_ped_sids, horse_start_counts = (
        repository.get_completed_race_horse_sets_for_pedigree(since_date=since_ymd)
    )
    covered_horses: set[str] = {
        normalize_pedigree_horse_name(k)
        for k in repository.get_pedigree_map().keys()
        if normalize_pedigree_horse_name(k)
    }

    # 遅延更新マックスヒープ (-未カバー頭数, -数値norm_race_id, site_race_id)
    heap: list[tuple[int, int, str]] = []
    for sid, (nid, hset) in race_map.items():
        if sid in attempted_ped_sids:
            continue
        uncov = len(hset - covered_horses)
        if uncov >= min_uncovered:
            nid_num = int(nid) if nid.isdigit() else 0
            heap.append((-uncov, -nid_num, sid))
    heapq.heapify(heap)

    scanned_races = 0
    newly_upserted = 0
    stopped_cb = False
    stop_reason = "exhausted"

    try:
        while heap:
            if max_races > 0 and scanned_races >= max_races:
                stop_reason = "max_races_reached"
                break

            neg_est, neg_nid, sid = heapq.heappop(heap)
            nid, hset = race_map[sid]
            actual_uncov = len(hset - covered_horses)
            if actual_uncov < min_uncovered:
                continue
            if heap and actual_uncov < -heap[0][0]:
                heapq.heappush(heap, (-actual_uncov, neg_nid, sid))
                continue

            url = url_template.format(site_race_id=sid)
            try:
                html_text = eff_fetcher.fetch_html_text(url)
            except CrawlCircuitBreakerError:
                raise
            except Exception as exc:
                repository.record_crawl_checkpoint(
                    site_race_id=f"PED:{sid}",
                    norm_race_id=nid,
                    kaisai_date=nid[:8],
                    status="failed",
                    error_message=str(exc),
                )
                continue

            records = parse_shutuba_past_pedigrees(html_text)
            scanned_races += 1
            if records:
                repository.upsert_horse_pedigrees(records)
                for rec in records:
                    norm_h = normalize_pedigree_horse_name(rec.horse_name)
                    if norm_h and norm_h not in covered_horses:
                        covered_horses.add(norm_h)
                        newly_upserted += 1

            repository.record_crawl_checkpoint(
                site_race_id=f"PED:{sid}",
                norm_race_id=nid,
                kaisai_date=nid[:8],
                status="done",
            )
            if progress_every > 0 and scanned_races % progress_every == 0:
                print(
                    f"[pedigree] {scanned_races}R fetched | +{newly_upserted} horses "
                    f"| last_gain={actual_uncov} | total_peds={len(covered_horses)}",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            stop_reason = f"min_uncovered_reached (<{min_uncovered})"
    except CrawlCircuitBreakerError as cb_exc:
        stopped_cb = True
        stop_reason = f"circuit_breaker: {cb_exc}"

    total_ped_horses = len(repository.get_pedigree_map())
    total_target_horses = len(horse_start_counts)
    covered_target_horses = sum(1 for h in horse_start_counts if h in covered_horses)
    total_target_starts = sum(horse_start_counts.values())
    covered_target_starts = sum(cnt for h, cnt in horse_start_counts.items() if h in covered_horses)
    h_pct = (covered_target_horses / total_target_horses * 100.0) if total_target_horses else 0.0
    s_pct = (covered_target_starts / total_target_starts * 100.0) if total_target_starts else 0.0

    return PedigreeCrawlSummary(
        scanned_races=scanned_races,
        newly_upserted_horses=newly_upserted,
        total_pedigree_horses=total_ped_horses,
        covered_target_horses=covered_target_horses,
        total_target_horses=total_target_horses,
        horse_coverage_pct=round(h_pct, 2),
        covered_target_starts=covered_target_starts,
        total_target_starts=total_target_starts,
        start_coverage_pct=round(s_pct, 2),
        stopped_by_circuit_breaker=stopped_cb,
        stop_reason=stop_reason,
    )
