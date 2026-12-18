"""データ取込・定量ML予測・Gemini意思決定を統合するハイブリッド推論パイプライン。"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

from keiba_ai.alpha.engine import apply_market_alpha_hacks
from keiba_ai.config import Settings
from keiba_ai.data.feature_store import DuckDBFeatureStore
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import (
    JRA_VENUE_MAP,
    CrawlCircuitBreakerError,
    LiveHtmlFetcherProtocol,
    fetch_live_jra_race_bundle,
    parse_full_race_result_html,
    parse_live_day_race_items,
    parse_shutuba_past_pedigrees,
)
from keiba_ai.gemini.analyzer import (
    GeminiRaceAnalyzer,
    compute_playable_max_ev,
    is_uniform_dummy_odds,
)
from keiba_ai.ml.exotic import build_ticket_portfolio_sheet, generate_top_exotic_candidates
from keiba_ai.ml.place_ev import build_course_empirical_profile, compute_place_ev_ranking
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.review.engine import apply_feedback_to_scored_horses, run_race_review
from keiba_ai.schemas import (
    AlphaHackConfig,
    CourseEmpiricalProfile,
    DayRaceScanItem,
    DayRaceScanReport,
    HorseEntry,
    HybridPipelineResult,
    IntradaySyncSummary,
    InvestmentDecision,
    LiveDayRaceItem,
    LiveRacePipelineResponse,
    PlaceEvRankingReport,
    PredictionSnapshotRecord,
    RaceStrategyReport,
    ScoredHorse,
    ScoreMode,
)


class HybridKeibaPipeline:
    """定量スコア・過去回顧FB・市場ハック施策群・Gemini 定性推論を一貫実行するファサード。"""

    def __init__(
        self,
        repository: RaceDataRepository,
        predictor: QuantitativePredictor,
        analyzer: GeminiRaceAnalyzer,
        settings: Settings,
    ) -> None:
        self._repository = repository
        self._predictor = predictor
        self._analyzer = analyzer
        self._settings = settings

    @property
    def analyzer(self) -> GeminiRaceAnalyzer:
        """パイプラインが保持する Gemini アナライザーを返す。"""
        return self._analyzer

    def ingest_csv(self, csv_path: Path) -> int:
        """出馬表 CSV を DuckDB リポジトリへ取り込む。"""
        return self._repository.ingest_csv(csv_path)

    def _record_pre_race_snapshot(
        self,
        entries: list[HorseEntry],
        scored_horses: list[ScoredHorse],
        decision: InvestmentDecision,
        strategy: RaceStrategyReport | None,
        score_mode: ScoreMode,
    ) -> None:
        if not entries or not scored_horses:
            return
        first = entries[0]
        name_by_num = {e.horse_number: e.horse_name for e in entries}
        if strategy is not None and strategy.top_pick_horse_number in name_by_num:
            top_num = strategy.top_pick_horse_number
        elif is_uniform_dummy_odds(entries):
            top_num = min(scored_horses, key=lambda s: s.pure_rank).horse_number
        else:
            top_num = scored_horses[0].horse_number
        snap = PredictionSnapshotRecord(
            race_id=first.race_id,
            race_name=first.race_name,
            course=first.course,
            track_condition=first.track_condition,
            score_mode=score_mode,
            should_invest=decision.should_invest,
            pace_scenario=decision.pace_scenario,
            top_pick_horse_number=top_num,
            top_pick_horse_name=name_by_num.get(top_num, ""),
            scored_horses=scored_horses,
            strategy=strategy,
        )
        is_completed = any(e.finish_position is not None for e in entries)
        self._repository.save_prediction_snapshot(snap, is_completed_race=is_completed)

    def run_race(
        self,
        race_id: str,
        dry_run: bool = False,
        score_mode: ScoreMode = "benter",
        enable_feedback_ev: bool | None = None,
        alpha_config: AlphaHackConfig | None = None,
        record_snapshot: bool = True,
    ) -> HybridPipelineResult:
        """指定レースの定量スコアリング・回顧FB反映・市場ハック補正・参戦判定・買い目構築を実行する。

        dry_run=True の場合は Gemini API を呼び出さず、ローカル定量EV評価のみを実行する。
        score_mode="pure" の場合は市場オッズを一切参照しない純粋MLアンサンブル勝率を使用する。
        """
        entries = self._repository.get_race_entries(race_id)
        if not entries:
            raise ValueError(f"指定された race_id の出走データが存在しません: {race_id}")

        base_scored = self._predictor.score_race(entries, mode=score_mode)
        eff_fb_ev = (
            self._settings.enable_feedback_ev_adjustment
            if enable_feedback_ev is None
            else enable_feedback_ev
        )
        fb_scored, feedback_bundle = apply_feedback_to_scored_horses(
            repository=self._repository,
            entries=entries,
            scored_horses=base_scored,
            enable_ev_adjustment=eff_fb_ev,
            max_logit_delta=self._settings.max_feedback_logit_delta,
        )
        active_fb = (
            feedback_bundle
            if (feedback_bundle.matched_horse_signals or feedback_bundle.course_lessons)
            else None
        )

        eff_alpha = alpha_config if alpha_config is not None else self._settings.to_alpha_config()
        scored_horses, alpha_bundle = apply_market_alpha_hacks(
            entries=entries,
            scored_horses=fb_scored,
            alpha_config=eff_alpha,
            base_min_ev=self._settings.min_expected_value,
            repository=self._repository,
        )
        active_alpha = alpha_bundle if eff_alpha.is_any_enabled() else None
        eff_min_ev = (
            alpha_bundle.effective_min_ev
            if eff_alpha.enable_market_selectivity_gate
            else self._settings.min_expected_value
        )
        intra_style_bias = (
            alpha_bundle.intraday_bias.style_bias_index
            if (eff_alpha.enable_intraday_track_bias and alpha_bundle.intraday_bias is not None)
            else 0.0
        )

        market_odds_map = self._repository.get_race_market_odds_map(race_id)
        scored_horses, course_profile = _attach_place_ev_to_scored_horses(
            repository=self._repository,
            entries=entries,
            scored_horses=scored_horses,
            race_id=race_id,
            market_odds_map=market_odds_map or None,
        )
        exotic_candidates = generate_top_exotic_candidates(
            scored_horses=scored_horses,
            min_expected_value=eff_min_ev,
            stern_gamma=self._predictor.stern_gamma_for_mode(score_mode),
            entries=entries,
            market_odds_map=market_odds_map or None,
            enable_pace_correlated=eff_alpha.enable_pace_correlated_exotics,
            intraday_style_bias=intra_style_bias,
        )
        race_name = entries[0].race_name

        if dry_run:
            pre_market_pure = score_mode == "pure" and is_uniform_dummy_odds(entries)
            max_ev = compute_playable_max_ev(scored_horses, exotic_candidates)
            passes_ev = pre_market_pure or (max_ev >= eff_min_ev)
            skip_msg = None
            if not passes_ev:
                regime_note = (
                    f" ({alpha_bundle.selectivity_regime})"
                    if alpha_bundle.selectivity_regime != "neutral"
                    else ""
                )
                skip_msg = (
                    f"ドライラン: プレイアブル最大期待値 ({max_ev:.2f}) が"
                    f"閾値 ({eff_min_ev:.2f}) 未満{regime_note}"
                )
            decision = InvestmentDecision(
                should_invest=passes_ev,
                invest_probability=1.0 if passes_ev else 0.0,
                confidence=1.0,
                pace_scenario="dry_run",
                skip_reason=skip_msg,
            )
            if record_snapshot:
                self._record_pre_race_snapshot(
                    entries=entries,
                    scored_horses=scored_horses,
                    decision=decision,
                    strategy=None,
                    score_mode=score_mode,
                )
            return HybridPipelineResult(
                race_id=race_id,
                race_name=race_name,
                score_mode=score_mode,
                scored_horses=scored_horses,
                top_exotic_candidates=exotic_candidates,
                decision=decision,
                strategy=None,
                applied_feedback=active_fb,
                applied_alpha=active_alpha,
                course_profile=course_profile,
            )

        decision = self._analyzer.evaluate_investment_gate(
            entries,
            scored_horses,
            exotic_candidates=exotic_candidates,
            score_mode=score_mode,
            feedback_bundle=active_fb,
            alpha_bundle=active_alpha,
        )
        if not decision.should_invest:
            if record_snapshot:
                self._record_pre_race_snapshot(
                    entries=entries,
                    scored_horses=scored_horses,
                    decision=decision,
                    strategy=None,
                    score_mode=score_mode,
                )
            return HybridPipelineResult(
                race_id=race_id,
                race_name=race_name,
                score_mode=score_mode,
                scored_horses=scored_horses,
                top_exotic_candidates=exotic_candidates,
                decision=decision,
                strategy=None,
                applied_feedback=active_fb,
                applied_alpha=active_alpha,
                course_profile=course_profile,
            )

        strategy = self._analyzer.synthesize_race_strategy(
            entries,
            scored_horses,
            decision,
            exotic_candidates=exotic_candidates,
            score_mode=score_mode,
            feedback_bundle=active_fb,
            alpha_bundle=active_alpha,
        )
        if record_snapshot:
            self._record_pre_race_snapshot(
                entries=entries,
                scored_horses=scored_horses,
                decision=decision,
                strategy=strategy,
                score_mode=score_mode,
            )
        return HybridPipelineResult(
            race_id=race_id,
            race_name=race_name,
            score_mode=score_mode,
            scored_horses=scored_horses,
            top_exotic_candidates=exotic_candidates,
            decision=decision,
            strategy=strategy,
            used_model=self._analyzer.last_used_model,
            applied_feedback=active_fb,
            applied_alpha=active_alpha,
            course_profile=course_profile,
        )


def _attach_place_ev_to_scored_horses(
    repository: RaceDataRepository,
    entries: list[HorseEntry],
    scored_horses: list[ScoredHorse],
    race_id: str,
    market_odds_map: dict[str, float] | None = None,
) -> tuple[list[ScoredHorse], CourseEmpiricalProfile]:
    """ScoredHorse リストに Pureアンカー×コース傾向ベイズ補正の複勝EV各指標を付与する。"""
    raw_pure = {s.horse_number: max(float(s.pure_win_prob), 1e-6) for s in scored_horses}
    pure_sum = max(sum(raw_pure.values()), 1e-12)
    pure_probs = {hno: val / pure_sum for hno, val in raw_pure.items()}

    stats_payload = repository.fetch_prior_course_empirical_stats(
        course=entries[0].course,
        before_race_id=race_id,
        horse_names=[e.horse_name for e in entries],
        race_name=entries[0].race_name,
    )
    course_profile = build_course_empirical_profile(
        stats_payload=stats_payload,
        target_race_id=race_id,
    )
    report = compute_place_ev_ranking(
        entries=entries,
        pure_probs=pure_probs,
        course_profile=course_profile,
        stats_payload=stats_payload,
        market_odds_map=market_odds_map,
        race_id=race_id,
        race_name=entries[0].race_name,
        course=entries[0].course,
        track_condition=entries[0].track_condition,
    )
    by_hno = {item.horse_number: item for item in report.rankings}
    updated: list[ScoredHorse] = []
    for sh in scored_horses:
        item = by_hno.get(sh.horse_number)
        if item is None:
            updated.append(sh)
            continue
        updated.append(
            sh.model_copy(
                update={
                    "true_top3_prob": item.true_top3_prob,
                    "estimated_place_odds": item.estimated_place_odds,
                    "place_expected_value": item.place_expected_value,
                    "place_ev_rank": item.place_ev_rank,
                    "course_fit_multiplier": item.course_fit_multiplier,
                    "place_recommendation_tier": item.tier,
                    "course_trend_tags": item.course_trend_tags,
                }
            )
        )
    return updated, course_profile


def run_place_ev_for_stored_race(
    repository: RaceDataRepository,
    predictor: QuantitativePredictor,
    race_id: str,
    pure_weight: float = 0.75,
    course_weight: float = 0.55,
    entries_override: list[HorseEntry] | None = None,
    feature_store: DuckDBFeatureStore | None = None,
    n_sims: int = 8_000,
) -> PlaceEvRankingReport:
    """DB格納済みレースまたは明示 HorseEntry リストに対して馬券内期待値ランキングを算出する。"""
    entries = (
        list(entries_override)
        if entries_override is not None
        else repository.get_race_entries(race_id)
    )
    if not entries:
        raise ValueError(f"指定された race_id の出走データが存在しません: {race_id}")
    if entries_override is not None and feature_store is not None:
        entries, _ = feature_store.enrich_entries(entries, overwrite_core_stats=True)

    pure_scored = predictor.score_race(entries, mode="pure")
    pure_probs = {s.horse_number: max(float(s.pure_win_prob), 1e-6) for s in pure_scored}
    stats_payload = repository.fetch_prior_course_empirical_stats(
        course=entries[0].course,
        before_race_id=race_id,
        horse_names=[e.horse_name for e in entries],
        race_name=entries[0].race_name,
    )
    course_profile = build_course_empirical_profile(
        stats_payload=stats_payload,
        target_race_id=race_id,
    )
    mkt_map = repository.get_race_market_odds_map(race_id)
    return compute_place_ev_ranking(
        entries=entries,
        pure_probs=pure_probs,
        course_profile=course_profile,
        stats_payload=stats_payload,
        market_odds_map=mkt_map or None,
        race_id=race_id,
        race_name=entries[0].race_name,
        course=entries[0].course,
        track_condition=entries[0].track_condition,
        pure_weight=pure_weight,
        course_weight=course_weight,
        n_sims=n_sims,
    )


def execute_place_ev_pipeline(
    repository: RaceDataRepository,
    feature_store: DuckDBFeatureStore,
    predictor: QuantitativePredictor,
    settings: Settings,
    fetcher: LiveHtmlFetcherProtocol,
    race_or_url: str,
    norm_race_id_override: str | None = None,
    pure_weight: float = 0.75,
    course_weight: float = 0.55,
    include_exotic_odds: bool = False,
    sync_intraday: bool = False,
    allow_unnumbered_predraw: bool = True,
    n_sims: int = 8_000,
) -> PlaceEvRankingReport:
    """ライブ取得（枠順未確定木曜HTML含む）から41次元PIT補完・コース傾向ベイズ馬券内EVを算出する。"""
    bundle = fetch_live_jra_race_bundle(
        fetcher=fetcher,
        race_or_url=race_or_url,
        norm_race_id_override=norm_race_id_override,
        include_exotic_odds=include_exotic_odds,
        allow_unnumbered_predraw=allow_unnumbered_predraw,
    )
    if (
        sync_intraday
        and not bundle.is_predraw_unnumbered
        and len(bundle.norm_race_id) >= 12
        and bundle.norm_race_id[:8].isdigit()
    ):
        target_r_no = int(bundle.site_race_id[10:12])
        v_code = bundle.site_race_id[4:6]
        sync_intraday_prior_results(
            repository=repository,
            feature_store=feature_store,
            fetcher=fetcher,
            kaisai_date=bundle.norm_race_id[:8],
            before_race_number=target_r_no,
            venue_filter=v_code,
            site_race_prefix=bundle.site_race_id[:10],
            settings=settings,
        )

    existing_peds = repository.get_pedigree_map([e.horse_name for e in bundle.entries])
    if any(e.horse_name not in existing_peds for e in bundle.entries):
        try:
            past_url = (
                f"https://race.netkeiba.com/race/shutuba_past.html?race_id={bundle.site_race_id}"
            )
            past_html = fetcher.fetch_html_text(past_url)
            ped_recs = parse_shutuba_past_pedigrees(past_html)
            if ped_recs:
                repository.upsert_horse_pedigrees(ped_recs)
        except CrawlCircuitBreakerError:
            raise
        except Exception as exc:
            logging.getLogger(__name__).debug("shutuba_past 血統自動補完スキップ: %s", exc)

    enriched, _ = feature_store.enrich_entries(bundle.entries, overwrite_core_stats=True)

    # 枠順未確定（仮馬番）は race_entries テーブルを汚染しないよう永続化をスキップする
    if not bundle.is_predraw_unnumbered:
        repository.ingest_entries(enriched)
        repository.ingest_market_odds(
            bundle.market_odds,
            official_odds_datetime=bundle.official_odds_datetime,
        )
        mkt_map = repository.get_race_market_odds_map(bundle.norm_race_id)
    else:
        mkt_map = {}

    for rec in bundle.market_odds:
        mkt_map.setdefault(f"{rec.bet_type}:{rec.combination}", rec.odds)

    pure_scored = predictor.score_race(enriched, mode="pure")
    pure_probs = {s.horse_number: max(float(s.pure_win_prob), 1e-6) for s in pure_scored}

    stats_payload = repository.fetch_prior_course_empirical_stats(
        course=enriched[0].course,
        before_race_id=bundle.norm_race_id,
        horse_names=[e.horse_name for e in enriched],
        race_name=enriched[0].race_name,
    )
    course_profile = build_course_empirical_profile(
        stats_payload=stats_payload,
        target_race_id=bundle.norm_race_id,
    )
    return compute_place_ev_ranking(
        entries=enriched,
        pure_probs=pure_probs,
        course_profile=course_profile,
        stats_payload=stats_payload,
        market_odds_map=mkt_map or None,
        race_id=bundle.norm_race_id,
        site_race_id=bundle.site_race_id,
        race_name=enriched[0].race_name,
        course=enriched[0].course,
        track_condition=enriched[0].track_condition,
        is_predraw_unnumbered=bundle.is_predraw_unnumbered,
        pure_weight=pure_weight,
        course_weight=course_weight,
        official_odds_datetime=bundle.official_odds_datetime,
        n_sims=n_sims,
    )


def sync_intraday_prior_results(
    repository: RaceDataRepository,
    feature_store: DuckDBFeatureStore,
    fetcher: LiveHtmlFetcherProtocol,
    kaisai_date: str,
    before_race_number: int = 12,
    venue_filter: str = "",
    site_race_prefix: str = "",
    preloaded_day_items: list[LiveDayRaceItem] | None = None,
    settings: Settings | None = None,
    analyzer: GeminiRaceAnalyzer | None = None,
    day_list_url_template: str = (
        "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={kaisai_date}"
    ),
    live_result_url_template: str = (
        "https://race.netkeiba.com/race/result.html?race_id={site_race_id}"
    ),
    db_result_url_template: str = "https://db.netkeiba.com/race/{site_race_id}/",
) -> IntradaySyncSummary:
    """同開催日の未取込・確定済み先行レースを自動収集し馬場バイアス・台帳精算・回顧を更新する。"""
    kdt = kaisai_date.strip().replace("-", "")
    if len(kdt) != 8 or not kdt.isdigit() or before_race_number <= 1:
        return IntradaySyncSummary(
            kaisai_date=kdt,
            venue_filter=venue_filter,
            before_race_number=max(1, min(13, before_race_number)),
        )

    day_items: list[LiveDayRaceItem] = []
    if preloaded_day_items is not None:
        day_items = list(preloaded_day_items)
    else:
        try:
            list_html = fetcher.fetch_html_text(day_list_url_template.format(kaisai_date=kdt))
            day_items = parse_live_day_race_items(list_html, kaisai_date=kdt)
        except CrawlCircuitBreakerError:
            raise
        except Exception:
            day_items = []

    if not day_items and len(site_race_prefix) == 10 and site_race_prefix.isdigit():
        v_code = site_race_prefix[4:6]
        v_name = JRA_VENUE_MAP.get(v_code, "JRA")
        day_items = [
            LiveDayRaceItem(
                site_race_id=f"{site_race_prefix}{r_no:02d}",
                norm_race_id=f"{kdt}{v_code}{r_no:02d}",
                venue_name=v_name,
                race_number=r_no,
                label=f"{v_name}{r_no}R",
            )
            for r_no in range(1, min(before_race_number, 13))
        ]

    v_clean = venue_filter.strip()
    candidates = [
        it
        for it in day_items
        if it.race_number < before_race_number
        and (not v_clean or v_clean in it.venue_name or v_clean == it.site_race_id[4:6])
    ]

    existing_completed = repository.get_existing_completed_norm_race_ids()
    has_explicit_result_links = any(it.is_result_available for it in day_items) and any(
        not it.is_result_available for it in day_items
    )

    already_cnt = 0
    skipped_uncompleted = 0
    by_venue: dict[str, list[LiveDayRaceItem]] = defaultdict(list)

    for it in sorted(candidates, key=lambda x: (x.site_race_id[:10], x.race_number)):
        if it.norm_race_id in existing_completed:
            already_cnt += 1
            continue
        if has_explicit_result_links and not it.is_result_available:
            skipped_uncompleted += 1
            continue
        by_venue[it.site_race_id[:10]].append(it)

    synced_ids: list[str] = []
    settled_tickets = 0

    for _v_prefix, v_items in sorted(by_venue.items()):
        for idx, it in enumerate(v_items):
            raw_res_html = ""
            try:
                raw_res_html = fetcher.fetch_html_text(
                    live_result_url_template.format(site_race_id=it.site_race_id)
                )
            except CrawlCircuitBreakerError:
                raise
            except Exception:
                raw_res_html = ""

            parsed = (
                parse_full_race_result_html(
                    html_text=raw_res_html,
                    race_id=it.norm_race_id,
                    site_race_id=it.site_race_id,
                )
                if raw_res_html
                else None
            )
            is_valid_completed = parsed is not None and (
                parsed.is_obstacle or any(e.finish_position == 1 for e in parsed.pre_race_entries)
            )

            if not is_valid_completed:
                try:
                    db_html = fetcher.fetch_html_text(
                        db_result_url_template.format(site_race_id=it.site_race_id)
                    )
                    parsed = parse_full_race_result_html(
                        html_text=db_html,
                        race_id=it.norm_race_id,
                        site_race_id=it.site_race_id,
                    )
                    is_valid_completed = parsed.is_obstacle or any(
                        e.finish_position == 1 for e in parsed.pre_race_entries
                    )
                except CrawlCircuitBreakerError:
                    raise
                except Exception:
                    is_valid_completed = False

            if not is_valid_completed or parsed is None:
                # 同一開催場は番号順に進行するため未確定Rが出た時点で後続Rの無駄な通信を打切る
                skipped_uncompleted += len(v_items) - idx
                break

            if parsed.is_obstacle:
                repository.record_crawl_checkpoint(
                    site_race_id=it.site_race_id,
                    norm_race_id=it.norm_race_id,
                    kaisai_date=kdt,
                    status="skipped_obstacle",
                )
                continue

            enriched_prior, _ = feature_store.enrich_entries(
                parsed.pre_race_entries,
                overwrite_core_stats=True,
            )
            repository.ingest_entries(enriched_prior)
            repository.ingest_telemetry(parsed.telemetry)
            if parsed.payouts:
                repository.ingest_payouts(parsed.payouts)
                settled_tickets += repository.settle_pending_ledger_bets()
            run_race_review(
                repository=repository,
                race_id=it.norm_race_id,
                analyzer=analyzer,
                settings=settings,
                prefer_gemini=None,
            )
            repository.record_crawl_checkpoint(
                site_race_id=it.site_race_id,
                norm_race_id=it.norm_race_id,
                kaisai_date=kdt,
                status="done",
            )
            synced_ids.append(it.norm_race_id)

    return IntradaySyncSummary(
        kaisai_date=kdt,
        venue_filter=v_clean,
        before_race_number=max(1, min(13, before_race_number)),
        already_ingested_races=already_cnt,
        newly_synced_races=len(synced_ids),
        synced_race_ids=synced_ids,
        skipped_uncompleted_races=skipped_uncompleted,
        settled_ledger_tickets=settled_tickets,
    )


def execute_live_race_pipeline(
    repository: RaceDataRepository,
    feature_store: DuckDBFeatureStore,
    pipeline: HybridKeibaPipeline,
    predictor: QuantitativePredictor,
    settings: Settings,
    fetcher: LiveHtmlFetcherProtocol,
    race_or_url: str,
    norm_race_id_override: str | None = None,
    score_mode: ScoreMode = "benter",
    dry_run: bool = True,
    total_budget: int = 5_000,
    portfolio_mode: str = "formation",
    max_tickets: int = 5,
    include_exotic_odds: bool = True,
    enable_feedback_ev: bool | None = None,
    alpha_config: AlphaHackConfig | None = None,
    sync_intraday: bool = False,
) -> LiveRacePipelineResponse:
    """当日出馬表・実オッズ取得から先行R自動同期・市場ハック推論・購入シート生成を一括実行。"""
    bundle = fetch_live_jra_race_bundle(
        fetcher=fetcher,
        race_or_url=race_or_url,
        norm_race_id_override=norm_race_id_override,
        include_exotic_odds=include_exotic_odds,
    )
    sync_summary: IntradaySyncSummary | None = None
    if sync_intraday and len(bundle.norm_race_id) >= 12 and bundle.norm_race_id[:8].isdigit():
        target_r_no = int(bundle.site_race_id[10:12])
        v_code = bundle.site_race_id[4:6]
        sync_summary = sync_intraday_prior_results(
            repository=repository,
            feature_store=feature_store,
            fetcher=fetcher,
            kaisai_date=bundle.norm_race_id[:8],
            before_race_number=target_r_no,
            venue_filter=v_code,
            site_race_prefix=bundle.site_race_id[:10],
            settings=settings,
            analyzer=pipeline.analyzer,
        )

    existing_peds = repository.get_pedigree_map([e.horse_name for e in bundle.entries])
    missing_ped = any(e.horse_name not in existing_peds for e in bundle.entries)
    if missing_ped:
        try:
            past_url = (
                f"https://race.netkeiba.com/race/shutuba_past.html?race_id={bundle.site_race_id}"
            )
            past_html = fetcher.fetch_html_text(past_url)
            ped_recs = parse_shutuba_past_pedigrees(past_html)
            if ped_recs:
                repository.upsert_horse_pedigrees(ped_recs)
        except CrawlCircuitBreakerError:
            raise
        except Exception as exc:
            logging.getLogger(__name__).debug("shutuba_past 血統自動補完スキップ: %s", exc)

    enriched, enrich_sum = feature_store.enrich_entries(
        bundle.entries,
        overwrite_core_stats=True,
    )
    ingested_horses = repository.ingest_entries(enriched)
    ingested_odds = repository.ingest_market_odds(
        bundle.market_odds,
        official_odds_datetime=bundle.official_odds_datetime,
    )

    prediction = pipeline.run_race(
        race_id=bundle.norm_race_id,
        dry_run=dry_run,
        score_mode=score_mode,
        enable_feedback_ev=enable_feedback_ev,
        alpha_config=alpha_config,
    )
    eff_mode = (
        "gemini"
        if (not dry_run and prediction.strategy and prediction.strategy.tickets)
        else portfolio_mode
    )
    eff_min_ev = (
        prediction.applied_alpha.effective_min_ev
        if prediction.applied_alpha is not None
        else settings.min_expected_value
    )
    mkt_map = repository.get_race_market_odds_map(bundle.norm_race_id)
    portfolio = build_ticket_portfolio_sheet(
        pipeline_result=prediction,
        total_budget=total_budget,
        mode=eff_mode,
        max_tickets=max_tickets,
        min_expected_value=eff_min_ev,
        stern_gamma=predictor.stern_gamma_for_mode(score_mode),
        entries=enriched,
        market_odds_map=mkt_map or None,
    )
    return LiveRacePipelineResponse(
        site_race_id=bundle.site_race_id,
        norm_race_id=bundle.norm_race_id,
        race_name=enriched[0].race_name,
        course=enriched[0].course,
        track_condition=enriched[0].track_condition,
        official_odds_datetime=bundle.official_odds_datetime,
        ingested_horses=ingested_horses,
        matched_horses=enrich_sum.matched_horses,
        matched_jockeys=enrich_sum.matched_jockeys,
        ingested_market_odds=ingested_odds,
        intraday_sync=sync_summary,
        prediction=prediction,
        portfolio=portfolio,
    )


def scan_live_day_races(
    repository: RaceDataRepository,
    feature_store: DuckDBFeatureStore,
    pipeline: HybridKeibaPipeline,
    predictor: QuantitativePredictor,
    settings: Settings,
    fetcher: LiveHtmlFetcherProtocol,
    kaisai_date: str,
    min_race_no: int = 9,
    max_race_no: int = 12,
    venue_filter: str = "",
    score_mode: ScoreMode = "benter",
    total_budget: int = 5_000,
    include_exotic_odds: bool = True,
    alpha_config: AlphaHackConfig | None = None,
    sync_intraday: bool = False,
    day_list_url_template: str = (
        "https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={kaisai_date}"
    ),
) -> DayRaceScanReport:
    """指定開催日の対象レース群を一括巡回し、実オッズ期待値・歪み倍率降順のランキングを返す。"""
    kdt = kaisai_date.strip().replace("-", "")
    list_html = fetcher.fetch_html_text(day_list_url_template.format(kaisai_date=kdt))
    day_items = parse_live_day_race_items(list_html, kaisai_date=kdt)

    v_clean = venue_filter.strip()
    sync_summary: IntradaySyncSummary | None = None
    if sync_intraday:
        sync_summary = sync_intraday_prior_results(
            repository=repository,
            feature_store=feature_store,
            fetcher=fetcher,
            kaisai_date=kdt,
            before_race_number=min(13, max_race_no),
            venue_filter=v_clean,
            preloaded_day_items=day_items,
            settings=settings,
            analyzer=pipeline.analyzer,
        )

    targets = [
        it
        for it in day_items
        if min_race_no <= it.race_number <= max_race_no
        and (not v_clean or v_clean in it.venue_name)
    ]

    scan_items: list[DayRaceScanItem] = []
    skipped = 0

    for item in targets:
        try:
            resp = execute_live_race_pipeline(
                repository=repository,
                feature_store=feature_store,
                pipeline=pipeline,
                predictor=predictor,
                settings=settings,
                fetcher=fetcher,
                race_or_url=item.site_race_id,
                norm_race_id_override=item.norm_race_id,
                score_mode=score_mode,
                dry_run=True,
                total_budget=total_budget,
                portfolio_mode="formation",
                include_exotic_odds=include_exotic_odds,
                alpha_config=alpha_config,
                sync_intraday=False,
            )
        except CrawlCircuitBreakerError:
            raise
        except Exception:
            skipped += 1
            continue

        pred = resp.prediction
        sheet = resp.portfolio
        max_ev = compute_playable_max_ev(pred.scored_horses, pred.top_exotic_candidates)
        skew_vals = [
            c.mispricing_ratio for c in pred.top_exotic_candidates if c.mispricing_ratio is not None
        ]
        max_skew = max(skew_vals) if skew_vals else 1.0
        watch_cnt = sum(1 for h in pred.scored_horses if h.feedback_signal == "next_out_value")
        alpha_b = pred.applied_alpha
        exploit_score = alpha_b.market_exploitability_score if alpha_b is not None else 0.5
        sel_regime = alpha_b.selectivity_regime if alpha_b is not None else "neutral"
        alpha_hl_cnt = (
            len(
                set(alpha_b.orthogonal_alpha_horse_numbers) | set(alpha_b.smart_money_horse_numbers)
            )
            if alpha_b is not None
            else 0
        )

        pure_top = min(pred.scored_horses, key=lambda h: h.pure_rank)
        if sheet.items:
            top_t = max(sheet.items, key=lambda t: t.estimated_ev)
            src_lbl = "実" if top_t.odds_source == "real" else "推"
            best_summary = (
                f"{top_t.bet_type} {top_t.combination} "
                f"({src_lbl}{top_t.estimated_odds}倍 / EV {top_t.estimated_ev:.2f})"
            )
        elif pred.top_exotic_candidates:
            c0 = pred.top_exotic_candidates[0]
            nums_s = "-".join(str(n) for n in c0.horse_numbers)
            o_val = c0.market_odds if c0.market_odds is not None else c0.estimated_market_odds
            ev_val = c0.expected_value if c0.expected_value is not None else c0.estimated_ev
            best_summary = f"{c0.bet_type} {nums_s} ({o_val or '-'}倍 / EV {(ev_val or 0.0):.2f})"
        else:
            best_summary = "推奨買い目なし"

        scan_items.append(
            DayRaceScanItem(
                site_race_id=item.site_race_id,
                norm_race_id=resp.norm_race_id,
                venue_name=item.venue_name,
                race_number=item.race_number,
                race_name=resp.race_name,
                course=resp.course,
                track_condition=resp.track_condition,
                head_count=resp.ingested_horses,
                should_invest=pred.decision.should_invest,
                playable_max_ev=round(max_ev, 4),
                max_mispricing_ratio=round(max_skew, 3),
                race_structure=sheet.race_structure,
                formation_label=sheet.formation_label,
                top_pick_horse_number=pure_top.horse_number,
                top_pick_horse_name=pure_top.horse_name,
                best_ticket_summary=best_summary,
                recommended_stake_yen=sheet.allocated_total,
                feedback_watch_count=watch_cnt,
                market_exploitability_score=exploit_score,
                selectivity_regime=sel_regime,
                alpha_highlight_count=alpha_hl_cnt,
            )
        )

    ranked = sorted(
        scan_items,
        key=lambda x: (x.should_invest, x.playable_max_ev, x.max_mispricing_ratio),
        reverse=True,
    )
    invest_cnt = sum(1 for x in ranked if x.should_invest)
    return DayRaceScanReport(
        kaisai_date=kdt,
        score_mode=score_mode,
        scanned_races=len(ranked),
        skipped_races=skipped,
        invest_recommended_count=invest_cnt,
        intraday_sync=sync_summary,
        rankings=ranked,
    )
