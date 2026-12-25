"""Pureアンカー×コース傾向ベイズ補正 馬券内期待値ランキング機能の単体・統合テスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from keiba_ai.__main__ import run_cli
from keiba_ai.config import Settings
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import fetch_live_jra_race_bundle, parse_shutuba_html
from keiba_ai.gemini.analyzer import GeminiRaceAnalyzer
from keiba_ai.ml.place_ev import (
    build_course_empirical_profile,
    compute_place_ev_ranking,
    format_place_ev_report_table,
)
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.pipeline import HybridKeibaPipeline, execute_place_ev_pipeline
from keiba_ai.schemas import HorseEntry, RunningStyle
from keiba_ai.web.server import DashboardApp


class _FakeFetcher:
    """外部HTTP通信を行わずに事前定義HTML/JSONを返すテスト用フェッチャー。"""

    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = mapping

    def fetch_html_text(self, url: str) -> str:
        for key, val in self._mapping.items():
            if key in url:
                return val
        raise AssertionError(f"Unexpected URL: {url}")


def _make_sample_course_history(repo: RaceDataRepository) -> None:
    """中山芝1600m（内枠有利・外枠不利）とリーク検証用未来レースをDuckDBへ登録する。"""
    past_entries: list[HorseEntry] = []
    # 過去8レース x 10頭 = 80走 (>= 60 で直接集計モードを発動)
    for r_idx in range(8):
        rid = f"2025120{r_idx + 1}0611"
        r_name = "ターコイズS" if r_idx < 3 else "冬中山マイル戦"
        # 内枠(1-2枠)が毎年好走(1,2,3着)、外枠(7-8枠)が凡走(8,9,10着)する傾向
        for h_idx in range(10):
            hno = h_idx + 1
            bracket = 1 if h_idx < 2 else (8 if h_idx >= 8 else 4)
            # 内枠2頭(0,1)が上位、外枠2頭(8,9)が下位
            pos = h_idx + 1
            name = f"サンプル馬{hno}" if r_idx < 2 else f"過去馬{r_idx}_{hno}"
            past_entries.append(
                HorseEntry(
                    race_id=rid,
                    race_name=r_name,
                    course="中山芝1600m",
                    track_condition="良",
                    bracket_number=bracket,
                    horse_number=hno,
                    horse_name=name,
                    jockey_name="川田将雅",
                    sex_age="牝4" if h_idx < 5 else "牝6",
                    weight_carried=55.0,
                    odds=3.5 + h_idx * 2.0,
                    last_3f_avg=35.0,
                    speed_index=88.0,
                    running_style=RunningStyle.STALK if h_idx < 4 else RunningStyle.CLOSER,
                    distance_change_m=-200.0 if h_idx < 3 else 200.0,
                    prev_last3f_rank_pct=0.88 if h_idx < 3 else 0.15,
                    finish_position=pos,
                )
            )

    # ターゲット日付(202612190611)より未来のレース：反対結果だがリーク遮断で無視されるべき
    future_entries: list[HorseEntry] = []
    for h_idx in range(10):
        future_entries.append(
            HorseEntry(
                race_id="202612260611",
                race_name="未来レース",
                course="中山芝1600m",
                track_condition="良",
                bracket_number=8 if h_idx < 3 else 1,
                horse_number=h_idx + 1,
                horse_name=f"未来馬{h_idx + 1}",
                jockey_name="戸崎圭太",
                sex_age="牝4",
                weight_carried=55.0,
                odds=4.0 + h_idx,
                last_3f_avg=35.0,
                speed_index=88.0,
                running_style=RunningStyle.CLOSER,
                finish_position=h_idx + 1,
            )
        )

    repo.ingest_entries([*past_entries, *future_entries])


def test_zero_leak_course_empirical_stats_and_fallback() -> None:
    """PITリーク防止境界・直接集計 vs 距離帯フォールバック・同名重賞ブレンドを検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    _make_sample_course_history(repo)

    stats = repo.fetch_prior_course_empirical_stats(
        course="中山芝1600m",
        before_race_id="202612190611",
        horse_names=["サンプル馬1", "サンプル馬9"],
        race_name="ターコイズS(G3)",
    )
    # 未来レース(202612260611)の10頭は含まれないこと (80頭のみ)
    assert len(stats["rows"]) == 80
    assert "直接集計" in stats["scope_label"]
    assert stats["horse_course_records"]["サンプル馬1"]["record_str"] == "[2-0-0-0]"
    assert stats["horse_course_records"]["サンプル馬9"]["record_str"] == "[0-0-0-2]"

    profile = build_course_empirical_profile(stats, target_race_id="202612190611")
    assert profile.total_races == 8
    assert profile.total_runners == 80
    assert profile.is_graded_blended is True
    assert profile.graded_race_count == 3

    by_key = {(b.dimension, b.bucket_key): b for b in profile.buckets}
    assert by_key[("bracket", "inner")].lift_multiplier > 1.10
    assert by_key[("bracket", "outer8")].lift_multiplier < 0.85
    assert by_key[("prev_last3f", "fast")].lift_multiplier > 1.05
    assert by_key[("prev_last3f", "slow")].lift_multiplier < 0.95
    assert by_key[("dist_rotation", "shorten")].lift_multiplier > 1.05
    assert len(profile.key_insights) >= 1

    # 標本60未満の新規コース（例: 小倉芝1600m）では距離帯フォールバックが働くこと
    fb_stats = repo.fetch_prior_course_empirical_stats(
        course="小倉芝1600m",
        before_race_id="202612191011",
    )
    assert "フォールバック" in fb_stats["scope_label"]
    assert len(fb_stats["rows"]) == 80


def test_place_ev_anti_market_trap_tail_guard_and_uniform_odds() -> None:
    """Pureアンカーによる危険人気検知・70倍以上テールガード・均一ダミーオッズ自動独立を検証。"""
    repo = RaceDataRepository(db_path=":memory:")
    _make_sample_course_history(repo)

    entries = [
        # 1番: 過剰人気(2.0倍 1人)だがPure勝率が極端に低く、外枠・距離延長でコース逆行
        HorseEntry(
            race_id="202612190611",
            race_name="ターコイズS",
            course="中山芝1600m",
            track_condition="良",
            bracket_number=8,
            horse_number=1,
            horse_name="危険人気ホース",
            jockey_name="騎手A",
            sex_age="牝6",
            weight_carried=56.0,
            odds=2.0,
            last_3f_avg=35.5,
            speed_index=86.0,
            running_style=RunningStyle.CLOSER,
            distance_change_m=200.0,
            prev_last3f_rank_pct=0.15,
        ),
        # 2番: 中穴(12.0倍)だがPure最上位＋内枠＋距離短縮＋過去同コース連続好走
        HorseEntry(
            race_id="202612190611",
            race_name="ターコイズS",
            course="中山芝1600m",
            track_condition="良",
            bracket_number=1,
            horse_number=2,
            horse_name="サンプル馬1",
            jockey_name="川田将雅",
            sex_age="牝4",
            weight_carried=55.0,
            odds=12.0,
            last_3f_avg=34.2,
            speed_index=92.0,
            running_style=RunningStyle.STALK,
            distance_change_m=-200.0,
            prev_last3f_rank_pct=0.88,
        ),
        # 3番: 超大穴(85.0倍)でもPure高め想定 -> テールガードにより真勝率が市場比1.85倍前後に抑制
        HorseEntry(
            race_id="202612190611",
            race_name="ターコイズS",
            course="中山芝1600m",
            track_condition="良",
            bracket_number=4,
            horse_number=3,
            horse_name="超大穴馬",
            jockey_name="騎手C",
            sex_age="牝4",
            weight_carried=53.0,
            odds=85.0,
            last_3f_avg=34.8,
            speed_index=89.0,
            running_style=RunningStyle.STALK,
        ),
        # 相手馬群(4〜8番)
        *[
            HorseEntry(
                race_id="202612190611",
                race_name="ターコイズS",
                course="中山芝1600m",
                track_condition="良",
                bracket_number=4,
                horse_number=i,
                horse_name=f"相手馬{i}",
                jockey_name="騎手X",
                sex_age="牝4",
                weight_carried=54.0,
                odds=15.0 + i * 2.0,
                last_3f_avg=35.2,
                speed_index=87.0,
                running_style=RunningStyle.STALK,
            )
            for i in range(4, 9)
        ],
    ]

    stats = repo.fetch_prior_course_empirical_stats(
        course="中山芝1600m",
        before_race_id="202612190611",
        horse_names=[e.horse_name for e in entries],
        race_name="ターコイズS",
    )
    profile = build_course_empirical_profile(stats, target_race_id="202612190611")
    pure_probs = {
        1: 0.06,
        2: 0.34,
        3: 0.25,
        4: 0.08,
        5: 0.08,
        6: 0.07,
        7: 0.06,
        8: 0.06,
    }
    report = compute_place_ev_ranking(
        entries=entries,
        pure_probs=pure_probs,
        course_profile=profile,
        stats_payload=stats,
        market_odds_map={"複勝:2": 2.6},
        race_id="202612190611",
        race_name="ターコイズS",
        course="中山芝1600m",
    )

    by_hno = {r.horse_number: r for r in report.rankings}
    assert by_hno[1].is_danger_favorite is True
    assert by_hno[1].tier == "危険人気"
    assert 1 in report.danger_favorites

    assert by_hno[2].course_fit_multiplier > 1.05
    assert by_hno[2].real_place_odds_min == 2.6
    assert by_hno[2].estimated_place_odds >= 2.6
    assert by_hno[2].place_expected_value > by_hno[1].place_expected_value
    assert by_hno[2].same_course_record == "[2-0-0-0]"

    # 85倍超大穴のテールガード: 1.45 * market_implied_prob (+ 再正規化マージン) かつ想定複勝抑制
    assert by_hno[3].true_win_prob <= by_hno[3].market_implied_prob * 1.75
    assert by_hno[3].estimated_place_odds <= 11.5

    # 均一ダミーオッズ時は pure_weight=1.0 かつ危険人気判定を抑制
    uniform_entries = [e.model_copy(update={"odds": 10.0}) for e in entries]
    u_report = compute_place_ev_ranking(
        entries=uniform_entries,
        pure_probs=pure_probs,
        course_profile=profile,
        stats_payload=stats,
        race_id="202612190611",
        race_name="ターコイズS",
        course="中山芝1600m",
    )
    assert u_report.is_dummy_uniform_odds is True
    assert u_report.pure_weight == 1.0
    md_table = format_place_ev_report_table(u_report)
    assert "馬券内EV" in md_table and "サンプル馬1" in md_table


def test_predraw_unnumbered_shutuba_non_persistence() -> None:
    """木曜枠順未確定（枠・馬番空欄）HTMLを仮馬番解析しつつDB非汚染で推論できることを検証。"""
    predraw_html = """<!DOCTYPE html><html><head>
    <title>ターコイズS(G3) 出馬表 | 2026年12月19日 中山11R</title></head><body>
    <h1 class="RaceName">ターコイズS</h1>
    <div class="RaceData01"><span>芝1600m</span> / 馬場:良</div>
    <table class="Shutuba_Table">
      <tr><th>枠</th><th>馬番</th><th>馬名</th><th>性齢</th><th>斤量</th><th>騎手</th><th>予想オッズ</th></tr>
      <tr><td></td><td></td><td>サンプル馬1</td><td>牝4</td><td>55.0</td><td>川田</td><td>4.2</td></tr>
      <tr><td></td><td></td><td>サンプル馬2</td><td>牝4</td><td>54.0</td><td>ルメール</td><td>6.5</td></tr>
      <tr><td></td><td></td><td>サンプル馬3</td><td>牝5</td><td>55.0</td><td>戸崎</td><td>9.8</td></tr>
      <tr><td></td><td></td><td>サンプル馬4</td><td>牝3</td><td>53.0</td><td>横山武</td><td>14.0</td></tr>
      <tr><td></td><td></td><td>サンプル馬5</td><td>牝5</td><td>54.0</td><td>松山</td><td>18.5</td></tr>
    </table></body></html>"""

    # 通常パーサーは後方互換のため引き続き ValueError を送出
    with pytest.raises(ValueError):
        parse_shutuba_html(predraw_html, race_id="202612190611", allow_unnumbered_predraw=False)

    fetcher = _FakeFetcher(
        {
            "shutuba.html": predraw_html,
            "shutuba_past.html": "<html><body></body></html>",
        }
    )
    bundle = fetch_live_jra_race_bundle(
        fetcher=fetcher,
        race_or_url="202606050511",
        norm_race_id_override="202612190611",
        allow_unnumbered_predraw=True,
    )
    assert bundle.is_predraw_unnumbered is True
    assert [e.horse_number for e in bundle.entries] == [1, 2, 3, 4, 5]
    assert all(e.bracket_number == 0 for e in bundle.entries)

    repo = RaceDataRepository(db_path=":memory:")
    _make_sample_course_history(repo)
    from keiba_ai.data.feature_store import DuckDBFeatureStore

    store = DuckDBFeatureStore(repo)
    predictor = QuantitativePredictor()
    report = execute_place_ev_pipeline(
        repository=repo,
        feature_store=store,
        predictor=predictor,
        settings=Settings(),
        fetcher=fetcher,
        race_or_url="202606050511",
        norm_race_id_override="202612190611",
        allow_unnumbered_predraw=True,
    )
    assert report.is_predraw_unnumbered is True
    assert len(report.rankings) == 5
    # 仮馬番は DB race_entries を汚染していないこと
    assert repo.get_race_entries("202612190611") == []


def test_pipeline_cli_and_web_api_place_ev(tmp_path: Path) -> None:
    """パイプライン統合・place-ev CLI・Web REST /api/place-ev & HTML表示要素を検証する。"""
    db_file = tmp_path / "place_ev.duckdb"
    repo = RaceDataRepository(db_path=db_file)
    _make_sample_course_history(repo)
    target_rid = "202612190611"
    target_entries = [
        HorseEntry(
            race_id=target_rid,
            race_name="ターコイズS",
            course="中山芝1600m",
            track_condition="良",
            bracket_number=i if i <= 8 else 8,
            horse_number=i,
            horse_name=f"サンプル馬{i}",
            jockey_name="川田将雅",
            sex_age="牝4",
            weight_carried=55.0,
            odds=2.5 + i * 2.5,
            last_3f_avg=35.0,
            speed_index=88.0,
            running_style=RunningStyle.STALK,
        )
        for i in range(1, 7)
    ]
    repo.ingest_entries(target_entries)
    repo.close()

    # 1. Pipeline.run_race 統合 & 2. Web /api/place-ev + UI HTML 検証
    app_repo = RaceDataRepository(db_path=db_file)
    pipeline = HybridKeibaPipeline(
        repository=app_repo,
        predictor=QuantitativePredictor(),
        analyzer=GeminiRaceAnalyzer(settings=Settings()),
        settings=Settings(),
    )
    pipe_res = pipeline.run_race(race_id=target_rid, dry_run=True, score_mode="benter")
    assert pipe_res.course_profile is not None
    assert pipe_res.course_profile.total_races == 8
    assert all(s.true_top3_prob is not None for s in pipe_res.scored_horses)
    assert all(s.place_expected_value is not None for s in pipe_res.scored_horses)

    app = DashboardApp(settings=Settings(), repository=app_repo)
    status_get, _, html_body = app.handle_get("/")
    assert status_get == 200
    assert "v1.12.1" in html_body
    assert "courseProfileBar" in html_body
    assert "馬券内EVランキング" in html_body
    assert "⚠️危険人気" in html_body

    status_pe, _, pe_json = app.handle_post("/api/place-ev", {"race_id": target_rid})
    assert status_pe == 200
    pe_data = json.loads(pe_json)
    assert pe_data["race_id"] == target_rid
    assert len(pe_data["rankings"]) == 6
    assert pe_data["course_profile"]["total_races"] == 8

    # entries 直接ペイロード経由も検証
    status_ent, _, ent_json = app.handle_post(
        "/api/place-ev",
        {"race_id": target_rid, "entries": [e.model_dump(mode="json") for e in target_entries]},
    )
    assert status_ent == 200
    assert len(json.loads(ent_json)["rankings"]) == 6
    app_repo.close()

    # 3. CLI place-ev --table 検証
    cli_table = run_cli(["--db", str(db_file), "place-ev", "--race-id", target_rid, "--table"])
    assert "ターコイズS" in cli_table
    assert "馬券内EV" in cli_table
    assert "サンプル馬1" in cli_table
