"""脱コモディティAI・市場ハック6施策および個別ON/OFFアブレーション基盤の単体・統合テスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from keiba_ai.__main__ import run_cli
from keiba_ai.alpha import (
    apply_market_alpha_hacks,
    compute_intraday_track_bias,
    parse_alpha_overrides,
    run_ablation_study,
)
from keiba_ai.config import PROJECT_ROOT, Settings
from keiba_ai.data.crawler import ingest_single_result_html
from keiba_ai.data.feature_store import DuckDBFeatureStore
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import parse_full_race_result_html
from keiba_ai.ml.exotic import compute_blended_exotic_tables
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.schemas import (
    AlphaHackConfig,
    HorseEntry,
    MarketOddsRecord,
    RunningStyle,
    ScoredHorse,
)
from keiba_ai.web.server import DashboardApp

HIST_CSV = PROJECT_ROOT / "data" / "sample" / "sample_historical_results.csv"
PAYOUTS_CSV = PROJECT_ROOT / "data" / "sample" / "sample_historical_payouts.csv"


def _make_runner(
    race_id: str,
    horse_number: int,
    horse_name: str,
    course: str = "阪神芝1600m",
    bracket_number: int = 1,
    odds: float = 5.0,
    speed_index: float = 95.0,
    last_3f_avg: float = 34.5,
    jockey_win_rate: float = 0.10,
    trainer_win_rate: float = 0.10,
    running_style: RunningStyle = RunningStyle.STALK,
    finish_position: int | None = None,
    qualitative_note: str = "",
    prev_outside_loss: float = 0.0,
    closing_kick_index: float = 0.0,
    distance_change_m: float = 0.0,
    high_pace_aptitude: float = 0.0,
    sex_age: str = "牡4",
) -> HorseEntry:
    return HorseEntry(
        race_id=race_id,
        race_name="テスト特別",
        course=course,
        track_condition="良",
        bracket_number=bracket_number,
        horse_number=horse_number,
        horse_name=horse_name,
        jockey_name=f"騎手{horse_number}",
        trainer_name=f"厩舎{horse_number}",
        sex_age=sex_age,
        weight_carried=57.0,
        odds=odds,
        last_3f_avg=last_3f_avg,
        speed_index=speed_index,
        jockey_win_rate=jockey_win_rate,
        trainer_win_rate=trainer_win_rate,
        running_style=running_style,
        finish_position=finish_position,
        qualitative_note=qualitative_note,
        prev_outside_loss=prev_outside_loss,
        closing_kick_index=closing_kick_index,
        distance_change_m=distance_change_m,
        high_pace_aptitude=high_pace_aptitude,
    )


def test_alpha_config_toggles_and_env_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """全6施策の環境変数ローディングと --disable-alpha / --only-alpha オーバーライドを検証する。"""
    monkeypatch.delenv("KEIBA_ALPHA_CROWD_SHIELD", raising=False)
    monkeypatch.setenv("KEIBA_ALPHA_ODDS_MOMENTUM", "0")
    settings = Settings.from_env(env_file=Path("/nonexistent/.env"))
    cfg = settings.to_alpha_config()
    assert cfg.enable_intraday_track_bias is True
    assert cfg.enable_crowd_ai_shield is False
    assert cfg.enable_odds_momentum_guard is False

    monkeypatch.setenv("KEIBA_ALPHA_CROWD_SHIELD", "true")
    assert Settings.from_env(env_file=Path("/nonexistent/.env")).enable_crowd_ai_shield is True

    only_intra = parse_alpha_overrides(cfg, only_csv="intraday_bias")
    assert only_intra.enabled_module_names() == ["intraday_bias"]

    all_off = parse_alpha_overrides(AlphaHackConfig.all_enabled(), disable_csv="all")
    assert not all_off.is_any_enabled()

    dis_two = parse_alpha_overrides(
        AlphaHackConfig.all_enabled(),
        disable_csv="pace_exotics,selectivity_gate",
    )
    assert "pace_exotics" not in dis_two.enabled_module_names()
    assert "selectivity_gate" not in dis_two.enabled_module_names()
    assert "crowd_shield" in dis_two.enabled_module_names()

    with pytest.raises(ValueError, match="未対応の alpha 施策名"):
        parse_alpha_overrides(cfg, disable_csv="unknown_hack")


def test_intraday_track_bias_zero_leak_point_in_time() -> None:
    """同日1R〜3Rの内ラチ・逃げ先行バイアスを検知し、未来の12Rは一切参照しないことを検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        # 同日 1R, 2R, 3R (すべて内枠・逃げ先行馬が1〜3着独占)
        for r_no in (1, 2, 3):
            rid = f"20261220090{r_no}"
            prior_entries = [
                _make_runner(
                    rid,
                    h,
                    f"先行内馬{r_no}_{h}",
                    bracket_number=1 if h <= 2 else min(8, h),
                    running_style=RunningStyle.ESCAPE
                    if h == 1
                    else (RunningStyle.LEAD if h <= 3 else RunningStyle.CLOSER),
                    finish_position=h,
                )
                for h in range(1, 9)
            ]
            repo.ingest_entries(prior_entries)

        # 同日未来の 12R (外枠追込ワンツースリー — 10R推論時に絶対リークしてはならない)
        future_rid = "202612200912"
        future_entries = [
            _make_runner(
                future_rid,
                h,
                f"未来外追込{h}",
                bracket_number=min(8, h),
                running_style=RunningStyle.CLOSER if h >= 6 else RunningStyle.ESCAPE,
                finish_position=9 - h,
            )
            for h in range(1, 9)
        ]
        repo.ingest_entries(future_entries)

        # 推論対象 10R
        target_rid = "202612200910"
        target_entries = [
            _make_runner(
                target_rid,
                1,
                "イン逃げ候補",
                bracket_number=1,
                odds=6.0,
                running_style=RunningStyle.ESCAPE,
            ),
            _make_runner(
                target_rid,
                2,
                "中団標準A",
                bracket_number=4,
                odds=4.0,
                running_style=RunningStyle.STALK,
            ),
            _make_runner(
                target_rid,
                3,
                "大外追込候補",
                bracket_number=8,
                odds=4.0,
                running_style=RunningStyle.CLOSER,
            ),
        ]
        repo.ingest_entries(target_entries)

        priors = repo.fetch_same_day_prior_races(target_rid, "阪神", "芝")
        assert sorted(priors.keys()) == ["202612200901", "202612200902", "202612200903"]

        bias = compute_intraday_track_bias(target_entries, priors)
        assert bias is not None
        assert bias.prior_race_count == 3
        assert bias.rail_bias_index < -0.18
        assert bias.style_bias_index < -0.18
        assert "内ラチ有利" in bias.bias_label

        predictor = QuantitativePredictor()
        base_scored = predictor.score_race(target_entries, mode="pure")
        base_by_num = {s.horse_number: s for s in base_scored}

        only_intra = parse_alpha_overrides(AlphaHackConfig.all_disabled(), only_csv="intraday_bias")
        adj_scored, bundle = apply_market_alpha_hacks(
            entries=target_entries,
            scored_horses=base_scored,
            alpha_config=only_intra,
            repository=repo,
        )
        adj_by_num = {s.horse_number: s for s in adj_scored}
        assert bundle.intraday_bias is not None
        assert adj_by_num[1].win_prob > base_by_num[1].win_prob
        assert adj_by_num[3].win_prob < base_by_num[3].win_prob
        assert "🏟当日馬場バイアス適合" in adj_by_num[1].alpha_tags

        # OFF にした場合は補正量 0.0 に戻ること
        off_scored, _ = apply_market_alpha_hacks(
            entries=target_entries,
            scored_horses=base_scored,
            alpha_config=AlphaHackConfig.all_disabled(),
            repository=repo,
        )
        off_by_num = {s.horse_number: s for s in off_scored}
        assert off_by_num[1].win_prob == pytest.approx(base_by_num[1].win_prob, abs=1e-6)
    finally:
        repo.close()


def test_crowd_ai_shield_overbet_trap_and_orthogonal_alpha() -> None:
    """大衆AIプロキシによるAI過剰人気トラップ減点と非混雑アルファ加点を検証する。"""
    rid = "202612200611"
    entries = [
        # 1番: 騎手・指数・上がりの表面値が高く大衆AI 1位になるが、深層文脈勝率は低いと想定
        _make_runner(
            rid,
            1,
            "AI過剰人気馬",
            odds=2.4,
            speed_index=104.0,
            last_3f_avg=33.6,
            jockey_win_rate=0.24,
            trainer_win_rate=0.18,
        ),
        # 2番: 表面の騎手勝率は地味で大衆AI評価は低いが、深層Pure ML勝率が高い非混雑アルファ馬
        _make_runner(
            rid,
            2,
            "非混雑アルファ馬",
            odds=8.5,
            speed_index=96.0,
            last_3f_avg=34.4,
            jockey_win_rate=0.06,
            trainer_win_rate=0.07,
        ),
        _make_runner(rid, 3, "平均馬C", odds=6.0, speed_index=95.0, last_3f_avg=34.5),
        _make_runner(rid, 4, "平均馬D", odds=9.0, speed_index=94.0, last_3f_avg=34.6),
    ]
    # 深層ML側では2番が最上位・1番が低評価だったケースを構築
    synthetic_scored = [
        ScoredHorse(
            horse_number=1,
            horse_name="AI過剰人気馬",
            odds=2.4,
            raw_score=0.1,
            win_prob=0.22,
            expected_value=0.528,
            pure_win_prob=0.18,
            pure_rank=3,
            market_rank=1,
            rank_divergence=-2,
        ),
        ScoredHorse(
            horse_number=2,
            horse_name="非混雑アルファ馬",
            odds=8.5,
            raw_score=0.9,
            win_prob=0.38,
            expected_value=3.23,
            pure_win_prob=0.42,
            pure_rank=1,
            market_rank=3,
            rank_divergence=2,
        ),
        ScoredHorse(
            horse_number=3,
            horse_name="平均馬C",
            odds=6.0,
            raw_score=0.3,
            win_prob=0.22,
            expected_value=1.32,
            pure_win_prob=0.22,
            pure_rank=2,
            market_rank=2,
            rank_divergence=0,
        ),
        ScoredHorse(
            horse_number=4,
            horse_name="平均馬D",
            odds=9.0,
            raw_score=0.0,
            win_prob=0.18,
            expected_value=1.62,
            pure_win_prob=0.18,
            pure_rank=4,
            market_rank=4,
            rank_divergence=0,
        ),
    ]

    only_crowd = parse_alpha_overrides(AlphaHackConfig.all_disabled(), only_csv="crowd_shield")
    adj, bundle = apply_market_alpha_hacks(
        entries=entries,
        scored_horses=synthetic_scored,
        alpha_config=only_crowd,
    )
    by_num = {s.horse_number: s for s in adj}
    assert by_num[1].crowd_ai_rank == 1
    assert 1 in bundle.ai_trap_horse_numbers
    assert 2 in bundle.orthogonal_alpha_horse_numbers
    assert "🤖AI過剰人気警戒" in by_num[1].alpha_tags
    assert "💎非混雑アルファ" in by_num[2].alpha_tags
    assert by_num[1].win_prob < 0.22
    assert by_num[2].win_prob > 0.38


def test_steward_incident_html_zero_leak_and_next_race_trouble_alpha() -> None:
    """確定結果HTMLの制裁・備考欄が事前シェルへリークせず、次走以降のPIT推論でのみ効くことを検証する。"""
    result_html = """
    <html><body>
      <div class="RaceName">テストステークス</div>
      <div class="RaceData01">芝右1600m / 馬場:良</div>
      <table>
        <tr>
          <th>着順</th><th>枠番</th><th>馬番</th><th>馬名</th>
          <th>性齢</th><th>斤量</th><th>騎手</th><th>タイム</th>
          <th>通過</th><th>上り</th><th>単勝</th><th>馬体重</th><th>備考</th>
        </tr>
        <tr>
          <td>1</td><td>1</td><td>1</td><td>ラッキーウィナー</td>
          <td>牡4</td><td>57.0</td><td>ルメール</td><td>1:33.2</td>
          <td>2-2</td><td>33.8</td><td>2.5</td><td>488(+2)</td><td></td>
        </tr>
        <tr>
          <td>5</td><td>4</td><td>4</td><td>ラフオフェンダー</td>
          <td>牡4</td><td>57.0</td><td>川田</td><td>1:33.9</td>
          <td>3-3</td><td>34.4</td><td>4.2</td><td>500(0)</td><td></td>
        </tr>
        <tr>
          <td>6</td><td>6</td><td>6</td><td>アンラッキーホース</td>
          <td>牝4</td><td>55.0</td><td>松山</td><td>1:34.0</td>
          <td>7-7</td><td>33.6</td><td>9.5</td><td>462(-4)</td><td>出遅れ</td>
        </tr>
      </table>
      <table>
        <tr><th>ラップ</th><td>12.3 - 10.9 - 11.3 - 11.5 - 11.4 - 11.2 - 11.1 - 11.5</td></tr>
        <tr>
          <th>制裁</th>
          <td>ラフオフェンダー号は、最後の直線で外側に斜行したため、アンラッキーホース号の進路が狭くなった。</td>
        </tr>
      </table>
      <table>
        <tr><th>単勝</th><td>1</td><td>250円</td><td>1人気</td></tr>
      </table>
    </body></html>
    """
    prior_rid = "202612060911"
    parsed = parse_full_race_result_html(result_html, race_id=prior_rid)
    # ゼロリーク検証: 当該レースの事前シェルには備考・制裁が一切入らないこと
    assert all(e.qualitative_note == "" for e in parsed.pre_race_entries)
    tel_by_num = {t.horse_number: t for t in parsed.telemetry}
    assert "進路狭不利" in tel_by_num[6].realized_incident_note
    assert "出遅れ" in tel_by_num[6].realized_incident_note
    assert "斜行癖注意" in tel_by_num[4].realized_incident_note

    repo = RaceDataRepository(db_path=":memory:")
    try:
        ingest_single_result_html(
            repository=repo,
            feature_store=DuckDBFeatureStore(repo),
            html_text=result_html,
            norm_race_id=prior_rid,
            settings=Settings(auto_gemini_review_on_ledger=False),
        )
        # 過去時点 (prior_rid より前) からは絶対に参照されないこと
        assert repo.fetch_prior_horse_incident_notes(["アンラッキーホース"], "202612010911") == {}

        # 次走 (202612200911 > 202612060911) ではPIT取得され trouble_notes 施策が反応すること
        next_rid = "202612200911"
        inc_map = repo.fetch_prior_horse_incident_notes(
            ["アンラッキーホース", "ラフオフェンダー"],
            before_race_id=next_rid,
        )
        assert "進路狭不利" in inc_map["アンラッキーホース"][1]

        next_entries = [
            _make_runner(
                next_rid, 1, "アンラッキーホース", odds=9.0, qualitative_note="初ブリンカー"
            ),
            _make_runner(next_rid, 2, "ラフオフェンダー", odds=4.0),
            _make_runner(next_rid, 3, "ノーマルホース", odds=3.5),
        ]
        predictor = QuantitativePredictor()
        base_sc = predictor.score_race(next_entries, mode="pure")
        base_map = {s.horse_number: s for s in base_sc}

        only_trb = parse_alpha_overrides(AlphaHackConfig.all_disabled(), only_csv="trouble_notes")
        adj_sc, _ = apply_market_alpha_hacks(
            entries=next_entries,
            scored_horses=base_sc,
            alpha_config=only_trb,
            repository=repo,
        )
        adj_map = {s.horse_number: s for s in adj_sc}
        assert "🩹前走不利巻き返し" in adj_map[1].alpha_tags
        assert "⚙条件変り触媒" in adj_map[1].alpha_tags
        assert adj_map[1].win_prob > base_map[1].win_prob
        assert adj_map[2].win_prob < base_map[2].win_prob
    finally:
        repo.close()


def test_time_series_odds_momentum_and_bot_shrinkage_guard() -> None:
    """時系列単勝オッズの急落（スマートマネー流入）検知と大衆AI人気馬の縮小防衛を検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        rid = "202612200911"
        repo.ingest_market_odds(
            [
                MarketOddsRecord(race_id=rid, bet_type="単勝", combination="1", odds=3.2),
                MarketOddsRecord(race_id=rid, bet_type="単勝", combination="2", odds=4.5),
                MarketOddsRecord(race_id=rid, bet_type="単勝", combination="3", odds=15.0),
            ],
            captured_at="2026-12-20T05:30:00+00:00",
        )
        repo.ingest_market_odds(
            [
                MarketOddsRecord(race_id=rid, bet_type="単勝", combination="1", odds=3.2),
                MarketOddsRecord(race_id=rid, bet_type="単勝", combination="2", odds=6.0),
                MarketOddsRecord(race_id=rid, bet_type="単勝", combination="3", odds=10.5),
            ],
            captured_at="2026-12-20T06:25:00+00:00",
        )
        entries = [
            _make_runner(
                rid,
                1,
                "AI本命ソフトオッズ",
                odds=3.2,
                speed_index=108.0,
                last_3f_avg=33.4,
                jockey_win_rate=0.25,
            ),
            _make_runner(rid, 2, "人気急落馬", odds=6.0, speed_index=94.0, last_3f_avg=34.8),
            _make_runner(
                rid, 3, "スマートマネー穴馬", odds=10.5, speed_index=93.0, last_3f_avg=34.6
            ),
        ]
        predictor = QuantitativePredictor()
        base_sc = predictor.score_race(entries, mode="benter")
        only_mom = parse_alpha_overrides(AlphaHackConfig.all_disabled(), only_csv="odds_momentum")
        adj_sc, bundle = apply_market_alpha_hacks(
            entries=entries,
            scored_horses=base_sc,
            alpha_config=only_mom,
            repository=repo,
        )
        by_num = {s.horse_number: s for s in adj_sc}
        assert bundle.odds_snapshot_count == 2
        assert 3 in bundle.smart_money_horse_numbers
        assert by_num[3].odds_drop_pct == pytest.approx(-0.30, abs=1e-3)
        assert any("スマートマネー" in t for t in by_num[3].alpha_tags)
        assert any("オッズ急騰" in t for t in by_num[2].alpha_tags)
        assert by_num[1].effective_odds_factor < 1.0
    finally:
        repo.close()


def test_pace_correlated_exotics_and_ablation_cli_and_web_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """展開相関MC連勝式の共分散効果および ablation CLI / Web API 個別トグル動作を検証する。"""
    rid = "202612200711"
    entries = [
        _make_runner(rid, 1, "逃げA", running_style=RunningStyle.ESCAPE),
        _make_runner(rid, 2, "逃げB", running_style=RunningStyle.ESCAPE),
        _make_runner(rid, 3, "先行C", running_style=RunningStyle.LEAD),
        _make_runner(rid, 4, "先行D", running_style=RunningStyle.LEAD),
        _make_runner(rid, 5, "追込E", running_style=RunningStyle.CLOSER, high_pace_aptitude=2.0),
        _make_runner(rid, 6, "追込F", running_style=RunningStyle.CLOSER, high_pace_aptitude=2.0),
    ]
    probs = {1: 0.20, 2: 0.18, 3: 0.18, 4: 0.16, 5: 0.14, 6: 0.14}
    stern_only = compute_blended_exotic_tables(probs, entries=entries, mc_weight=0.0)
    corr_mc = compute_blended_exotic_tables(
        probs,
        entries=entries,
        mc_weight=0.75,
        intraday_style_bias=0.6,
    )
    # 先行過多+差しバイアス下では追込同士 (5-6) の馬連同時確率が独立仮定より上昇すること
    idx5, idx6 = stern_only.index_map[5], stern_only.index_map[6]
    assert float(corr_mc.quinella[idx5, idx6]) > float(stern_only.quinella[idx5, idx6])

    # ablation CLI と Web API (/api/ablation, /api/predict の disable_alpha 切替) を一括検証
    temp_db = tmp_path / "alpha_ablation.duckdb"
    monkeypatch.setenv("KEIBA_DUCKDB_PATH", str(temp_db))

    ab_json = run_cli(
        [
            "ablation",
            "--csv",
            str(HIST_CSV),
            "--payouts-csv",
            str(PAYOUTS_CSV),
            "--split",
            "all",
            "--min-ev",
            "1.02",
        ]
    )
    ab_data = json.loads(ab_json)
    assert ab_data["evaluated_races"] == 8
    assert ab_data["payout_matched_races"] == 8
    variant_names = {v["variant_name"] for v in ab_data["variants"]}
    assert "baseline_off" in variant_names
    assert "all_enabled" in variant_names
    assert "only_intraday_bias" in variant_names
    assert "without_crowd_shield" in variant_names

    # 直接 run_ablation_study 関数も検証
    repo = RaceDataRepository(db_path=temp_db)
    try:
        completed = repo.get_completed_races()
        sample_rid = next(iter(completed))
        payouts = repo.get_payout_lookup()
        rep_fast = run_ablation_study(
            completed_races=completed,
            payout_lookup=payouts,
            predictor=QuantitativePredictor(),
            include_leave_one_out=False,
        )
        assert len(rep_fast.variants) == 8
    finally:
        repo.close()

    settings = Settings(duckdb_path=temp_db)
    app = DashboardApp(settings=settings)
    try:
        st_ab, _, body_ab = app.handle_get("/api/ablation?strategy=flat")
        assert st_ab == 200
        assert json.loads(body_ab)["evaluated_races"] == 8

        st_on, _, body_on = app.handle_post(
            "/api/predict",
            {"race_id": sample_rid, "dry_run": True, "disable_alpha": ""},
        )
        assert st_on == 200
        res_on = json.loads(body_on)
        assert res_on["applied_alpha"] is not None
        assert len(res_on["applied_alpha"]["enabled_modules"]) == 5
        assert "crowd_shield" not in res_on["applied_alpha"]["enabled_modules"]

        st_all, _, body_all = app.handle_post(
            "/api/predict",
            {"race_id": sample_rid, "dry_run": True, "only_alpha": "all"},
        )
        assert st_all == 200
        assert len(json.loads(body_all)["applied_alpha"]["enabled_modules"]) == 6

        st_off, _, body_off = app.handle_post(
            "/api/predict",
            {"race_id": sample_rid, "dry_run": True, "disable_alpha": "all"},
        )
        assert st_off == 200
        res_off = json.loads(body_off)
        assert res_off["applied_alpha"] is None
    finally:
        app.close()
