"""AI自動回顧＆次走反省フィードバックループ（定量自動回顧・Gemini深掘り・ゼロリークFB注入）の検証テスト。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from pydantic import SecretStr

from keiba_ai.__main__ import run_cli
from keiba_ai.config import Settings
from keiba_ai.data.crawler import ingest_single_result_html
from keiba_ai.data.feature_store import DuckDBFeatureStore
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.gemini.analyzer import GeminiRaceAnalyzer
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.pipeline import HybridKeibaPipeline
from keiba_ai.review.engine import build_quantitative_race_review, run_race_review
from keiba_ai.schemas import (
    GeminiHorseSignalItem,
    GeminiPostMortemOutput,
    HorseEntry,
    PortfolioTicketItem,
    RaceStrategyReport,
    RaceTelemetryRecord,
    RecommendedTicket,
    RunningStyle,
    TicketPortfolioSheet,
)
from keiba_ai.web.server import DashboardApp

SAMPLE_SHUTUBA_HTML = (
    Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_shutuba.html"
)
SAMPLE_RESULT_HTML = (
    Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_race_result.html"
)


@dataclass
class _FakeDecisionAnswer:
    noul: float = 0.0
    confidence: float = 0.0
    choice: str = ""


@dataclass
class _FakeDecisionResponse:
    answers: dict[str, _FakeDecisionAnswer]


@dataclass
class _FakeInteractionResponse:
    output_text: str


class _FakeDecisionsResource:
    def __init__(self, invest_prob: float = 0.82, pace: str = "slow_pace") -> None:
        self.invest_prob = invest_prob
        self.pace = pace
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> _FakeDecisionResponse:
        self.calls.append(kwargs)
        return _FakeDecisionResponse(
            answers={
                "should_invest": _FakeDecisionAnswer(noul=self.invest_prob, confidence=0.90),
                "pace_scenario": _FakeDecisionAnswer(choice=self.pace),
            }
        )


class _RoutingInteractionsResource:
    """要求された JSON スキーマに応じて戦略レポートまたは事後回顧レポートを返却するモック。"""

    def __init__(
        self,
        strategy_report: RaceStrategyReport,
        post_mortem_output: GeminiPostMortemOutput,
    ) -> None:
        self.strategy_report = strategy_report
        self.post_mortem_output = post_mortem_output
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> _FakeInteractionResponse:
        self.calls.append(kwargs)
        resp_fmt = kwargs.get("response_format", {})
        schema = resp_fmt.get("schema", {}) if isinstance(resp_fmt, dict) else {}
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        if "failure_category" in props:
            return _FakeInteractionResponse(output_text=self.post_mortem_output.model_dump_json())
        return _FakeInteractionResponse(output_text=self.strategy_report.model_dump_json())


class _FakeClient:
    def __init__(
        self,
        interactions: _RoutingInteractionsResource | None = None,
        decisions: _FakeDecisionsResource | None = None,
    ) -> None:
        self.interactions = interactions
        self.decisions = decisions


def _make_entry(
    race_id: str,
    horse_number: int,
    horse_name: str,
    odds: float,
    style: RunningStyle,
    finish_position: int | None = None,
    bracket_number: int = 0,
    course: str = "東京芝1800m",
    speed_index: float = 95.0,
    last_3f_avg: float = 34.4,
) -> HorseEntry:
    return HorseEntry(
        race_id=race_id,
        race_name="テスト特別",
        course=course,
        track_condition="良",
        horse_number=horse_number,
        horse_name=horse_name,
        jockey_name=f"騎手{horse_number}",
        weight_carried=57.0,
        odds=odds,
        last_3f_avg=last_3f_avg,
        speed_index=speed_index,
        running_style=style,
        finish_position=finish_position,
        bracket_number=bracket_number or horse_number,
    )


def test_quantitative_review_extracts_value_and_trap_signals() -> None:
    """定量自動回顧が外回しロス・展開逆行の次走妙味馬とスロー恵まれ危険馬を検知することを検証する。"""
    rid = "202610100511"
    entries = [
        _make_entry(
            rid, 1, "ウチエグミ", 6.5, RunningStyle.ESCAPE, finish_position=2, bracket_number=1
        ),
        _make_entry(
            rid, 2, "スロー逃げ勝", 3.2, RunningStyle.LEAD, finish_position=1, bracket_number=2
        ),
        _make_entry(
            rid, 3, "ヘイボンサン", 9.0, RunningStyle.LEAD, finish_position=5, bracket_number=3
        ),
        _make_entry(
            rid, 4, "ソトマワシ鬼脚", 8.4, RunningStyle.CLOSER, finish_position=3, bracket_number=7
        ),
        _make_entry(
            rid, 5, "コウソクシスイ", 12.0, RunningStyle.STALK, finish_position=4, bracket_number=8
        ),
        _make_entry(
            rid, 6, "シンガリバ", 45.0, RunningStyle.CLOSER, finish_position=6, bracket_number=6
        ),
    ]
    telemetry = [
        # 1番: 内ラチ沿い(ロス0)・スロー前残りに恵まれ2着だが素点指数は5位(86.0)・上り対R -0.45s
        RaceTelemetryRecord(
            race_id=rid,
            horse_number=1,
            horse_name="ウチエグミ",
            realized_speed_fig=86.0,
            realized_last3f=34.85,
            realized_closing_kick=-0.45,
            realized_outside_loss=0.0,
            realized_style=RunningStyle.ESCAPE,
            race_pace_diff=1.5,
        ),
        RaceTelemetryRecord(
            race_id=rid,
            horse_number=2,
            horse_name="スロー逃げ勝",
            realized_speed_fig=97.0,
            realized_last3f=34.20,
            realized_closing_kick=0.20,
            realized_outside_loss=0.0,
            realized_style=RunningStyle.LEAD,
            race_pace_diff=1.5,
        ),
        RaceTelemetryRecord(
            race_id=rid,
            horse_number=3,
            horse_name="ヘイボンサン",
            realized_speed_fig=90.5,
            realized_last3f=34.70,
            realized_closing_kick=-0.30,
            realized_outside_loss=1.0,
            realized_style=RunningStyle.LEAD,
            race_pace_diff=1.5,
        ),
        # 4番: スロー前残り逆行 + 3〜4角外回しロス 3.0 を抱えつつ上がり最速 (+0.85s) で3着
        RaceTelemetryRecord(
            race_id=rid,
            horse_number=4,
            horse_name="ソトマワシ鬼脚",
            realized_speed_fig=98.5,
            realized_last3f=33.55,
            realized_closing_kick=0.85,
            realized_outside_loss=3.0,
            realized_style=RunningStyle.CLOSER,
            race_pace_diff=1.5,
        ),
        RaceTelemetryRecord(
            race_id=rid,
            horse_number=5,
            horse_name="コウソクシスイ",
            realized_speed_fig=96.5,
            realized_last3f=34.05,
            realized_closing_kick=0.35,
            realized_outside_loss=2.0,
            realized_style=RunningStyle.STALK,
            race_pace_diff=1.5,
        ),
        RaceTelemetryRecord(
            race_id=rid,
            horse_number=6,
            horse_name="シンガリバ",
            realized_speed_fig=83.0,
            realized_last3f=35.20,
            realized_closing_kick=-0.80,
            realized_outside_loss=0.0,
            realized_style=RunningStyle.CLOSER,
            race_pace_diff=1.5,
        ),
    ]

    report = build_quantitative_race_review(
        race_id=rid,
        entries=entries,
        telemetry=telemetry,
    )
    assert report.realized_pace == "slow_pace"
    assert "前残り" in report.track_bias_label

    sig_by_num = {s.horse_number: s for s in report.horse_signals}
    assert 4 in sig_by_num
    assert sig_by_num[4].signal_type == "next_out_value"
    assert sig_by_num[4].logit_adjustment > 0.0
    assert "外回し距離ロス大" in sig_by_num[4].tags

    assert 1 in sig_by_num
    assert sig_by_num[1].signal_type == "overbet_trap"
    assert sig_by_num[1].logit_adjustment < 0.0


def test_closed_loop_ledger_gemini_review_and_next_out_feedback_injection() -> None:
    """事前予想保存 -> 台帳自動Gemini回顧 -> 次走FB注入・EV補正ON/OFF・ゼロリークを検証する。"""
    r1_id = "202610180511"
    r2_id = "202611150511"
    r0_earlier_id = "202609200511"

    pre_strategy = RaceStrategyReport(
        race_id=r1_id,
        pace_analysis="スロー瞬発力戦想定で2番先行押し切り本命。",
        top_pick_horse_number=2,
        value_pick_horse_numbers=[3],
        risk_factors=["前崩れのハイペース化"],
        tickets=[
            RecommendedTicket(
                bet_type="単勝",
                horse_numbers=[2],
                allocation_pct=100,
                rationale="スロー先行有利想定",
            )
        ],
    )
    post_mortem = GeminiPostMortemOutput(
        failure_category="pace_misread",
        executive_summary=(
            "想定スローに反してハイペースとなり先行2番が失速。外回しで2着の4番が最も強い内容。"
        ),
        pace_and_bias_diagnosis="前半3Fが速く差し有利へ反転。4角外3頭分を回した4番は負けて強し。",
        course_lesson=(
            "東京芝1800m(良): 先行勢が揃った際はスロー決め打ちを避け、"
            "外差し持続力馬を軸に据えること。"
        ),
        next_out_horses=[
            GeminiHorseSignalItem(
                horse_number=4,
                signal_type="next_out_value",
                severity=0.92,
                tags=["外回し距離ロス大", "負けて強し"],
                reason="大外を回して上がり最速2着。次走東京マイル〜1800mで確勝級。",
            ),
            # 幻覚馬番 (99番) はサニタイズ除外されること
            GeminiHorseSignalItem(
                horse_number=99,
                signal_type="overbet_trap",
                severity=0.80,
                tags=["幻覚除外検証"],
                reason="存在しない馬番",
            ),
        ],
    )

    fake_decisions = _FakeDecisionsResource(invest_prob=0.84, pace="slow_pace")
    fake_interactions = _RoutingInteractionsResource(
        strategy_report=pre_strategy,
        post_mortem_output=post_mortem,
    )
    settings = Settings(
        gemini_api_key=SecretStr("mock-key"),
        min_expected_value=1.01,
        min_decision_prob=0.55,
        enable_feedback_ev_adjustment=True,
        max_feedback_logit_delta=0.10,
        auto_gemini_review_on_ledger=True,
    )

    repo = RaceDataRepository(db_path=":memory:")
    try:
        analyzer = GeminiRaceAnalyzer(
            settings=settings,
            v1_client=_FakeClient(interactions=fake_interactions),
            v1beta_client=_FakeClient(decisions=fake_decisions),
        )
        predictor = QuantitativePredictor()
        pipeline = HybridKeibaPipeline(
            repository=repo,
            predictor=predictor,
            analyzer=analyzer,
            settings=settings,
        )

        # 1. R1 発走前の予想を実行 -> 事前予測スナップショットが保存されること
        r1_pre = [
            _make_entry(r1_id, 1, "リアルヴィクター", 5.5, RunningStyle.STALK, speed_index=96.0),
            _make_entry(r1_id, 2, "ハイペースシッソク", 2.4, RunningStyle.ESCAPE, speed_index=98.0),
            _make_entry(r1_id, 3, "ミドルランナー", 7.0, RunningStyle.LEAD, speed_index=94.0),
            _make_entry(r1_id, 4, "ツギソウミョウミ", 6.8, RunningStyle.CLOSER, speed_index=97.0),
        ]
        repo.ingest_entries(r1_pre)
        pre_res = pipeline.run_race(r1_id, dry_run=False)
        assert pre_res.strategy is not None

        # 後から dry_run=True を実行しても既存のフルGemini戦略スナップショットが上書き消失しないこと
        pipeline.run_race(r1_id, dry_run=True)
        snap = repo.get_prediction_snapshot(r1_id)
        assert snap is not None
        assert snap.strategy is not None
        assert snap.top_pick_horse_number == 2

        # 2. 実戦ベット台帳へ記録し、R1 確定結果・テレメトリを登録して自動回顧を実行
        sheet = TicketPortfolioSheet(
            race_id=r1_id,
            race_name="テスト特別",
            mode="gemini",
            ev_gate_passed=True,
            total_budget=1_000,
            allocated_total=1_000,
            synthetic_odds=2.4,
            expected_return_yen=1_100,
            expected_roi_pct=110.0,
            items=[
                PortfolioTicketItem(
                    bet_type="単勝",
                    combination="2",
                    horse_numbers=[2],
                    hit_prob=0.45,
                    estimated_odds=2.4,
                    estimated_ev=1.08,
                    stake_yen=1_000,
                    expected_payout_yen=2_400,
                    odds_source="win_real",
                )
            ],
        )
        repo.record_portfolio_to_ledger(sheet=sheet, score_mode="gemini")

        r1_done = [
            r1_pre[0].model_copy(update={"finish_position": 1}),
            r1_pre[1].model_copy(update={"finish_position": 4}),
            r1_pre[2].model_copy(update={"finish_position": 3}),
            r1_pre[3].model_copy(update={"finish_position": 2}),
        ]
        repo.ingest_entries(r1_done)
        repo.ingest_telemetry(
            [
                RaceTelemetryRecord(
                    race_id=r1_id,
                    horse_number=1,
                    horse_name="リアルヴィクター",
                    realized_speed_fig=98.0,
                    realized_last3f=34.0,
                    realized_closing_kick=1.1,
                    realized_outside_loss=1.0,
                    realized_style=RunningStyle.STALK,
                    race_pace_diff=-1.4,
                ),
                RaceTelemetryRecord(
                    race_id=r1_id,
                    horse_number=2,
                    horse_name="ハイペースシッソク",
                    realized_speed_fig=88.0,
                    realized_last3f=36.1,
                    realized_closing_kick=-1.0,
                    realized_outside_loss=0.0,
                    realized_style=RunningStyle.ESCAPE,
                    race_pace_diff=-1.4,
                ),
                RaceTelemetryRecord(
                    race_id=r1_id,
                    horse_number=3,
                    horse_name="ミドルランナー",
                    realized_speed_fig=92.0,
                    realized_last3f=35.0,
                    realized_closing_kick=0.1,
                    realized_outside_loss=0.0,
                    realized_style=RunningStyle.LEAD,
                    race_pace_diff=-1.4,
                ),
                RaceTelemetryRecord(
                    race_id=r1_id,
                    horse_number=4,
                    horse_name="ツギソウミョウミ",
                    realized_speed_fig=99.0,
                    realized_last3f=33.7,
                    realized_closing_kick=1.4,
                    realized_outside_loss=3.0,
                    realized_style=RunningStyle.CLOSER,
                    race_pace_diff=-1.4,
                ),
            ]
        )

        # 台帳登録レースのため prefer_gemini=None で自動的に Gemini 深掘り回顧へ昇格すること
        rev_report = run_race_review(
            repository=repo,
            race_id=r1_id,
            predictor=predictor,
            analyzer=analyzer,
            settings=settings,
            prefer_gemini=None,
        )
        assert rev_report.review_mode == "gemini"
        assert rev_report.failure_category == "pace_misread"
        assert all(s.horse_number != 99 for s in rev_report.horse_signals)
        assert any(
            s.horse_name == "ツギソウミョウミ" and s.signal_type == "next_out_value"
            for s in rev_report.horse_signals
        )

        # 3. ゼロリーク PIT 検証: R1 より前の日付の推論には未来の回顧が漏洩しないこと
        r0_entries = [
            _make_entry(r0_earlier_id, 1, "ツギソウミョウミ", 6.0, RunningStyle.CLOSER),
            _make_entry(r0_earlier_id, 2, "ベツノウマ", 3.0, RunningStyle.LEAD),
        ]
        repo.ingest_entries(r0_entries)
        r0_pred = pipeline.run_race(r0_earlier_id, dry_run=True)
        assert r0_pred.applied_feedback is None
        assert all(h.feedback_signal is None for h in r0_pred.scored_horses)

        # 4. 次走 R2 (r2_id > r1_id) 出走時に自動FB注入 + 微小EV補正が機能すること
        r2_entries = [
            _make_entry(r2_id, 1, "ツギソウミョウミ", 6.0, RunningStyle.CLOSER, speed_index=96.0),
            _make_entry(r2_id, 2, "ライバルエース", 2.8, RunningStyle.LEAD, speed_index=96.5),
            _make_entry(r2_id, 3, "ライバルサシ", 5.0, RunningStyle.STALK, speed_index=95.5),
        ]
        repo.ingest_entries(r2_entries)

        # (a) 微小EV補正 OFF: 勝率・EV は純粋スコアと一致しつつプロンプト注入は維持される
        r2_no_ev = pipeline.run_race(r2_id, dry_run=True, enable_feedback_ev=False)
        assert r2_no_ev.applied_feedback is not None
        assert r2_no_ev.applied_feedback.applied_ev_adjustment is False
        h1_no_ev = next(h for h in r2_no_ev.scored_horses if h.horse_name == "ツギソウミョウミ")
        assert h1_no_ev.feedback_signal == "next_out_value"
        assert h1_no_ev.feedback_prob_delta == 0.0

        # (b) 微小EV補正 ON + Gemini フル推論: 上限付き微小補正とプロンプトへの回顧FB注入を確認
        r2_full = pipeline.run_race(r2_id, dry_run=False, enable_feedback_ev=True)
        assert r2_full.applied_feedback is not None
        assert r2_full.applied_feedback.applied_ev_adjustment is True
        assert abs(sum(h.win_prob for h in r2_full.scored_horses) - 1.0) < 1e-3
        h1_on = next(h for h in r2_full.scored_horses if h.horse_name == "ツギソウミョウミ")
        assert 0.0 < h1_on.feedback_prob_delta <= 0.04
        assert h1_on.expected_value > h1_no_ev.expected_value

        last_prompt = str(fake_interactions.calls[-1]["input"])
        assert "過去レースAI自動回顧フィードバック" in last_prompt
        assert "ツギソウミョウミ" in last_prompt
        assert "東京芝1800m(良)" in last_prompt

        # 5. 鮮度切れ自動失効検証: 2走消化後の3走目では古い次走シグナルが自動失効すること
        repo.ingest_entries(
            [e.model_copy(update={"finish_position": i + 1}) for i, e in enumerate(r2_entries)]
        )
        r3_mid = "202611290511"
        repo.ingest_entries(
            [
                _make_entry(
                    r3_mid, 1, "ツギソウミョウミ", 5.0, RunningStyle.CLOSER, finish_position=3
                ),
                _make_entry(r3_mid, 2, "ライバルエース", 2.5, RunningStyle.LEAD, finish_position=1),
            ]
        )
        r4_expired = "202612130511"
        repo.ingest_entries(
            [
                _make_entry(r4_expired, 1, "ツギソウミョウミ", 5.5, RunningStyle.CLOSER),
                _make_entry(r4_expired, 2, "ライバルエース", 2.6, RunningStyle.LEAD),
            ]
        )
        r4_pred = pipeline.run_race(r4_expired, dry_run=True)
        h1_expired = next(h for h in r4_pred.scored_horses if h.horse_name == "ツギソウミョウミ")
        assert h1_expired.feedback_signal is None
    finally:
        repo.close()


def test_cli_and_web_auto_review_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """結果HTML取込時の即時自動回顧、CLI サブコマンド、Web API エンドポイントを検証する。"""
    db_file = tmp_path / "review_cli_web.duckdb"
    monkeypatch.setenv("KEIBA_DUCKDB_PATH", str(db_file))

    # 1. 事前出馬表を取込 -> dry-run 予想で事前スナップショット保存 -> 確定結果 HTML を取込
    run_cli(["import-html", "--html", str(SAMPLE_SHUTUBA_HTML), "--race-id", "202602150511"])
    run_cli(["predict", "--skip-ingest", "--race-id", "202602150511", "--dry-run"])
    res_json = json.loads(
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
    assert res_json["review_mode"] == "quant"
    assert res_json["review_failure_category"] is not None

    # 2. CLI review-status & review-race --dry-run の動作検証
    status_data = json.loads(run_cli(["review-status", "--limit", "5"]))
    assert status_data["total_reviewed_races"] == 1
    assert len(status_data["recent_reviews"]) == 1

    rev_cli_data = json.loads(run_cli(["review-race", "--race-id", "202602150511", "--dry-run"]))
    assert rev_cli_data["race_id"] == "202602150511"
    assert rev_cli_data["has_pre_snapshot"] is True

    # 3. Web Dashboard API (/api/reviews, /api/review-race, HTML UI) の検証
    repo = RaceDataRepository(db_path=db_file)
    app = DashboardApp(
        settings=Settings(duckdb_path=db_file),
        repository=repo,
        auto_seed_samples=False,
    )
    try:
        html_code, _, html_body = app.handle_get("/")
        assert html_code == 200
        assert "AI自動回顧 & 次走反省ループ" in html_body

        get_all_code, _, get_all_body = app.handle_get("/api/reviews?limit=5")
        assert get_all_code == 200
        assert json.loads(get_all_body)["total_reviewed_races"] == 1

        get_one_code, _, get_one_body = app.handle_get("/api/reviews?race_id=202602150511")
        assert get_one_code == 200
        assert json.loads(get_one_body)["race_id"] == "202602150511"

        post_rev_code, _, post_rev_body = app.handle_post(
            "/api/review-race",
            {"race_id": "202602150511", "dry_run": True},
        )
        assert post_rev_code == 200
        assert json.loads(post_rev_body)["review_mode"] == "quant"

        # 別の確定結果読込でも ingest_single_result_html が自動で回顧レコードを追加すること
        raw_html = SAMPLE_RESULT_HTML.read_text(encoding="utf-8")
        ingest_single_result_html(
            repository=repo,
            feature_store=DuckDBFeatureStore(repo),
            html_text=raw_html,
            norm_race_id="202603010511",
        )
        assert repo.get_race_review("202603010511") is not None
    finally:
        app.close()
