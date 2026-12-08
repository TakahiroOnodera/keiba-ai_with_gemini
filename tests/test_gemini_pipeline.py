"""Gemini Interactions / Decisions API およびハイブリッド統合パイプラインのテスト。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import SecretStr

from keiba_ai.config import Settings, normalize_gemini_model
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.gemini.analyzer import GeminiRaceAnalyzer
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.pipeline import HybridKeibaPipeline
from keiba_ai.schemas import RaceStrategyReport, RecommendedTicket

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_entries.csv"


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
    def __init__(self, invest_prob: float, pace: str = "middle_pace") -> None:
        self.invest_prob = invest_prob
        self.pace = pace
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> _FakeDecisionResponse:
        self.calls.append(kwargs)
        return _FakeDecisionResponse(
            answers={
                "should_invest": _FakeDecisionAnswer(noul=self.invest_prob, confidence=0.88),
                "pace_scenario": _FakeDecisionAnswer(choice=self.pace),
            }
        )


class _FakeInteractionsResource:
    def __init__(self, report: RaceStrategyReport) -> None:
        self.report = report
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> _FakeInteractionResponse:
        self.calls.append(kwargs)
        return _FakeInteractionResponse(output_text=self.report.model_dump_json())


class _FakeClient:
    def __init__(
        self,
        interactions: _FakeInteractionsResource | None = None,
        decisions: _FakeDecisionsResource | None = None,
    ) -> None:
        self.interactions = interactions
        self.decisions = decisions


def test_secret_masking_and_deprecated_model_substitution() -> None:
    """APIキーが文字列表現に露出せず、非推奨モデルが自動置換されることを検証する。"""
    raw_secret = "dummy-test-token-do-not-expose"
    settings = Settings(
        gemini_api_key=SecretStr(raw_secret),
        gemini_model=normalize_gemini_model("gemini-2.5-flash"),
    )
    assert raw_secret not in repr(settings)
    assert raw_secret not in str(settings)
    assert settings.gemini_model == "gemini-4-carbon"


def test_hybrid_pipeline_invest_and_structured_output() -> None:
    """参戦判定通過時に Interactions API の構造化出力から戦略が生成されることを検証する。"""
    expected_report = RaceStrategyReport(
        race_id="202612270611",
        pace_analysis="2番の単騎逃げ想定だが、捲りが入る後半ロンスパ戦。差し勢の期待値が高い。",
        top_pick_horse_number=5,
        value_pick_horse_numbers=[1, 6],
        risk_factors=["極端なスローペースによる前残り"],
        tickets=[
            RecommendedTicket(
                bet_type="単勝",
                horse_numbers=[5],
                allocation_pct=40,
                rationale="推定勝率に対するオッズ乖離が大きく単勝EVが高い",
            ),
            RecommendedTicket(
                bet_type="ワイド",
                horse_numbers=[1, 5],
                allocation_pct=60,
                rationale="好枠1番との組み合わせで的中率と回収率を両立",
            ),
        ],
    )

    fake_decisions = _FakeDecisionsResource(invest_prob=0.79, pace="middle_pace")
    fake_interactions = _FakeInteractionsResource(report=expected_report)

    settings = Settings(
        gemini_api_key=SecretStr("mock-key"),
        min_expected_value=1.05,
        min_decision_prob=0.55,
    )

    repo = RaceDataRepository(db_path=":memory:")
    try:
        analyzer = GeminiRaceAnalyzer(
            settings=settings,
            v1_client=_FakeClient(interactions=fake_interactions),
            v1beta_client=_FakeClient(decisions=fake_decisions),
        )
        pipeline = HybridKeibaPipeline(
            repository=repo,
            predictor=QuantitativePredictor(),
            analyzer=analyzer,
            settings=settings,
        )
        pipeline.ingest_csv(SAMPLE_CSV)
        result = pipeline.run_race("202612270611")
    finally:
        repo.close()

    assert result.decision.should_invest is True
    assert result.decision.pace_scenario == "middle_pace"
    assert result.strategy is not None
    assert result.strategy.top_pick_horse_number == 5
    assert sum(t.allocation_pct for t in result.strategy.tickets) == 100

    # Gemini 4 仕様検証: generation_config に非推奨の temperature を含めないこと
    assert len(fake_interactions.calls) == 1
    call_kwargs = fake_interactions.calls[0]
    assert call_kwargs["model"] == "gemini-4-carbon"
    assert "generation_config" not in call_kwargs


def test_hybrid_pipeline_skips_when_decision_gate_rejects() -> None:
    """Decisions API の参戦確率が閾値未満の場合、Interactions API を呼ばず見送ることを検証する。"""
    dummy_report = RaceStrategyReport(
        race_id="202612270611",
        pace_analysis="未使用",
        top_pick_horse_number=1,
        value_pick_horse_numbers=[],
        risk_factors=[],
        tickets=[],
    )
    fake_decisions = _FakeDecisionsResource(invest_prob=0.31, pace="slow_pace")
    fake_interactions = _FakeInteractionsResource(report=dummy_report)

    settings = Settings(
        gemini_api_key=SecretStr("mock-key"),
        min_expected_value=1.05,
        min_decision_prob=0.55,
    )

    repo = RaceDataRepository(db_path=":memory:")
    try:
        analyzer = GeminiRaceAnalyzer(
            settings=settings,
            v1_client=_FakeClient(interactions=fake_interactions),
            v1beta_client=_FakeClient(decisions=fake_decisions),
        )
        pipeline = HybridKeibaPipeline(
            repository=repo,
            predictor=QuantitativePredictor(),
            analyzer=analyzer,
            settings=settings,
        )
        pipeline.ingest_csv(SAMPLE_CSV)
        result = pipeline.run_race("202612270611")
    finally:
        repo.close()

    assert result.decision.should_invest is False
    assert result.strategy is None
    assert len(fake_interactions.calls) == 0


def test_interactions_503_failover_to_fallback_model() -> None:
    """503 高負荷エラー発生時に代替モデルへ自動フェイルオーバーすることを検証する。"""
    expected_report = RaceStrategyReport(
        race_id="202612270611",
        pace_analysis="代替モデルによる展開推論",
        top_pick_horse_number=5,
        value_pick_horse_numbers=[1],
        risk_factors=["馬場急変"],
        tickets=[
            RecommendedTicket(
                bet_type="単勝",
                horse_numbers=[5],
                allocation_pct=100,
                rationale="期待値最上位",
            )
        ],
    )

    class _FlakyInteractionsResource:
        def __init__(self) -> None:
            self.attempted_models: list[str] = []

        def create(self, **kwargs: object) -> _FakeInteractionResponse:
            model = str(kwargs["model"])
            self.attempted_models.append(model)
            if model == "gemini-4-carbon":
                raise RuntimeError(
                    "Error code: 503 - {'error': {'code': 'service_unavailable', "
                    "'message': 'gemini-4-carbon is currently experiencing high demand'}}"
                )
            return _FakeInteractionResponse(output_text=expected_report.model_dump_json())

    flaky_interactions = _FlakyInteractionsResource()
    fake_decisions = _FakeDecisionsResource(invest_prob=0.82, pace="high_pace")
    settings = Settings(gemini_api_key=SecretStr("mock-key"))

    repo = RaceDataRepository(db_path=":memory:")
    try:
        analyzer = GeminiRaceAnalyzer(
            settings=settings,
            v1_client=_FakeClient(interactions=flaky_interactions),  # type: ignore[arg-type]
            v1beta_client=_FakeClient(decisions=fake_decisions),
        )
        pipeline = HybridKeibaPipeline(
            repository=repo,
            predictor=QuantitativePredictor(),
            analyzer=analyzer,
            settings=settings,
        )
        pipeline.ingest_csv(SAMPLE_CSV)
        result = pipeline.run_race("202612270611")
    finally:
        repo.close()

    assert flaky_interactions.attempted_models == ["gemini-4-carbon", "gemini-4-hydrogen"]
    assert result.strategy is not None
    assert result.strategy.top_pick_horse_number == 5
