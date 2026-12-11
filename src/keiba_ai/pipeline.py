"""データ取込・定量ML予測・Gemini意思決定を統合するハイブリッド推論パイプライン。"""

from __future__ import annotations

from pathlib import Path

from keiba_ai.config import Settings
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.gemini.analyzer import (
    GeminiRaceAnalyzer,
    compute_playable_max_ev,
    is_uniform_dummy_odds,
)
from keiba_ai.ml.exotic import generate_top_exotic_candidates
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.schemas import HybridPipelineResult, InvestmentDecision, ScoreMode


class HybridKeibaPipeline:
    """定量スコアと Gemini 定性推論を一貫実行するファサードクラス。"""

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

    def ingest_csv(self, csv_path: Path) -> int:
        """出馬表 CSV を DuckDB リポジトリへ取り込む。"""
        return self._repository.ingest_csv(csv_path)

    def run_race(
        self,
        race_id: str,
        dry_run: bool = False,
        score_mode: ScoreMode = "benter",
    ) -> HybridPipelineResult:
        """指定レースの定量スコアリング・参戦判定・買い目構築を実行する。

        dry_run=True の場合は Gemini API を呼び出さず、ローカル定量EV評価のみを実行する。
        score_mode="pure" の場合は市場オッズを一切参照しない純粋MLアンサンブル勝率を使用する。
        """
        entries = self._repository.get_race_entries(race_id)
        if not entries:
            raise ValueError(f"指定された race_id の出走データが存在しません: {race_id}")

        scored_horses = self._predictor.score_race(entries, mode=score_mode)
        market_odds_map = self._repository.get_race_market_odds_map(race_id)
        exotic_candidates = generate_top_exotic_candidates(
            scored_horses=scored_horses,
            min_expected_value=self._settings.min_expected_value,
            stern_gamma=self._predictor.stern_gamma_for_mode(score_mode),
            entries=entries,
            market_odds_map=market_odds_map or None,
        )
        race_name = entries[0].race_name

        if dry_run:
            pre_market_pure = score_mode == "pure" and is_uniform_dummy_odds(entries)
            max_ev = compute_playable_max_ev(scored_horses, exotic_candidates)
            passes_ev = pre_market_pure or (max_ev >= self._settings.min_expected_value)
            decision = InvestmentDecision(
                should_invest=passes_ev,
                invest_probability=1.0 if passes_ev else 0.0,
                confidence=1.0,
                pace_scenario="dry_run",
                skip_reason=None if passes_ev else "ドライラン: プレイアブル最大期待値が閾値未満",
            )
            return HybridPipelineResult(
                race_id=race_id,
                race_name=race_name,
                score_mode=score_mode,
                scored_horses=scored_horses,
                top_exotic_candidates=exotic_candidates,
                decision=decision,
                strategy=None,
            )

        decision = self._analyzer.evaluate_investment_gate(
            entries,
            scored_horses,
            exotic_candidates=exotic_candidates,
            score_mode=score_mode,
        )
        if not decision.should_invest:
            return HybridPipelineResult(
                race_id=race_id,
                race_name=race_name,
                score_mode=score_mode,
                scored_horses=scored_horses,
                top_exotic_candidates=exotic_candidates,
                decision=decision,
                strategy=None,
            )

        strategy = self._analyzer.synthesize_race_strategy(
            entries,
            scored_horses,
            decision,
            exotic_candidates=exotic_candidates,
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
        )
