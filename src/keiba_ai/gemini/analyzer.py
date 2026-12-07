"""google-genai SDK を用いた定性レース推論および投資判定アナライザー。

1. Decisions API (gemini-decision-1 / v1beta): 0出力トークンで参戦可否と展開区分を較正判定
2. Interactions API (gemini-4-hydrogen / v1): 定量EVと定性要素を統合し構造化出力で買い目戦略を生成
"""

from __future__ import annotations

import time
from typing import Protocol

from google import genai

from keiba_ai.config import Settings
from keiba_ai.schemas import (
    ExoticTicketCandidate,
    HorseEntry,
    InvestmentDecision,
    RaceStrategyReport,
    ScoredHorse,
)

_SYSTEM_INSTRUCTION = (
    "あなたは期待値（Expected Value）と展開バイアスを重視する競馬クオンツアナリストです。"
    "定量MLモデルが算出した推定勝率・単勝期待値と、脚質・馬場・陣営コメント等の定性情報を統合し、"
    "過剰人気馬の過大評価を避けて期待値がプラスとなる合理的な馬券ポートフォリオを構築してください。"
    "推奨買い目（tickets）の allocation_pct の合計は必ず 100 にしてください。"
)


class InteractionsResourceProtocol(Protocol):
    """テスト時のモック注入を可能にする Interactions API プロトコル。"""

    def create(self, **kwargs: object) -> object: ...


class DecisionsResourceProtocol(Protocol):
    """テスト時のモック注入を可能にする Decisions API プロトコル。"""

    def create(self, **kwargs: object) -> object: ...


def format_race_context(
    entries: list[HorseEntry],
    scored_horses: list[ScoredHorse],
    exotic_candidates: list[ExoticTicketCandidate] | None = None,
) -> str:
    """Gemini への入力用にレース条件・定量スコア・連勝式理論確率・定性メモを整形する。"""
    score_by_num = {s.horse_number: s for s in scored_horses}
    first = entries[0]
    lines = [
        f"レースID: {first.race_id}",
        f"レース名: {first.race_name}",
        f"コース・馬場: {first.course} ({first.track_condition})",
        "--- 出走馬・定量MLスコア・定性情報 ---",
    ]
    for entry in sorted(entries, key=lambda e: e.horse_number):
        sc = score_by_num[entry.horse_number]
        lines.append(
            f"{entry.horse_number}番 {entry.horse_name} (騎手:{entry.jockey_name}, "
            f"斤量:{entry.weight_carried}kg, 脚質:{entry.running_style.value}) | "
            f"単勝オッズ:{entry.odds}倍, 推定勝率:{sc.win_prob:.1%}, "
            f"期待値EV:{sc.expected_value:.2f} | "
            f"メモ:{entry.qualitative_note}"
        )

    if exotic_candidates:
        lines.append("--- Harville 連勝式理論的中確率・損益分岐オッズ上位 ---")
        for cand in exotic_candidates:
            nums_str = "-".join(str(n) for n in cand.horse_numbers)
            lines.append(
                f"{cand.bet_type} {nums_str}: 理論的中率 {cand.hit_prob:.1%} "
                f"(適正 {cand.fair_odds:.1f}倍 / "
                f"目標EV達成 {cand.min_profitable_odds:.1f}倍以上)"
            )
    return "\n".join(lines)


def _is_permanent_model_unavailable(exc: Exception) -> bool:
    """無料枠上限 0 (Paid専用) や提供終了 (404) など即時スキップ対象かを判定する。"""
    lowered = str(exc).lower()
    return "limit: 0" in lowered or "no longer available" in lowered or "404" in lowered


def _is_transient_capacity_error(exc: Exception) -> bool:
    """503 高負荷・429 制限・タイムアウトなど代替モデルへの切替対象かを判定する。"""
    if _is_permanent_model_unavailable(exc):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code in (408, 429, 500, 502, 503, 504):
        return True
    lowered = str(exc).lower()
    transient_markers = (
        "503",
        "429",
        "service_unavailable",
        "high demand",
        "resource_exhausted",
        "overloaded",
        "timed out",
    )
    return any(marker in lowered for marker in transient_markers)


class GeminiRaceAnalyzer:
    """Decisions API と Interactions API を組み合わせたハイブリッド意思決定クラス。"""

    def __init__(
        self,
        settings: Settings,
        v1_client: object | None = None,
        v1beta_client: object | None = None,
    ) -> None:
        self._settings = settings
        self._v1_client = v1_client
        self._v1beta_client = v1beta_client
        self.last_used_model: str | None = None

    def _get_api_key(self) -> str:
        if self._settings.gemini_api_key is None:
            raise RuntimeError(
                "GEMINI_API_KEY が未設定です。.env ファイルに有効な API キーを設定してください。"
            )
        return self._settings.gemini_api_key.get_secret_value()

    def _ensure_v1_client(self) -> genai.Client:
        if self._v1_client is None:
            # モデル間フェイルオーバーを即座に行うため SDK 内部リトライを attempts=1 に抑制
            self._v1_client = genai.Client(
                api_key=self._get_api_key(),
                http_options={
                    "timeout": 45_000,
                    "retry_options": {"attempts": 1},
                },
            )
        return self._v1_client  # type: ignore[return-value]

    def _ensure_v1beta_client(self) -> genai.Client:
        if self._v1beta_client is None:
            self._v1beta_client = genai.Client(
                api_key=self._get_api_key(),
                http_options={
                    "api_version": "v1beta",
                    "timeout": 30_000,
                    "retry_options": {"attempts": 2},
                },
            )
        return self._v1beta_client  # type: ignore[return-value]

    def evaluate_investment_gate(
        self,
        entries: list[HorseEntry],
        scored_horses: list[ScoredHorse],
    ) -> InvestmentDecision:
        """定量EV閾値および Gemini Decision 1 を用いてレース参戦可否とペース区分を判定する。"""
        max_ev = max((s.expected_value for s in scored_horses), default=0.0)
        if max_ev < self._settings.min_expected_value:
            return InvestmentDecision(
                should_invest=False,
                invest_probability=0.0,
                confidence=1.0,
                pace_scenario="unknown",
                skip_reason=(
                    f"最大期待値 ({max_ev:.2f}) が閾値 "
                    f"({self._settings.min_expected_value:.2f}) 未満のため見送り"
                ),
            )

        context_text = format_race_context(entries, scored_horses)
        client = self._ensure_v1beta_client()

        result = client.decisions.create(
            model=self._settings.decision_model,
            input=context_text,
            questions={
                "should_invest": {
                    "type": "noul",
                    "instructions": (
                        "定量期待値（EV >= 1.05）を持つ馬が存在し、かつ展開・定性面からも"
                        "十分な優位性があり投資対象とすべきレースですか？"
                    ),
                },
                "pace_scenario": {
                    "type": "choice",
                    "instructions": (
                        "出走メンバーの脚質構成から最も可能性の高いペース展開を選んでください。"
                    ),
                    "criteria": {
                        "high_pace": (
                            "逃げ・先行馬が競り合い前傾ラップ（差し・追込有利）になる展開。"
                        ),
                        "middle_pace": "淀みのない平均ペースで実力・立ち回りが問われる展開。",
                        "slow_pace": "単騎逃げまたは先行勢が手薄でスローの瞬発力勝負になる展開。",
                    },
                },
            },
        )

        invest_ans = result.answers["should_invest"]
        pace_ans = result.answers["pace_scenario"]
        prob = float(invest_ans.noul)
        conf = float(getattr(invest_ans, "confidence", 0.0))
        pace = str(pace_ans.choice)

        should_bet = prob >= self._settings.min_decision_prob
        skip_reason = (
            None
            if should_bet
            else (
                f"Decisions API 参戦確率 ({prob:.2f}) が閾値 "
                f"({self._settings.min_decision_prob:.2f}) 未満のため見送り"
            )
        )

        return InvestmentDecision(
            should_invest=should_bet,
            invest_probability=round(prob, 4),
            confidence=round(conf, 4),
            pace_scenario=pace,
            skip_reason=skip_reason,
        )

    def synthesize_race_strategy(
        self,
        entries: list[HorseEntry],
        scored_horses: list[ScoredHorse],
        decision: InvestmentDecision,
        exotic_candidates: list[ExoticTicketCandidate] | None = None,
    ) -> RaceStrategyReport:
        """Interactions API の構造化出力を用いて最終買い目戦略レポートを生成する。"""
        context_text = format_race_context(entries, scored_horses, exotic_candidates)
        prompt = (
            f"{context_text}\n\n"
            f"--- 事前判定ゲート結果 ---\n"
            f"想定ペースシナリオ: {decision.pace_scenario}\n"
            f"参戦推奨確率: {decision.invest_probability:.2f}\n\n"
            "上記データに基づき、展開推論・本命馬・穴馬・リスク要因および"
            "資金配分比率合計100%の推奨買い目を出力してください。"
        )

        client = self._ensure_v1_client()
        candidate_models = list(
            dict.fromkeys([self._settings.gemini_model, *self._settings.fallback_gemini_models])
        )

        interaction = None
        last_error: Exception | None = None
        for model_name in candidate_models:
            # 高可用フォールバックモデル群では一時的 503 に対し再試行を最大3回許容する
            max_tries = 3 if model_name.startswith("gemini-3.5-") else 1
            for attempt in range(max_tries):
                try:
                    # Gemini 4 モデル仕様に準拠し、temperature / top_p / top_k は指定しない
                    interaction = client.interactions.create(
                        model=model_name,
                        system_instruction=_SYSTEM_INSTRUCTION,
                        input=prompt,
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": RaceStrategyReport.model_json_schema(),
                        },
                    )
                    self.last_used_model = model_name
                    break
                except Exception as exc:
                    last_error = exc
                    if not _is_transient_capacity_error(exc):
                        raise
                    if _is_permanent_model_unavailable(exc):
                        break
                    if attempt + 1 < max_tries:
                        time.sleep(2.5 * (attempt + 1))
            if interaction is not None:
                break
        if interaction is None and last_error is not None:
            raise last_error

        if interaction is None or not interaction.output_text:
            if last_error is not None:
                raise last_error
            raise RuntimeError("Gemini Interactions API から空の応答が返却されました。")

        return RaceStrategyReport.model_validate_json(interaction.output_text)
