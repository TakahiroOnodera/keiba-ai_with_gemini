"""google-genai SDK を用いた定性レース推論および投資判定アナライザー。

1. Decisions API (gemini-decision-1 / v1beta): 0出力トークンで参戦可否と展開区分を較正判定
2. Interactions API (gemini-4-hydrogen / v1): 定量EVと定性要素を統合し構造化出力で買い目戦略を生成
"""

from __future__ import annotations

import time
from typing import Any, Protocol

from google import genai

from keiba_ai.config import Settings
from keiba_ai.ml.exotic import classify_race_structure
from keiba_ai.schemas import (
    AlphaContextBundle,
    ExoticTicketCandidate,
    FeedbackContextBundle,
    GeminiPostMortemOutput,
    HorseEntry,
    InvestmentDecision,
    RaceStrategyReport,
    RecommendedTicket,
    ScoredHorse,
    ScoreMode,
)

_SYSTEM_INSTRUCTION = (
    "あなたは期待値（Expected Value）と展開バイアスを重視する競馬クオンツアナリストです。"
    "市場オッズを一切見ない『オッズ非参照・純粋MLモデル評価』と市場人気との乖離（過小評価穴馬・過剰人気馬）、"
    "『当日リアルタイム馬場バイアス・大衆AI過剰人気トラップ・非混雑アルファ・スマートマネー動向』、"
    "過去レース回顧から自動注入された『次走妙味シグナル・過剰人気警戒タグ・同コース反省ルール』、"
    "および脚質・馬場・陣営コメント等の定性情報を統合し、"
    "大衆心理とコモディティAIの群集行動を逆手に取る合理的な馬券ポートフォリオを構築してください。"
    "推奨買い目（tickets）の allocation_pct の合計は必ず 100 にしてください。"
)

_REVIEW_SYSTEM_INSTRUCTION = (
    "あなたは競馬クオンツモデルの事後検証（Post-Mortem）と改善ループを担う回顧アナリストです。"
    "事前予想（想定ペース・本命/穴馬・推奨買い目）と確定実績テレメトリ（着順・ラップペース差・上がり3F・コーナー外回しロス・払戻）を突合し、"
    "勝敗の根本原因を客観的に分類してください。"
    "さらに、不利・距離ロス・展開バイアス逆行で負けた『次走妙味馬 (next_out_value)』と、"
    "展開や内枠恩恵のみで恵まれた『次走過剰人気警戒馬 (overbet_trap)』、"
    "および次回同コース条件の推論プロンプトへ自動注入する簡潔な反省ルール（course_lesson）を構造化出力してください。"
)


class InteractionsResourceProtocol(Protocol):
    """テスト時のモック注入を可能にする Interactions API プロトコル。"""

    def create(self, **kwargs: object) -> object: ...


class DecisionsResourceProtocol(Protocol):
    """テスト時のモック注入を可能にする Decisions API プロトコル。"""

    def create(self, **kwargs: object) -> object: ...


def is_uniform_dummy_odds(entries: list[HorseEntry]) -> bool:
    """前日予想など全出走馬の単勝オッズが同一（未発表ダミー値）であるかを判定する。"""
    if len(entries) < 2:
        return False
    odds_vals = [e.odds for e in entries]
    return (max(odds_vals) - min(odds_vals)) < 1e-6


def compute_playable_max_ev(
    scored_horses: list[ScoredHorse],
    exotic_candidates: list[ExoticTicketCandidate] | None = None,
    max_odds: float = 40.0,
    min_win_prob: float = 0.04,
) -> float:
    """流動性・的中率境界を満たす現実的な買い目候補の中から最大期待値（EV）を算出する。"""
    playable_win_evs = [
        s.expected_value for s in scored_horses if s.odds <= max_odds and s.win_prob >= min_win_prob
    ]
    exotic_evs = [
        float(c.expected_value if c.expected_value is not None else (c.estimated_ev or 0.0))
        for c in (exotic_candidates or [])
        if c.hit_prob >= 0.018
    ]
    return max([*playable_win_evs, *exotic_evs], default=0.0)


def sanitize_strategy_report(
    report: RaceStrategyReport,
    entries: list[HorseEntry],
    scored_horses: list[ScoredHorse],
) -> RaceStrategyReport:
    """実在馬番との整合性を保証し、万一の幻覚馬番を除外した上で配分合計 100% に再正規化する。"""
    valid_nums = {e.horse_number for e in entries}
    if not valid_nums:
        return report

    top_pick = report.top_pick_horse_number
    if top_pick not in valid_nums:
        top_pick = scored_horses[0].horse_number if scored_horses else min(valid_nums)

    clean_value_picks = [n for n in report.value_pick_horse_numbers if n in valid_nums]
    clean_tickets: list[RecommendedTicket] = [
        t
        for t in report.tickets
        if t.horse_numbers and all(num in valid_nums for num in t.horse_numbers)
    ]
    if not clean_tickets and report.tickets:
        clean_tickets = [
            RecommendedTicket(
                bet_type="単勝",
                horse_numbers=[top_pick],
                allocation_pct=100,
                rationale="定量期待値最上位馬へのフォールバック配分",
            )
        ]

    return RaceStrategyReport.model_validate(
        {
            "race_id": report.race_id,
            "pace_analysis": report.pace_analysis,
            "top_pick_horse_number": top_pick,
            "value_pick_horse_numbers": clean_value_picks,
            "risk_factors": report.risk_factors,
            "tickets": [t.model_dump() for t in clean_tickets],
        }
    )


def format_race_context(
    entries: list[HorseEntry],
    scored_horses: list[ScoredHorse],
    exotic_candidates: list[ExoticTicketCandidate] | None = None,
    score_mode: ScoreMode = "benter",
    feedback_bundle: FeedbackContextBundle | None = None,
    alpha_bundle: AlphaContextBundle | None = None,
) -> str:
    """Gemini への入力用に純粋ML評価・市場乖離・市場ハック診断・回顧FB・連勝式EVを整形する。"""
    score_by_num = {s.horse_number: s for s in scored_horses}
    num_by_name = {e.horse_name: e.horse_number for e in entries}
    first = entries[0]
    mode_desc = (
        "Pure ML (市場オッズ完全非参照・純粋実力評価モード)"
        if score_mode == "pure"
        else "Benter (純粋ML × 市場オッズ統合モード)"
    )
    entropy, race_structure, formation_label = classify_race_structure(scored_horses)
    lines = [
        f"レースID: {first.race_id}",
        f"レース名: {first.race_name}",
        f"コース・馬場: {first.course} ({first.track_condition})",
        f"推論モード: {mode_desc}",
        f"混戦度エントロピー: {entropy:.2f} (構造: {race_structure} / {formation_label})",
        "--- 出走馬・オッズ非参照純粋ML評価 vs 市場人気・ショック特徴量・隊列 ---",
    ]
    for entry in sorted(entries, key=lambda e: e.horse_number):
        sc = score_by_num[entry.horse_number]
        jwr_str = f"{entry.jockey_win_rate:.1%}"
        twr_str = f"{entry.trainer_win_rate:.1%}"
        sa_lbl = f"{entry.sex_age}, " if entry.sex_age else ""
        tr_lbl = f", 厩舎:{entry.trainer_name}[{twr_str}]" if entry.trainer_name else ""
        hw_str = f"{entry.horse_weight:.0f}kg[{entry.horse_weight_diff:+.0f}]"
        kick_str = f"{entry.last_3f_avg:.1f}s(対R差:{entry.closing_kick_index:+.2f}s)"
        pace_str = f"{entry.high_pace_aptitude:+.1f}/{entry.slow_pace_aptitude:+.1f}"
        shock_str = (
            f"鞍上Δ:{entry.jockey_win_rate_delta:+.1%}, "
            f"距離Δ:{entry.distance_change_m:+.0f}m, "
            f"前走格差:{entry.prev_class_diff:+.0f}"
        )
        crowd_lbl = f", 大衆AI:{sc.crowd_ai_rank}位" if sc.crowd_ai_prob > 0.0 else ""
        alpha_suffix = f" | ハック:{'/'.join(sc.alpha_tags)}" if sc.alpha_tags else ""
        fb_suffix = f" | 回顧FB:{sc.feedback_note}" if sc.feedback_note else ""
        lines.append(
            f"{entry.horse_number}番 {entry.horse_name} "
            f"({sa_lbl}枠:{entry.bracket_number}, 騎手:{entry.jockey_name}[勝率{jwr_str}]{tr_lbl}, "
            f"斤量:{entry.weight_carried}kg, 馬体重:{hw_str}, "
            f"脚質:{entry.running_style.value}, 休養:{entry.days_since_last_race}日) | "
            f"クラス補正指数:{entry.speed_index:.1f}, 上3F:{kick_str}, "
            f"ハイ/スロー適性:{pace_str}, {shock_str}, "
            f"進出度:{entry.corner_gain_index:+.2f}, 前走外ロス:{entry.prev_outside_loss:.1f} | "
            f"純粋ML:{sc.pure_rank}位(勝率{sc.pure_win_prob:.1%}){crowd_lbl} vs "
            f"市場:{sc.market_rank}番人気(単勝{entry.odds}倍, 乖離:{sc.rank_divergence:+d}) | "
            f"適用勝率:{sc.win_prob:.1%}, 単勝EV:{sc.expected_value:.2f} | "
            f"メモ:{entry.qualitative_note}{alpha_suffix}{fb_suffix}"
        )

    underpriced = [
        s for s in sorted(scored_horses, key=lambda x: -x.rank_divergence) if s.rank_divergence >= 2
    ]
    overbet = [
        s for s in sorted(scored_horses, key=lambda x: x.rank_divergence) if s.rank_divergence <= -2
    ]
    if underpriced or overbet:
        lines.append("--- オッズ非参照・純粋MLモデルと市場人気の乖離シグナル ---")
        for s in underpriced[:4]:
            lines.append(
                f"市場過小評価(穴妙味): {s.horse_number}番 {s.horse_name} "
                f"(市場{s.market_rank}番人気[{s.odds}倍] → 純粋ML {s.pure_rank}位 "
                f"[乖離{s.rank_divergence:+d}, 純粋勝率{s.pure_win_prob:.1%}])"
            )
        for s in overbet[:3]:
            lines.append(
                f"過剰人気警戒: {s.horse_number}番 {s.horse_name} "
                f"(市場{s.market_rank}番人気[{s.odds}倍] → 純粋ML {s.pure_rank}位 "
                f"[乖離{s.rank_divergence:+d}, 純粋勝率{s.pure_win_prob:.1%}])"
            )

    if alpha_bundle and alpha_bundle.enabled_modules:
        lines.append("--- 脱コモディティAI・市場ハック診断（当日馬場・AI逆張り・オッズ動向） ---")
        if alpha_bundle.intraday_bias is not None:
            lines.append(f"[当日馬場バイアス] {alpha_bundle.intraday_bias.summary_ja}")
        if alpha_bundle.selectivity_note:
            lines.append(f"[市場効率・選別] {alpha_bundle.selectivity_note}")
        if alpha_bundle.orthogonal_alpha_horse_numbers:
            o_str = ", ".join(f"{n}番" for n in alpha_bundle.orthogonal_alpha_horse_numbers)
            lines.append(f"[非混雑アルファ妙味馬（大衆AI盲点）] {o_str}")
        if alpha_bundle.ai_trap_horse_numbers:
            t_str = ", ".join(f"{n}番" for n in alpha_bundle.ai_trap_horse_numbers)
            lines.append(f"[AI過剰人気トラップ警戒馬] {t_str}")
        if alpha_bundle.smart_money_horse_numbers:
            sm_str = ", ".join(f"{n}番" for n in alpha_bundle.smart_money_horse_numbers)
            lines.append(f"[時系列スマートマネー流入検知馬] {sm_str}")

    if feedback_bundle and (
        feedback_bundle.matched_horse_signals or feedback_bundle.course_lessons
    ):
        lines.append("--- 過去レースAI自動回顧フィードバック（次走特注・危険人気・反省ルール） ---")
        for sig in feedback_bundle.matched_horse_signals:
            curr_num = num_by_name.get(sig.horse_name, sig.horse_number)
            label = (
                "次走妙味・巻き返し特注"
                if sig.signal_type == "next_out_value"
                else "次走過剰人気警戒・恵まれ注意"
            )
            tag_str = "/".join(sig.tags) if sig.tags else sig.signal_type
            lines.append(
                f"[{label}] {curr_num}番 {sig.horse_name} "
                f"(前走{sig.source_race_id} {sig.finish_position}着 | {tag_str}): {sig.reason}"
            )
        for lesson in feedback_bundle.course_lessons:
            lines.append(f"[同コース反省ルール] {lesson}")

    if exotic_candidates:
        lines.append("--- Stern×展開MC 連勝式理論確率・実オッズ/推定オッズ・券種間歪み ---")
        for cand in exotic_candidates:
            nums_str = "-".join(str(n) for n in cand.horse_numbers)
            if cand.market_odds is not None and cand.expected_value is not None:
                m_ratio = cand.mispricing_ratio or 1.0
                skew_note = f", 券種歪み:{m_ratio:.2f}x" if m_ratio >= 1.10 else ""
                lines.append(
                    f"{cand.bet_type} {nums_str}: 理論的中率 {cand.hit_prob:.1%} "
                    f"(★実オッズ {cand.market_odds:.1f}倍 / 実EV {cand.expected_value:.2f}"
                    f"{skew_note})"
                )
            else:
                est_o = (
                    f"{cand.estimated_market_odds:.1f}倍"
                    if cand.estimated_market_odds is not None
                    else "未算出"
                )
                est_ev = f"{cand.estimated_ev:.2f}" if cand.estimated_ev is not None else "-"
                lines.append(
                    f"{cand.bet_type} {nums_str}: 理論的中率 {cand.hit_prob:.1%} "
                    f"(推定オッズ {est_o} / 合成EV {est_ev} / "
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
    """Decisions API と Interactions API を組み合わせたハイブリッド意思決定・事後回顧クラス。"""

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

    @property
    def can_invoke_interactions(self) -> bool:
        """Interactions API クライアントまたは API キーが利用可能かを返す。"""
        return self._v1_client is not None or self._settings.gemini_api_key is not None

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

    def _invoke_structured_interaction(
        self,
        system_instruction: str,
        prompt: str,
        json_schema: dict[str, Any],
    ) -> str:
        """フェイルオーバー対応で Interactions API の JSON 構造化出力を実行する。"""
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
                        system_instruction=system_instruction,
                        input=prompt,
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": json_schema,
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

        output_text = str(getattr(interaction, "output_text", "") or "") if interaction else ""
        if not output_text:
            if last_error is not None:
                raise last_error
            raise RuntimeError("Gemini Interactions API から空の応答が返却されました。")
        return output_text

    def evaluate_investment_gate(
        self,
        entries: list[HorseEntry],
        scored_horses: list[ScoredHorse],
        exotic_candidates: list[ExoticTicketCandidate] | None = None,
        score_mode: ScoreMode = "benter",
        feedback_bundle: FeedbackContextBundle | None = None,
        alpha_bundle: AlphaContextBundle | None = None,
    ) -> InvestmentDecision:
        """プレイアビリティ考慮済みEV閾値および Gemini Decision 1 で参戦可否とペースを判定する。"""
        pre_market_pure = score_mode == "pure" and is_uniform_dummy_odds(entries)
        max_ev = compute_playable_max_ev(scored_horses, exotic_candidates)
        eff_min_ev = (
            alpha_bundle.effective_min_ev
            if alpha_bundle is not None
            else self._settings.min_expected_value
        )
        if not pre_market_pure and max_ev < eff_min_ev:
            sel_suffix = (
                f" [{alpha_bundle.selectivity_regime}]"
                if (alpha_bundle and alpha_bundle.selectivity_regime != "neutral")
                else ""
            )
            return InvestmentDecision(
                should_invest=False,
                invest_probability=0.0,
                confidence=1.0,
                pace_scenario="unknown",
                skip_reason=(
                    f"プレイアブル最大期待値 ({max_ev:.2f}) が閾値 "
                    f"({eff_min_ev:.2f}) 未満のため見送り{sel_suffix}"
                ),
            )

        context_text = format_race_context(
            entries,
            scored_horses,
            exotic_candidates,
            score_mode=score_mode,
            feedback_bundle=feedback_bundle,
            alpha_bundle=alpha_bundle,
        )
        client = self._ensure_v1beta_client()

        questions_spec: Any = {
            "should_invest": {
                "type": "noul",
                "instructions": (
                    f"定量期待値（EV >= {eff_min_ev:.2f}）を持つ馬が存在し、かつ展開・定性面からも"
                    "十分な優位性があり投資対象とすべきレースですか？"
                ),
            },
            "pace_scenario": {
                "type": "choice",
                "instructions": (
                    "出走メンバーの脚質構成から最も可能性の高いペース展開を選んでください。"
                ),
                "criteria": {
                    "high_pace": ("逃げ・先行馬が競り合い前傾ラップ（差し・追込有利）になる展開。"),
                    "middle_pace": "淀みのない平均ペースで実力・立ち回りが問われる展開。",
                    "slow_pace": "単騎逃げまたは先行勢が手薄でスローの瞬発力勝負になる展開。",
                },
            },
        }
        result = client.decisions.create(
            model=self._settings.decision_model,
            input=context_text,
            questions=questions_spec,
        )

        answers = result.answers or {}
        invest_ans = answers["should_invest"]
        pace_ans = answers["pace_scenario"]
        prob = float(getattr(invest_ans, "noul", 0.0))
        conf = float(getattr(invest_ans, "confidence", 0.0))
        pace = str(getattr(pace_ans, "choice", "middle_pace"))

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
        score_mode: ScoreMode = "benter",
        feedback_bundle: FeedbackContextBundle | None = None,
        alpha_bundle: AlphaContextBundle | None = None,
    ) -> RaceStrategyReport:
        """Interactions API の構造化出力を用いて最終買い目戦略レポートを生成する。"""
        context_text = format_race_context(
            entries,
            scored_horses,
            exotic_candidates,
            score_mode=score_mode,
            feedback_bundle=feedback_bundle,
            alpha_bundle=alpha_bundle,
        )
        prompt = (
            f"{context_text}\n\n"
            f"--- 事前判定ゲート結果 ---\n"
            f"想定ペースシナリオ: {decision.pace_scenario}\n"
            f"参戦推奨確率: {decision.invest_probability:.2f}\n\n"
            "上記データ（市場ハック診断・過去回顧からの次走特注シグナル・同コース反省ルールを含む）に基づき、"
            "展開推論・本命馬・穴馬・リスク要因および資金配分比率合計100%の推奨買い目を出力してください。"
        )
        output_text = self._invoke_structured_interaction(
            system_instruction=_SYSTEM_INSTRUCTION,
            prompt=prompt,
            json_schema=RaceStrategyReport.model_json_schema(),
        )
        raw_report = RaceStrategyReport.model_validate_json(output_text)
        return sanitize_strategy_report(raw_report, entries, scored_horses)

    def synthesize_race_review(self, post_mortem_prompt: str) -> GeminiPostMortemOutput:
        """Interactions API の構造化出力を用いて事後レース回顧・敗因診断・次走教訓を生成する。"""
        output_text = self._invoke_structured_interaction(
            system_instruction=_REVIEW_SYSTEM_INSTRUCTION,
            prompt=post_mortem_prompt,
            json_schema=GeminiPostMortemOutput.model_json_schema(),
        )
        return GeminiPostMortemOutput.model_validate_json(output_text)
