"""脱コモディティAI・市場ハック6施策の統合アルファエンジン（全施策個別ON/OFF・ゼロリーク設計）。

施策一覧:
1. intraday_bias    : 同日・同場・同馬場の直前確定Rから内外・脚質バイアスを動的補正
2. crowd_shield     : 大衆AIプロキシを構築し、AI過剰人気減点と非混雑アルファ加点
3. trouble_notes    : 前走制裁・不利備考(PIT)と条件替わり触媒の非構造文脈補正
4. odds_momentum    : 時系列オッズのスマートマネー検知と直前ボット縮小の保守補正
5. pace_exotics     : 先行圧・当日脚質バイアス適応型の展開相関MC連勝式
6. selectivity_gate : 超効率市場の見送り閾値引上げと条件激変カオス優位判定
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.gemini.analyzer import is_uniform_dummy_odds
from keiba_ai.ml.predictor import compute_race_history_maturity, softmax_probabilities
from keiba_ai.review.engine import extract_venue_name
from keiba_ai.schemas import (
    AlphaContextBundle,
    AlphaHackConfig,
    HorseEntry,
    IntradayTrackBiasSummary,
    MarketOddsSnapshotRecord,
    RaceTelemetryRecord,
    RunningStyle,
    ScoredHorse,
)

_STYLE_SCORE_MAP: dict[RunningStyle, float] = {
    RunningStyle.ESCAPE: 0.0,
    RunningStyle.LEAD: 0.33,
    RunningStyle.STALK: 0.67,
    RunningStyle.CLOSER: 1.0,
}

_MODULE_ALIASES: dict[str, str] = {
    "intraday": "enable_intraday_track_bias",
    "intraday_bias": "enable_intraday_track_bias",
    "crowd": "enable_crowd_ai_shield",
    "crowd_shield": "enable_crowd_ai_shield",
    "trouble": "enable_trouble_notes_alpha",
    "trouble_notes": "enable_trouble_notes_alpha",
    "momentum": "enable_odds_momentum_guard",
    "odds_momentum": "enable_odds_momentum_guard",
    "pace": "enable_pace_correlated_exotics",
    "pace_exotics": "enable_pace_correlated_exotics",
    "selectivity": "enable_market_selectivity_gate",
    "selectivity_gate": "enable_market_selectivity_gate",
}


@dataclass(frozen=True)
class IntradayPriorIndex:
    """バックテスト・アブレーション高速化用のインメモリ同日・同場・同馬場先行レース索引。"""

    grouped_races: dict[tuple[str, str, str], list[tuple[str, list[HorseEntry]]]]

    def get_prior_races(
        self,
        target_race_id: str,
        course: str,
    ) -> dict[str, tuple[list[HorseEntry], dict[int, RaceTelemetryRecord]]]:
        """target_race_id より前に確定した同日・同場・同馬場のレース辞書を O(k) で返す。"""
        if len(target_race_id) < 10 or not target_race_id[:8].isdigit():
            return {}
        day_key = target_race_id[:8]
        venue_key = extract_venue_name(course) or target_race_id[8:10]
        surf_key = "ダ" if "ダ" in course else "芝"
        bucket = self.grouped_races.get((day_key, venue_key, surf_key), [])
        out: dict[str, tuple[list[HorseEntry], dict[int, RaceTelemetryRecord]]] = {}
        for rid, ents in bucket:
            if rid >= target_race_id:
                break
            out[rid] = (ents, {})
        return out


def build_in_memory_intraday_index(
    completed_races: dict[str, list[HorseEntry]],
) -> IntradayPriorIndex:
    """確定済みレース辞書から同日・同場・同馬場バケットの昇順ソート済み索引を構築する。"""
    grouped: dict[tuple[str, str, str], list[tuple[str, list[HorseEntry]]]] = defaultdict(list)
    for rid in sorted(completed_races.keys()):
        ents = completed_races[rid]
        if not ents or len(rid) < 10 or not rid[:8].isdigit():
            continue
        day_key = rid[:8]
        course = ents[0].course
        venue_key = extract_venue_name(course) or rid[8:10]
        surf_key = "ダ" if "ダ" in course else "芝"
        grouped[(day_key, venue_key, surf_key)].append((rid, ents))
    return IntradayPriorIndex(grouped_races=dict(grouped))


def parse_alpha_overrides(
    base_config: AlphaHackConfig,
    disable_csv: str = "",
    only_csv: str = "",
) -> AlphaHackConfig:
    """CLI・API からのカンマ区切り指定 (disable / only) を AlphaHackConfig へ反映する。"""
    if only_csv.strip():
        only_tokens = {t.strip().lower() for t in only_csv.split(",") if t.strip()}
        if "none" in only_tokens or "off" in only_tokens:
            return AlphaHackConfig.all_disabled(max_delta=base_config.max_alpha_total_logit_delta)
        if "all" in only_tokens:
            cfg = AlphaHackConfig.all_enabled(max_delta=base_config.max_alpha_total_logit_delta)
        else:
            updates: dict[str, bool] = {}
            for tok in only_tokens:
                field_name = _MODULE_ALIASES.get(tok)
                if field_name is None:
                    valid = ", ".join(sorted(_MODULE_ALIASES.keys()))
                    raise ValueError(f"未対応の alpha 施策名です: {tok} (有効値: {valid})")
                updates[field_name] = True
            base_off = AlphaHackConfig.all_disabled(
                max_delta=base_config.max_alpha_total_logit_delta
            )
            cfg = base_off.model_copy(update=updates)
    else:
        cfg = base_config.model_copy()

    if disable_csv.strip():
        dis_tokens = {t.strip().lower() for t in disable_csv.split(",") if t.strip()}
        if "all" in dis_tokens:
            return AlphaHackConfig.all_disabled(max_delta=cfg.max_alpha_total_logit_delta)
        dis_updates: dict[str, bool] = {}
        for tok in dis_tokens:
            field_name = _MODULE_ALIASES.get(tok)
            if field_name is None:
                valid = ", ".join(sorted(_MODULE_ALIASES.keys()))
                raise ValueError(f"未対応の alpha 施策名です: {tok} (有効値: {valid})")
            dis_updates[field_name] = False
        cfg = cfg.model_copy(update=dis_updates)

    return cfg


def _zscore(arr: np.ndarray) -> np.ndarray:
    std = float(np.std(arr))
    if std < 1e-8:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - float(np.mean(arr))) / std


def _normalized_bracket(entry: HorseEntry, n_runners: int) -> float:
    if entry.bracket_number >= 1:
        return min(max((entry.bracket_number - 1.0) / 7.0, 0.0), 1.0)
    return min(max((entry.horse_number - 1.0) / max(n_runners - 1.0, 1.0), 0.0), 1.0)


def compute_crowd_ai_proxy_probs(
    entries: list[HorseEntry],
) -> tuple[dict[int, float], dict[int, int]]:
    """誰でも構築できる表面5指標（指数・上がり・騎手・厩舎・斤量）による大衆AIプロキシ勝率と順位を算出する。"""
    if not entries:
        return {}, {}
    speed_z = _zscore(np.array([e.speed_index for e in entries], dtype=np.float64))
    last3f_z = _zscore(np.array([-e.last_3f_avg for e in entries], dtype=np.float64))
    jockey_z = _zscore(np.array([e.jockey_win_rate for e in entries], dtype=np.float64))
    trainer_z = _zscore(np.array([e.trainer_win_rate for e in entries], dtype=np.float64))
    wcarry_z = _zscore(np.array([-e.weight_carried for e in entries], dtype=np.float64))

    crowd_logits = (
        0.44 * speed_z + 0.24 * last3f_z + 0.18 * jockey_z + 0.08 * trainer_z + 0.06 * wcarry_z
    )
    crowd_probs = softmax_probabilities(crowd_logits)
    order = sorted(
        range(len(entries)),
        key=lambda i: (-float(crowd_probs[i]), entries[i].horse_number),
    )
    rank_by_num = {entries[idx].horse_number: rank + 1 for rank, idx in enumerate(order)}
    prob_by_num = {
        entries[idx].horse_number: float(crowd_probs[idx]) for idx in range(len(entries))
    }
    return prob_by_num, rank_by_num


def compute_intraday_track_bias(
    target_entries: list[HorseEntry],
    prior_races: dict[str, tuple[list[HorseEntry], dict[int, RaceTelemetryRecord]]],
    min_prior_races: int = 2,
) -> IntradayTrackBiasSummary | None:
    """同日・同場・同馬場の確定済み先行レース群から経験ベイズ縮小付きの内外・脚質バイアスを算出する。"""
    if not target_entries or len(prior_races) < min_prior_races:
        return None

    course = target_entries[0].course
    venue_name = extract_venue_name(course) or (
        target_entries[0].race_id[8:10] if len(target_entries[0].race_id) >= 10 else "同場"
    )
    surface = "ダ" if "ダ" in course else "芝"

    rail_obs: list[float] = []
    style_obs: list[float] = []
    podium_weights = {1: 0.50, 2: 0.30, 3: 0.20}

    for rid in sorted(prior_races.keys()):
        p_entries, p_tels = prior_races[rid]
        completed = [e for e in p_entries if e.finish_position is not None]
        n_run = len(completed)
        if n_run < 5:
            continue
        top3 = [e for e in completed if e.finish_position in (1, 2, 3)]
        if len(top3) < 2:
            continue

        all_rails = [_normalized_bracket(e, n_run) for e in completed]
        mean_rail = sum(all_rails) / n_run
        all_styles = [
            _STYLE_SCORE_MAP[
                p_tels[e.horse_number].realized_style
                if e.horse_number in p_tels
                else e.running_style
            ]
            for e in completed
        ]
        mean_style = sum(all_styles) / n_run

        w_sum = sum(podium_weights.get(int(e.finish_position or 99), 0.0) for e in top3)
        if w_sum <= 0.0:
            continue
        top_rail = (
            sum(
                podium_weights.get(int(e.finish_position or 99), 0.0)
                * _normalized_bracket(e, n_run)
                for e in top3
            )
            / w_sum
        )
        top_style = (
            sum(
                podium_weights.get(int(e.finish_position or 99), 0.0)
                * _STYLE_SCORE_MAP[
                    p_tels[e.horse_number].realized_style
                    if e.horse_number in p_tels
                    else e.running_style
                ]
                for e in top3
            )
            / w_sum
        )
        rail_obs.append(min(max((top_rail - mean_rail) * 2.8, -1.0), 1.0))
        style_obs.append(min(max((top_style - mean_style) * 2.8, -1.0), 1.0))

    k = len(rail_obs)
    if k < min_prior_races:
        return None

    shrink = k / (k + 3.0)
    rail_idx = round(min(max((sum(rail_obs) / k) * shrink, -1.0), 1.0), 4)
    style_idx = round(min(max((sum(style_obs) / k) * shrink, -1.0), 1.0), 4)

    rail_lbl = (
        "内ラチ有利"
        if rail_idx <= -0.18
        else ("外伸び有利" if rail_idx >= 0.18 else "内外フラット")
    )
    style_lbl = (
        "逃げ先行有利"
        if style_idx <= -0.18
        else ("差し追込有利" if style_idx >= 0.18 else "脚質フラット")
    )
    if rail_lbl == "内外フラット" and style_lbl == "脚質フラット":
        bias_label = "フラット馬場"
    elif rail_lbl == "内外フラット":
        bias_label = style_lbl
    elif style_lbl == "脚質フラット":
        bias_label = rail_lbl
    else:
        bias_label = f"{rail_lbl}・{style_lbl}"

    summary_ja = (
        f"当日{venue_name}{surface}先行{k}R集計: {bias_label} "
        f"(内外={rail_idx:+.2f}, 脚質={style_idx:+.2f}, 信頼度={shrink:.0%})"
    )
    return IntradayTrackBiasSummary(
        venue_name=venue_name,
        surface=surface,
        prior_race_count=k,
        shrinkage_weight=round(shrink, 4),
        rail_bias_index=rail_idx,
        style_bias_index=style_idx,
        bias_label=bias_label,
        summary_ja=summary_ja,
    )


def _compute_win_odds_momentum(
    snapshots: list[MarketOddsSnapshotRecord],
) -> tuple[int, dict[int, float]]:
    """単勝オッズスナップショット列から (取得回数, 馬番別オッズ変化率) を計算する。"""
    if not snapshots:
        return 0, {}
    distinct_ts = sorted({s.captured_at for s in snapshots})
    if len(distinct_ts) < 2:
        return len(distinct_ts), {}

    first_by_num: dict[int, float] = {}
    last_by_num: dict[int, float] = {}
    for snap in snapshots:
        raw_c = snap.combination.strip()
        if not raw_c.isdigit():
            continue
        h_num = int(raw_c)
        if h_num not in first_by_num:
            first_by_num[h_num] = snap.odds
        last_by_num[h_num] = snap.odds

    drop_map: dict[int, float] = {}
    for h_num, first_o in first_by_num.items():
        last_o = last_by_num.get(h_num, first_o)
        if first_o > 1.0:
            drop_map[h_num] = round((last_o - first_o) / first_o, 4)
    return len(distinct_ts), drop_map


def _evaluate_trouble_and_catalyst(
    entry: HorseEntry,
    prior_incident_note: str,
    crowd_rank: int,
    has_review_value_signal: bool,
) -> tuple[float, list[str]]:
    """非構造テキスト（前走制裁・不利備考および今走馬具・条件触媒）からゼロリーク補正値を算出する。"""
    delta = 0.0
    tags: list[str] = []
    combined_note = f"{entry.qualitative_note} {prior_incident_note}".strip()

    excused_tokens = ("進路狭", "不利", "詰ま", "接触", "落鉄", "発馬躓", "ブレーキ")
    if (
        not has_review_value_signal
        and "斜行癖注意" not in combined_note
        and any(tok in combined_note for tok in excused_tokens)
    ):
        delta += 0.055
        tags.append("🩹前走不利巻き返し")

    catalyst_tokens = (
        "初ブリンカー",
        "ブリンカー",
        "去勢明け",
        "初ダート",
        "初芝",
        "チークピーシズ",
    )
    if any(tok in entry.qualitative_note for tok in catalyst_tokens):
        delta += 0.035
        tags.append("⚙条件変り触媒")

    risk_tokens = ("斜行癖注意", "気性難", "出遅れ癖", "ゲート難")
    if any(tok in combined_note for tok in risk_tokens):
        delta -= 0.035

    if (
        not has_review_value_signal
        and delta == 0.0
        and entry.prev_outside_loss >= 2.2
        and entry.closing_kick_index >= 0.20
        and crowd_rank >= 4
    ):
        delta += 0.035
        tags.append("🔄外回しロス妙味")

    return min(max(delta, -0.08), 0.08), tags


def _evaluate_market_selectivity(
    entries: list[HorseEntry],
    scored_horses: list[ScoredHorse],
    base_min_ev: float,
    intraday_bias: IntradayTrackBiasSummary | None,
    orthogonal_nums: list[int],
    enable_gate: bool,
) -> tuple[float, str, float, str]:
    """市場非効率度・カオス優位スコアを算出し、超効率市場の見送り閾値補正を判定する。"""
    if not entries or not scored_horses:
        return 0.5, "neutral", base_min_ev, ""

    pre_market = is_uniform_dummy_odds(entries)
    n = len(entries)
    inv_odds = {e.horse_number: 1.0 / max(e.odds, 1.01) for e in entries}
    inv_sum = sum(inv_odds.values())
    mkt_probs = {k: v / max(inv_sum, 1e-12) for k, v in inv_odds.items()}

    kl_div = 0.0
    if not pre_market:
        for sh in scored_horses:
            p_m = max(sh.win_prob, 1e-6)
            p_k = max(mkt_probs.get(sh.horse_number, 1.0 / n), 1e-6)
            kl_div += p_m * math.log(p_m / p_k)
        kl_div = max(kl_div, 0.0)

    maturity = compute_race_history_maturity(entries)
    young_ratio = sum(
        1 for e in entries if bool(re.search(r"[2２]", e.sex_age)) or "2歳" in e.race_name
    ) / max(n, 1)
    dist_shock_ratio = sum(1 for e in entries if abs(e.distance_change_m) >= 400.0) / max(n, 1)
    bias_mag = (
        max(abs(intraday_bias.rail_bias_index), abs(intraday_bias.style_bias_index))
        if intraday_bias is not None
        else 0.0
    )
    fb_cnt = sum(1 for s in scored_horses if s.feedback_signal == "next_out_value")

    chaos_edge = min(
        1.0,
        0.25 * (1.0 - maturity)
        + 0.25 * young_ratio
        + 0.20 * min(dist_shock_ratio * 2.0, 1.0)
        + 0.25 * bias_mag
        + 0.15 * min((len(orthogonal_nums) + fb_cnt) / 2.0, 1.0),
    )
    kl_score = 0.50 if pre_market else min(kl_div / 0.10, 1.0)
    exploitability = round(min(max(0.55 * kl_score + 0.45 * chaos_edge, 0.0), 1.0), 4)

    top_pure = min(scored_horses, key=lambda s: s.pure_rank)
    consensus_chalk = (
        not pre_market
        and top_pure.crowd_ai_rank == 1
        and top_pure.market_rank == 1
        and kl_div < 0.025
        and not orthogonal_nums
        and fb_cnt == 0
        and chaos_edge < 0.25
    )

    if not enable_gate:
        return exploitability, "neutral", base_min_ev, "市場選別ゲート無効"

    if consensus_chalk:
        eff_min = round(base_min_ev + 0.08, 4)
        note = (
            f"超効率市場警戒(非効率度={exploitability:.2f}): 大衆AI・市場・自モデルが"
            f"1番人気で一致し乖離極小のため最小EVを {base_min_ev:.2f}→{eff_min:.2f} へ厳格化"
        )
        return exploitability, "hyper_efficient_skip", eff_min, note

    if exploitability >= 0.68:
        eff_min = round(max(1.02, base_min_ev - 0.02), 4)
        note = (
            f"非効率カオス好機(非効率度={exploitability:.2f}): 大衆AI盲点"
            f"（馬場バイアス/条件替わり/非混雑妙味）が大きく最小EVを {eff_min:.2f} に設定"
        )
        return exploitability, "chaos_alpha_edge", eff_min, note

    note = f"標準市場効率(非効率度={exploitability:.2f}): 基準最小EV {base_min_ev:.2f} を適用"
    return exploitability, "neutral", base_min_ev, note


def apply_market_alpha_hacks(
    entries: list[HorseEntry],
    scored_horses: list[ScoredHorse],
    alpha_config: AlphaHackConfig,
    base_min_ev: float = 1.05,
    repository: RaceDataRepository | None = None,
    intraday_index: IntradayPriorIndex | None = None,
) -> tuple[list[ScoredHorse], AlphaContextBundle]:
    """個別ON/OFFフラグに従って市場ハック施策群を適用し、補正後スコアと診断バンドルを返す。"""
    if not entries or not scored_horses:
        return scored_horses, AlphaContextBundle(
            enabled_modules=list(alpha_config.enabled_module_names()),
            effective_min_ev=base_min_ev,
        )

    race_id = entries[0].race_id
    course = entries[0].course
    n_runners = len(entries)
    pre_market = is_uniform_dummy_odds(entries)
    entry_by_num = {e.horse_number: e for e in entries}

    crowd_probs, crowd_ranks = compute_crowd_ai_proxy_probs(entries)
    inv_odds = {e.horse_number: 1.0 / max(e.odds, 1.01) for e in entries}
    inv_sum = sum(inv_odds.values())
    mkt_probs = {k: v / max(inv_sum, 1e-12) for k, v in inv_odds.items()}

    # ① 当日リアルタイム馬場バイアス取得
    intraday_bias: IntradayTrackBiasSummary | None = None
    if alpha_config.enable_intraday_track_bias:
        prior_races: dict[str, tuple[list[HorseEntry], dict[int, RaceTelemetryRecord]]] = {}
        if intraday_index is not None:
            prior_races = intraday_index.get_prior_races(race_id, course)
        elif repository is not None:
            venue_name = extract_venue_name(course)
            surface = "ダ" if "ダ" in course else "芝"
            prior_races = repository.fetch_same_day_prior_races(race_id, venue_name, surface)
        intraday_bias = compute_intraday_track_bias(entries, prior_races)

    # ③ 前走制裁・不利備考のPIT取得
    prior_incidents: dict[str, tuple[str, str]] = {}
    if alpha_config.enable_trouble_notes_alpha and repository is not None:
        prior_incidents = repository.fetch_prior_horse_incident_notes(
            [e.horse_name for e in entries],
            before_race_id=race_id,
        )

    # ④ 時系列単勝オッズスナップショット取得
    snap_count = 0
    odds_drop_map: dict[int, float] = {}
    if alpha_config.enable_odds_momentum_guard and repository is not None:
        snaps = repository.fetch_win_odds_snapshots(race_id)
        snap_count, odds_drop_map = _compute_win_odds_momentum(snaps)

    ordered = sorted(scored_horses, key=lambda s: s.horse_number)
    eps = 1e-6
    base_win_probs = np.array([max(s.win_prob, eps) for s in ordered], dtype=np.float64)
    base_win_probs = base_win_probs / np.sum(base_win_probs)
    base_logits = np.log(base_win_probs)

    base_pure_probs = np.array([max(s.pure_win_prob, eps) for s in ordered], dtype=np.float64)
    base_pure_probs = base_pure_probs / np.sum(base_pure_probs)
    base_pure_logits = np.log(base_pure_probs)

    logit_deltas = np.zeros(len(ordered), dtype=np.float64)
    tags_by_num: dict[int, list[str]] = {s.horse_number: [] for s in ordered}
    odds_factor_by_num: dict[int, float] = {s.horse_number: 1.0 for s in ordered}

    ai_trap_nums: list[int] = []
    orthogonal_nums: list[int] = []
    smart_money_nums: list[int] = []

    max_cap = alpha_config.max_alpha_total_logit_delta

    for idx, sh in enumerate(ordered):
        h_num = sh.horse_number
        ent = entry_by_num[h_num]
        p_crowd = crowd_probs.get(h_num, 0.0)
        c_rank = crowd_ranks.get(h_num, 1)
        p_mkt = mkt_probs.get(h_num, 1.0 / max(n_runners, 1))
        p_pure = float(base_pure_probs[idx])
        h_delta = 0.0
        h_tags = tags_by_num[h_num]

        # ① 当日リアルタイム馬場バイアス適合補正
        if alpha_config.enable_intraday_track_bias and intraday_bias is not None:
            b_norm = _normalized_bracket(ent, n_runners)
            r_coord = (b_norm - 0.5) * 2.0
            s_coord = (_STYLE_SCORE_MAP[ent.running_style] - 0.5) * 2.0
            d_intra = min(
                max(
                    0.10 * (r_coord * intraday_bias.rail_bias_index)
                    + 0.10 * (s_coord * intraday_bias.style_bias_index),
                    -0.12,
                ),
                0.12,
            )
            h_delta += d_intra
            if d_intra >= 0.035:
                h_tags.append("🏟当日馬場バイアス適合")
            elif d_intra <= -0.045:
                h_tags.append("⛈当日馬場逆行")

        # ② 大衆AIプロキシ逆張り・AI過剰人気トラップ除去＆非混雑アルファ加点
        if alpha_config.enable_crowd_ai_shield:
            is_trap = (
                c_rank <= 3 and (p_crowd - p_pure) >= 0.045 and (pre_market or ent.odds <= 7.5)
            ) or (c_rank == 1 and sh.pure_rank >= 4 and (pre_market or ent.odds <= 5.5))
            is_ortho = (
                (p_pure - p_crowd) >= 0.035
                and (pre_market or (p_pure - p_mkt) >= 0.025)
                and sh.pure_rank <= 5
            )
            if is_trap:
                pen = min(max(0.85 * max(p_crowd - p_pure, 0.035), 0.03), 0.10)
                h_delta -= pen
                h_tags.append("🤖AI過剰人気警戒")
                ai_trap_nums.append(h_num)
            elif is_ortho:
                bst = min(max(0.80 * (p_pure - p_crowd), 0.025), 0.085)
                h_delta += bst
                h_tags.append("💎非混雑アルファ")
                orthogonal_nums.append(h_num)

        # ③ 前走制裁・不利備考および条件替わり触媒補正
        if alpha_config.enable_trouble_notes_alpha:
            prior_inc = prior_incidents.get(ent.horse_name, ("", ""))[1]
            d_trb, trb_tags = _evaluate_trouble_and_catalyst(
                entry=ent,
                prior_incident_note=prior_inc,
                crowd_rank=c_rank,
                has_review_value_signal=(sh.feedback_signal == "next_out_value"),
            )
            h_delta += d_trb
            h_tags.extend(trb_tags)

        # ④ 時系列オッズモメンタム＆大衆AI直前オッズ縮小（ボットクラッシュ）防衛
        if alpha_config.enable_odds_momentum_guard and not pre_market:
            drop_pct = odds_drop_map.get(h_num)
            if drop_pct is not None:
                if drop_pct <= -0.18 and (c_rank >= 3 or sh.market_rank >= 3):
                    h_delta += 0.045
                    h_tags.append(f"🔥スマートマネー({drop_pct:.0%})")
                    smart_money_nums.append(h_num)
                elif drop_pct >= 0.25 and sh.market_rank <= 4:
                    h_delta -= 0.035
                    h_tags.append(f"📉オッズ急騰({drop_pct:+.0%})")

            # 大衆AI上位なのに現在オッズがまだ甘い馬は締切直前のボット買い縮小を織り込む
            if c_rank <= 2 and p_crowd > p_mkt * 1.15 and h_num not in smart_money_nums:
                shrink_factor = min(max(1.0 - 0.45 * (p_crowd - p_mkt), 0.88), 0.98)
                odds_factor_by_num[h_num] = round(shrink_factor, 4)
                if shrink_factor <= 0.95:
                    h_tags.append("🛡直前AIオッズ縮小警戒")

        logit_deltas[idx] = min(max(h_delta, -max_cap), max_cap) if max_cap > 0.0 else 0.0

    has_prob_shift = bool(np.any(np.abs(logit_deltas) > 1e-9))
    adj_win_probs = (
        softmax_probabilities(base_logits + logit_deltas) if has_prob_shift else base_win_probs
    )
    adj_pure_probs = (
        softmax_probabilities(base_pure_logits + logit_deltas)
        if has_prob_shift
        else base_pure_probs
    )

    pure_order = sorted(
        range(len(ordered)),
        key=lambda i: (-float(adj_pure_probs[i]), ordered[i].horse_number),
    )
    new_pure_ranks = {ordered[i].horse_number: rank + 1 for rank, i in enumerate(pure_order)}

    updated_horses: list[ScoredHorse] = []
    for idx, sh in enumerate(ordered):
        h_num = sh.horse_number
        new_p = float(adj_win_probs[idx])
        new_pure = float(adj_pure_probs[idx])
        p_rank = new_pure_ranks[h_num]
        eff_factor = odds_factor_by_num[h_num]
        eff_ev = new_p * sh.odds * eff_factor
        updated_horses.append(
            sh.model_copy(
                update={
                    "win_prob": round(new_p, 4),
                    "expected_value": round(eff_ev, 4),
                    "pure_win_prob": round(new_pure, 4),
                    "pure_rank": p_rank,
                    "rank_divergence": sh.market_rank - p_rank,
                    "crowd_ai_prob": round(crowd_probs.get(h_num, 0.0), 4),
                    "crowd_ai_rank": crowd_ranks.get(h_num, 1),
                    "alpha_tags": tags_by_num[h_num],
                    "alpha_prob_delta": round(new_p - float(base_win_probs[idx]), 4),
                    "effective_odds_factor": eff_factor,
                    "odds_drop_pct": odds_drop_map.get(h_num),
                }
            )
        )

    updated_horses.sort(
        key=lambda item: (item.expected_value, item.pure_win_prob),
        reverse=True,
    )

    exploitability, regime, eff_min_ev, sel_note = _evaluate_market_selectivity(
        entries=entries,
        scored_horses=updated_horses,
        base_min_ev=base_min_ev,
        intraday_bias=intraday_bias,
        orthogonal_nums=orthogonal_nums,
        enable_gate=alpha_config.enable_market_selectivity_gate,
    )

    bundle = AlphaContextBundle(
        enabled_modules=list(alpha_config.enabled_module_names()),
        intraday_bias=intraday_bias,
        market_exploitability_score=exploitability,
        selectivity_regime=regime,
        effective_min_ev=eff_min_ev,
        selectivity_note=sel_note,
        ai_trap_horse_numbers=sorted(ai_trap_nums),
        orthogonal_alpha_horse_numbers=sorted(orthogonal_nums),
        smart_money_horse_numbers=sorted(smart_money_nums),
        odds_snapshot_count=snap_count,
    )
    return updated_horses, bundle
