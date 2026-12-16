"""DuckDB 過去走履歴を用いたポイント・イン・タイム（ゼロリーク）41特徴量・自動補完エンジン。

手作業での指数計算や特徴量入力を不要にするため、出馬表の馬名・騎手名・血統・開催コース・レースIDから
当該レースより前 (race_id < target_race_id) の確定履歴のみを高速一括検索し、41次元推論に必要な
全ドメイン特徴量（指数・上がり順位・血統適性・脚質・展開耐性・外回しロス・騎手調教師勝率）を自動合成する。
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from datetime import date
from typing import Final

from keiba_ai.data.repository import RaceDataRepository, normalize_pedigree_horse_name
from keiba_ai.data.scraper import infer_race_class_code
from keiba_ai.schemas import FeatureEnrichmentSummary, HorseEntry, RunningStyle

_DIST_PATTERN: Final[re.Pattern[str]] = re.compile(r"(\d{3,4})\s*m?")

# 騎手・調教師・血統（父/母父）勝率および上がり指数の経験ベイズ縮小推定ハイパーパラメータ
_JOCKEY_PRIOR_MEAN: Final[float] = 0.07
_JOCKEY_PRIOR_STRENGTH: Final[float] = 15.0
_TRAINER_PRIOR_MEAN: Final[float] = 0.07
_TRAINER_PRIOR_STRENGTH: Final[float] = 20.0
_SIRE_PRIOR_MEAN: Final[float] = 0.07
_SIRE_PRIOR_STRENGTH: Final[float] = 25.0
_BMS_PRIOR_MEAN: Final[float] = 0.07
_BMS_PRIOR_STRENGTH: Final[float] = 30.0
_SIRE_KICK_PRIOR_MEAN: Final[float] = 0.0
_SIRE_KICK_PRIOR_STRENGTH: Final[float] = 20.0


def parse_course_distance_m(course: str, default_m: int = 1800) -> int:
    """コース文字列から競走距離 (m) を抽出する。"""
    match = _DIST_PATTERN.search(course)
    return int(match.group(1)) if match else default_m


def parse_course_surface_and_bucket(course: str) -> tuple[str, str]:
    """コース文字列（例: '中山芝2500m', '東京ダ1600m'）から馬場区分と距離帯バケットを抽出する。"""
    surface = "芝" if "芝" in course else "ダ"
    dist_m = parse_course_distance_m(course, default_m=1800)
    if dist_m <= 1400:
        bucket = "sprint"
    elif dist_m <= 1700:
        bucket = "mile"
    elif dist_m <= 2100:
        bucket = "mid"
    else:
        bucket = "long"
    return surface, bucket


def _parse_race_id_date(race_id: str) -> date | None:
    """先頭8桁が YYYYMMDD 形式の正規化 race_id から日付オブジェクトを復元する。"""
    prefix = race_id.strip()[:8]
    if len(prefix) != 8 or not prefix.isdigit():
        return None
    try:
        return date(int(prefix[:4]), int(prefix[4:6]), int(prefix[6:8]))
    except ValueError:
        return None


def _as_float(val: object, default: float) -> float:
    if val is None or val == "":
        return default
    return float(str(val))


def _as_int(val: object, default: int) -> int:
    if val is None or val == "":
        return default
    return int(str(val))


def _estimate_realized_speed(history_row: dict[str, object]) -> float:
    """テレメトリ実績指数があれば優先使用し、無ければ事前指数と確定着順から事後更新推定する。"""
    exact_fig = history_row.get("realized_speed_fig")
    if exact_fig is not None and exact_fig != "":
        return min(max(_as_float(exact_fig, 88.0), 50.0), 135.0)
    pre_speed = _as_float(history_row.get("speed_index"), 88.0)
    pos = _as_int(history_row.get("finish_position"), 8)
    head_count = max(_as_int(history_row.get("head_count"), 14), pos, 2)
    percentile = (head_count - pos) / max(head_count - 1, 1)
    realized = 0.65 * pre_speed + 0.35 * (78.0 + 32.0 * percentile)
    return min(max(realized, 50.0), 130.0)


def _weighted_recent_mean(values: list[float], decay: float = 0.75) -> float:
    """直近走ほど重みを大きくした指数減衰加重平均を計算する（values[0] が最新走）。"""
    if not values:
        return 0.0
    weights = [decay**idx for idx in range(len(values))]
    w_sum = sum(weights)
    return sum(v * w for v, w in zip(values, weights, strict=True)) / max(w_sum, 1e-9)


def _compute_last3f_rank_features(prior_starts: list[dict[str, object]]) -> tuple[float, float]:
    """確定過去走リスト（最新順）から前走上がり3F順位率と直近3走・2位以内ベイズ平滑率を返す。"""
    if not prior_starts:
        return 0.5, 0.15

    latest = prior_starts[0]
    latest_rank = latest.get("realized_last3f_rank")
    latest_hc = _as_int(latest.get("head_count"), 14)
    if latest_rank is not None and _as_int(latest_rank, 0) >= 1 and latest_hc >= 2:
        rank_i = min(max(_as_int(latest_rank, 1), 1), latest_hc)
        prev_rank_pct = round(min(max((latest_hc - rank_i) / max(latest_hc - 1, 1), 0.0), 1.0), 4)
    else:
        prev_rank_pct = 0.5

    valid_cnt = 0
    top2_cnt = 0
    for row in prior_starts[:3]:
        raw_r = row.get("realized_last3f_rank")
        if raw_r is not None:
            r_val = _as_int(raw_r, 0)
            if r_val >= 1:
                valid_cnt += 1
                if r_val <= 2:
                    top2_cnt += 1
    top2_rate = round((top2_cnt + 0.15) / (valid_cnt + 1.0), 4)
    return prev_rank_pct, top2_rate


def _resolve_pedigree_eb_updates(
    entry: HorseEntry,
    eff_sire: str,
    eff_bms: str,
    target_surface: str,
    target_bucket: str,
    sire_cond_stats: dict[tuple[str, str, str], tuple[int, int]],
    bms_cond_stats: dict[tuple[str, str, str], tuple[int, int]],
    sire_kick_stats: dict[tuple[str, str], tuple[int, float]],
    overwrite_core_stats: bool,
) -> dict[str, object]:
    """父・母父のゼロリーク過去統計から経験ベイズ41次元用特徴量更新辞書を生成する。"""
    updates: dict[str, object] = {}
    if eff_sire and entry.sire_name != eff_sire:
        updates["sire_name"] = eff_sire
    if eff_bms and entry.bms_name != eff_bms:
        updates["bms_name"] = eff_bms

    if eff_sire:
        s_starts, s_wins = sire_cond_stats.get((eff_sire, target_surface, target_bucket), (0, 0))
        eb_sire_wr = round(
            min(
                max(
                    (s_wins + _SIRE_PRIOR_MEAN * _SIRE_PRIOR_STRENGTH)
                    / (s_starts + _SIRE_PRIOR_STRENGTH),
                    0.0,
                ),
                1.0,
            ),
            4,
        )
        if overwrite_core_stats or abs(entry.sire_cond_win_rate - _SIRE_PRIOR_MEAN) < 1e-6:
            updates["sire_cond_win_rate"] = eb_sire_wr

        k_starts, k_sum = sire_kick_stats.get((eff_sire, target_surface), (0, 0.0))
        eb_sire_kick = round(
            min(
                max(
                    (k_sum + _SIRE_KICK_PRIOR_MEAN * _SIRE_KICK_PRIOR_STRENGTH)
                    / (k_starts + _SIRE_KICK_PRIOR_STRENGTH),
                    -10.0,
                ),
                10.0,
            ),
            4,
        )
        if overwrite_core_stats or abs(entry.sire_closing_kick_avg - _SIRE_KICK_PRIOR_MEAN) < 1e-6:
            updates["sire_closing_kick_avg"] = eb_sire_kick
    elif overwrite_core_stats:
        updates["sire_cond_win_rate"] = _SIRE_PRIOR_MEAN
        updates["sire_closing_kick_avg"] = _SIRE_KICK_PRIOR_MEAN

    if eff_bms:
        b_starts, b_wins = bms_cond_stats.get((eff_bms, target_surface, target_bucket), (0, 0))
        eb_bms_wr = round(
            min(
                max(
                    (b_wins + _BMS_PRIOR_MEAN * _BMS_PRIOR_STRENGTH)
                    / (b_starts + _BMS_PRIOR_STRENGTH),
                    0.0,
                ),
                1.0,
            ),
            4,
        )
        if overwrite_core_stats or abs(entry.bms_cond_win_rate - _BMS_PRIOR_MEAN) < 1e-6:
            updates["bms_cond_win_rate"] = eb_bms_wr
    elif overwrite_core_stats:
        updates["bms_cond_win_rate"] = _BMS_PRIOR_MEAN

    return updates


class DuckDBFeatureStore:
    """DuckDB リポジトリ上の過去確定履歴から41次元特徴量を自動補完する Feature Store。"""

    def __init__(self, repository: RaceDataRepository) -> None:
        self._repository = repository

    @staticmethod
    def _enrich_entries_from_maps(
        entries: list[HorseEntry],
        horse_hist_map: dict[str, list[dict[str, object]]],
        jockey_stats_map: dict[str, tuple[int, int]],
        trainer_stats_map: dict[str, tuple[int, int]],
        pedigree_pairs: dict[str, tuple[str, str]],
        sire_cond_stats: dict[tuple[str, str, str], tuple[int, int]],
        bms_cond_stats: dict[tuple[str, str, str], tuple[int, int]],
        sire_kick_stats: dict[tuple[str, str], tuple[int, float]],
        overwrite_core_stats: bool = False,
    ) -> tuple[list[HorseEntry], FeatureEnrichmentSummary]:
        """事前に取得済みの各種ゼロリーク辞書から1レース分の41次元特徴量を合成する。"""
        race_id = entries[0].race_id
        target_dt = _parse_race_id_date(race_id)

        enriched_list: list[HorseEntry] = []
        matched_horses = 0
        matched_jockeys = 0

        for entry in entries:
            updates: dict[str, object] = {}
            target_surface, target_bucket = parse_course_surface_and_bucket(entry.course)

            # 1. 騎手・調教師直近勝率の経験ベイズ補完
            j_stat = jockey_stats_map.get(entry.jockey_name)
            if j_stat is not None:
                rides, wins = j_stat
                matched_jockeys += 1
                if overwrite_core_stats or abs(entry.jockey_win_rate - _JOCKEY_PRIOR_MEAN) < 1e-6:
                    eb_wr = (wins + _JOCKEY_PRIOR_MEAN * _JOCKEY_PRIOR_STRENGTH) / (
                        rides + _JOCKEY_PRIOR_STRENGTH
                    )
                    updates["jockey_win_rate"] = round(min(max(eb_wr, 0.0), 1.0), 4)
            elif overwrite_core_stats:
                updates["jockey_win_rate"] = _JOCKEY_PRIOR_MEAN

            if entry.trainer_name:
                t_stat = trainer_stats_map.get(entry.trainer_name)
                if t_stat is not None:
                    t_starts, t_wins = t_stat
                    if (
                        overwrite_core_stats
                        or abs(entry.trainer_win_rate - _TRAINER_PRIOR_MEAN) < 1e-6
                    ):
                        eb_twr = (t_wins + _TRAINER_PRIOR_MEAN * _TRAINER_PRIOR_STRENGTH) / (
                            t_starts + _TRAINER_PRIOR_STRENGTH
                        )
                        updates["trainer_win_rate"] = round(min(max(eb_twr, 0.0), 1.0), 4)
                elif overwrite_core_stats:
                    updates["trainer_win_rate"] = _TRAINER_PRIOR_MEAN

            # 2. 競走馬の過去走プロファイル補完（上がり3F順位2特徴量含む）
            prior_starts = horse_hist_map.get(entry.horse_name, [])
            if prior_starts:
                matched_horses += 1
                latest = prior_starts[0]
                recent_5 = prior_starts[:5]
                realized_figs = [_estimate_realized_speed(r) for r in recent_5]

                is_placeholder_speed = abs(entry.speed_index - 88.0) < 1e-6
                if overwrite_core_stats or is_placeholder_speed:
                    updates["speed_index"] = round(_weighted_recent_mean(realized_figs), 2)

                    raw_3fs = [
                        _as_float(
                            r.get("realized_last3f")
                            if r.get("realized_last3f") is not None
                            else r.get("last_3f_avg"),
                            35.5,
                        )
                        for r in recent_5
                    ]
                    updates["last_3f_avg"] = round(
                        min(max(_weighted_recent_mean(raw_3fs), 31.0), 44.5),
                        2,
                    )

                    styles = [
                        str(r.get("realized_style") or r.get("running_style") or "stalk")
                        for r in recent_5
                    ]
                    top_style_str = Counter(styles).most_common(1)[0][0]
                    if top_style_str in ("escape", "lead", "stalk", "closer"):
                        updates["running_style"] = RunningStyle(top_style_str)

                prev_3f_pct, top2_3f_rate = _compute_last3f_rank_features(prior_starts)
                if overwrite_core_stats or abs(entry.prev_last3f_rank_pct - 0.5) < 1e-6:
                    updates["prev_last3f_rank_pct"] = prev_3f_pct
                if overwrite_core_stats or abs(entry.recent3_top2_last3f_rate - 0.15) < 1e-6:
                    updates["recent3_top2_last3f_rate"] = top2_3f_rate

                # 休養日数の自動算出
                prev_dt = _parse_race_id_date(str(latest.get("race_id") or ""))
                if target_dt is not None and prev_dt is not None and target_dt >= prev_dt:
                    rest_days = min(max((target_dt - prev_dt).days, 0), 1500)
                    if overwrite_core_stats or entry.days_since_last_race == 35:
                        updates["days_since_last_race"] = rest_days
                else:
                    rest_days = entry.days_since_last_race

                # 当日馬体重未発表時の前走馬体重フォールバック
                if abs(entry.horse_weight - 470.0) < 1e-6 and abs(entry.horse_weight_diff) < 1e-6:
                    prev_hw = _as_float(latest.get("horse_weight"), 470.0)
                    if 330.0 <= prev_hw <= 660.0:
                        updates["horse_weight"] = prev_hw

                # 芝・ダート適性および距離帯適性の算出
                same_surf_figs = [
                    _estimate_realized_speed(r) - 90.0
                    for r in prior_starts
                    if parse_course_surface_and_bucket(str(r.get("course") or ""))[0]
                    == target_surface
                ]
                if same_surf_figs and (
                    overwrite_core_stats or abs(entry.surface_aptitude_index) < 1e-6
                ):
                    updates["surface_aptitude_index"] = round(
                        _weighted_recent_mean(same_surf_figs), 3
                    )
                elif overwrite_core_stats and not same_surf_figs:
                    updates["surface_aptitude_index"] = 0.0

                same_dist_figs = [
                    _estimate_realized_speed(r) - 90.0
                    for r in prior_starts
                    if parse_course_surface_and_bucket(str(r.get("course") or ""))[1]
                    == target_bucket
                ]
                if same_dist_figs and (
                    overwrite_core_stats or abs(entry.distance_aptitude_index) < 1e-6
                ):
                    updates["distance_aptitude_index"] = round(
                        _weighted_recent_mean(same_dist_figs), 3
                    )
                elif overwrite_core_stats and not same_dist_figs:
                    updates["distance_aptitude_index"] = 0.0

                # 展開・ラップ・コーナー隊列特徴量の自動引き継ぎ（実績テレメトリ優先）
                if overwrite_core_stats or abs(entry.closing_kick_index) < 1e-6:
                    kick_vals = [
                        _as_float(
                            r.get("realized_closing_kick")
                            if r.get("realized_closing_kick") is not None
                            else r.get("closing_kick_index"),
                            0.0,
                        )
                        for r in recent_5
                    ]
                    updates["closing_kick_index"] = round(_weighted_recent_mean(kick_vals), 4)

                if overwrite_core_stats or abs(entry.corner_gain_index) < 1e-6:
                    gain_vals = [
                        _as_float(
                            r.get("realized_corner_gain")
                            if r.get("realized_corner_gain") is not None
                            else r.get("corner_gain_index"),
                            0.0,
                        )
                        for r in recent_5
                    ]
                    updates["corner_gain_index"] = round(_weighted_recent_mean(gain_vals), 4)

                if overwrite_core_stats or abs(entry.high_pace_aptitude) < 1e-6:
                    hp_vals = [
                        _estimate_realized_speed(r) - 90.0
                        if (
                            r.get("race_pace_diff") is not None
                            and _as_float(r.get("race_pace_diff"), 0.0) <= -0.8
                        )
                        else _as_float(r.get("high_pace_aptitude"), 0.0)
                        for r in recent_5
                    ]
                    updates["high_pace_aptitude"] = round(_weighted_recent_mean(hp_vals), 4)

                if overwrite_core_stats or abs(entry.slow_pace_aptitude) < 1e-6:
                    sp_vals = [
                        _estimate_realized_speed(r) - 90.0
                        if (
                            r.get("race_pace_diff") is not None
                            and _as_float(r.get("race_pace_diff"), 0.0) >= 0.8
                        )
                        else _as_float(r.get("slow_pace_aptitude"), 0.0)
                        for r in recent_5
                    ]
                    updates["slow_pace_aptitude"] = round(_weighted_recent_mean(sp_vals), 4)

                if overwrite_core_stats or abs(entry.prev_outside_loss) < 1e-6:
                    raw_out_loss = (
                        latest.get("realized_outside_loss")
                        if latest.get("realized_outside_loss") is not None
                        else latest.get("prev_outside_loss")
                    )
                    updates["prev_outside_loss"] = round(
                        max(_as_float(raw_out_loss, 0.0), 0.0),
                        2,
                    )

                # 鞍上強化ショック (今走騎手勝率 - 前走騎手勝率)
                curr_jwr = float(updates.get("jockey_win_rate", entry.jockey_win_rate))  # type: ignore[arg-type]
                prev_jname = str(latest.get("jockey_name") or "")
                prev_j_stat = jockey_stats_map.get(prev_jname)
                if prev_j_stat is not None:
                    p_rides, p_wins = prev_j_stat
                    prev_jwr = (p_wins + _JOCKEY_PRIOR_MEAN * _JOCKEY_PRIOR_STRENGTH) / (
                        p_rides + _JOCKEY_PRIOR_STRENGTH
                    )
                else:
                    prev_jwr = curr_jwr
                if overwrite_core_stats or abs(entry.jockey_win_rate_delta) < 1e-6:
                    updates["jockey_win_rate_delta"] = round(curr_jwr - prev_jwr, 4)

                # 距離増減ショック (今走距離 - 前走距離)
                today_dist = parse_course_distance_m(entry.course)
                raw_prev_dist = latest.get("distance_m")
                prev_dist = (
                    _as_int(raw_prev_dist, today_dist)
                    if raw_prev_dist is not None
                    else parse_course_distance_m(str(latest.get("course") or ""), today_dist)
                )
                if overwrite_core_stats or abs(entry.distance_change_m) < 1e-6:
                    updates["distance_change_m"] = float(
                        min(max(today_dist - prev_dist, -2400), 2400)
                    )

                # 前走競走格差 (前走クラス - 今走クラス: 正値ほど相手緩和)
                today_cls = infer_race_class_code(entry.race_name)
                raw_prev_cls = latest.get("race_class_code")
                if raw_prev_cls is not None and (
                    overwrite_core_stats or abs(entry.prev_class_diff) < 1e-6
                ):
                    updates["prev_class_diff"] = float(_as_int(raw_prev_cls, today_cls) - today_cls)
                elif overwrite_core_stats:
                    updates["prev_class_diff"] = 0.0

                if (
                    overwrite_core_stats and entry.qualitative_note.startswith("DB自動補完(")
                ) or not entry.qualitative_note.strip():
                    prev_pos = latest.get("finish_position")
                    n_hist = len(prior_starts)
                    updates["qualitative_note"] = (
                        f"DB自動補完(過去{n_hist}走 / 前走{prev_pos}着 / 中{rest_days}日)"
                    )
            elif overwrite_core_stats:
                updates.update(
                    {
                        "speed_index": 88.0,
                        "last_3f_avg": 35.5,
                        "days_since_last_race": 35,
                        "surface_aptitude_index": 0.0,
                        "distance_aptitude_index": 0.0,
                        "closing_kick_index": 0.0,
                        "corner_gain_index": 0.0,
                        "high_pace_aptitude": 0.0,
                        "slow_pace_aptitude": 0.0,
                        "prev_outside_loss": 0.0,
                        "jockey_win_rate_delta": 0.0,
                        "distance_change_m": 0.0,
                        "prev_class_diff": 0.0,
                        "prev_last3f_rank_pct": 0.5,
                        "recent3_top2_last3f_rate": 0.15,
                    }
                )

            # 3. 血統（父・母父）条件別ゼロリーク経験ベイズ特徴量
            pair = pedigree_pairs.get(entry.horse_name) or pedigree_pairs.get(
                normalize_pedigree_horse_name(entry.horse_name)
            )
            eff_sire = entry.sire_name.strip() or (pair[0] if pair else "")
            eff_bms = entry.bms_name.strip() or (pair[1] if pair else "")
            ped_updates = _resolve_pedigree_eb_updates(
                entry=entry,
                eff_sire=eff_sire,
                eff_bms=eff_bms,
                target_surface=target_surface,
                target_bucket=target_bucket,
                sire_cond_stats=sire_cond_stats,
                bms_cond_stats=bms_cond_stats,
                sire_kick_stats=sire_kick_stats,
                overwrite_core_stats=overwrite_core_stats,
            )
            updates.update(ped_updates)

            enriched_list.append(entry.model_copy(update=updates) if updates else entry)

        summary = FeatureEnrichmentSummary(
            race_id=race_id,
            total_runners=len(entries),
            matched_horses=matched_horses,
            matched_jockeys=matched_jockeys,
            cold_start_horses=len(entries) - matched_horses,
        )
        return enriched_list, summary

    def enrich_entries(
        self,
        entries: list[HorseEntry],
        overwrite_core_stats: bool = False,
    ) -> tuple[list[HorseEntry], FeatureEnrichmentSummary]:
        """出走馬リストに対して当該レースより前の過去走・騎手・血統履歴から特徴量を一括自動補完する。

        Args:
            entries: 補完対象の出走馬リスト（同一 race_id）。
            overwrite_core_stats: True の場合、出馬表の speed_index / last_3f_avg / running_style も
                DB過去走実績からの再合成値で上書きする（生 HTML / 最小 CSV 取込時に有効）。
        """
        if not entries:
            return [], FeatureEnrichmentSummary(
                race_id="",
                total_runners=0,
                matched_horses=0,
                matched_jockeys=0,
                cold_start_horses=0,
            )

        race_id = entries[0].race_id
        horse_names = [e.horse_name for e in entries]
        jockey_names = [e.jockey_name for e in entries]

        horse_hist_map = self._repository.fetch_prior_horse_history(
            horse_names=horse_names,
            before_race_id=race_id,
            max_starts_per_horse=8,
        )
        prev_jockey_names = [
            str(starts[0].get("jockey_name") or "")
            for starts in horse_hist_map.values()
            if starts and starts[0].get("jockey_name")
        ]
        all_jockey_names = list({*jockey_names, *prev_jockey_names})
        jockey_stats_map = self._repository.fetch_prior_jockey_stats(
            jockey_names=all_jockey_names,
            before_race_id=race_id,
            max_rides=300,
        )
        trainer_names = [e.trainer_name for e in entries if e.trainer_name.strip()]
        trainer_stats_map = self._repository.fetch_prior_trainer_stats(
            trainer_names=trainer_names,
            before_race_id=race_id,
            max_starts=400,
        )

        ped_records = self._repository.get_pedigree_map(horse_names)
        pedigree_pairs: dict[str, tuple[str, str]] = {
            hname: (rec.sire_name, rec.bms_name) for hname, rec in ped_records.items()
        }
        sire_names: list[str] = []
        bms_names: list[str] = []
        for e in entries:
            pair = pedigree_pairs.get(e.horse_name) or pedigree_pairs.get(
                normalize_pedigree_horse_name(e.horse_name)
            )
            eff_sire = e.sire_name.strip() or (pair[0] if pair else "")
            eff_bms = e.bms_name.strip() or (pair[1] if pair else "")
            if eff_sire:
                sire_names.append(eff_sire)
            if eff_bms:
                bms_names.append(eff_bms)

        sire_cond_stats, bms_cond_stats, sire_kick_stats = (
            self._repository.fetch_prior_pedigree_stats(
                sire_names=sire_names,
                bms_names=bms_names,
                before_race_id=race_id,
            )
        )
        return self._enrich_entries_from_maps(
            entries=entries,
            horse_hist_map=horse_hist_map,
            jockey_stats_map=jockey_stats_map,
            trainer_stats_map=trainer_stats_map,
            pedigree_pairs=pedigree_pairs,
            sire_cond_stats=sire_cond_stats,
            bms_cond_stats=bms_cond_stats,
            sire_kick_stats=sire_kick_stats,
            overwrite_core_stats=overwrite_core_stats,
        )

    def enrich_race_in_db(
        self,
        race_id: str,
        overwrite_core_stats: bool = False,
    ) -> FeatureEnrichmentSummary:
        """すでに DuckDB に格納されている指定レースの出走馬を過去履歴で補完し上書き保存する。"""
        entries = self._repository.get_race_entries(race_id)
        if not entries:
            raise ValueError(f"指定された race_id の出走データが存在しません: {race_id}")
        enriched, summary = self.enrich_entries(
            entries,
            overwrite_core_stats=overwrite_core_stats,
        )
        self._repository.ingest_entries(enriched)
        return summary

    def rebuild_chronological_features(
        self,
        since_race_id: str = "",
    ) -> dict[str, int]:
        """全レースを時系列昇順にインメモリ1パス走査し、ゼロリークPIT特徴量を高速再構築する。"""
        all_entries, telemetry_map, ped_map = (
            self._repository.fetch_all_entries_and_telemetry_for_rebuild()
        )
        if not all_entries:
            return {
                "rebuilt_races": 0,
                "total_runners": 0,
                "matched_horses": 0,
                "matched_jockeys": 0,
            }

        since_prefix = since_race_id.strip()
        grouped_races: dict[str, list[HorseEntry]] = defaultdict(list)
        for e in all_entries:
            grouped_races[e.race_id].append(e)

        horse_hist: dict[str, deque[dict[str, object]]] = defaultdict(lambda: deque(maxlen=8))
        jockey_rides: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=300))
        trainer_starts: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=400))
        sire_cond_counts: dict[tuple[str, str, str], list[int]] = {}
        bms_cond_counts: dict[tuple[str, str, str], list[int]] = {}
        sire_kick_counts: dict[tuple[str, str], list[float]] = {}

        # 当日略称騎手名（例: '川田'->'川田将雅', 'Ｍデムーロ'->'Ｍ．デムーロ'）解決インデックス
        norm_to_jockey: dict[str, str] = {}
        norm_to_trainer: dict[str, str] = {}

        def _norm_person_stem(raw: str, is_trainer: bool = False) -> str:
            s = re.sub(r"^[▲△☆◇★\s]+", "", raw.strip())
            if is_trainer:
                s = re.sub(r"^(?:\[?[東西地外]\]?|美浦|栗東|地方|海外)[\s・]*", "", s)
            return re.sub(r"[．.・\s]+", "", s)

        def _resolve_jockey_stat(jname: str) -> tuple[int, int] | None:
            q = jockey_rides.get(jname)
            if q:
                return len(q), sum(q)
            stem = _norm_person_stem(jname, is_trainer=False)
            if len(stem) < 2:
                return None
            # 既知フルネームの先頭一致/後方一致で最新の騎手を参照
            full = norm_to_jockey.get(stem)
            if full and jockey_rides.get(full):
                fq = jockey_rides[full]
                return len(fq), sum(fq)
            for norm_k, orig_k in norm_to_jockey.items():
                if norm_k.startswith(stem) or (len(stem) >= 3 and norm_k.endswith(stem)):
                    fq2 = jockey_rides.get(orig_k)
                    if fq2:
                        return len(fq2), sum(fq2)
            return None

        def _resolve_trainer_stat(tname: str) -> tuple[int, int] | None:
            if not tname.strip():
                return None
            q = trainer_starts.get(tname)
            if q:
                return len(q), sum(q)
            stem = _norm_person_stem(tname, is_trainer=True)
            if len(stem) < 2:
                return None
            full = norm_to_trainer.get(stem)
            if full and trainer_starts.get(full):
                fq = trainer_starts[full]
                return len(fq), sum(fq)
            for norm_k, orig_k in norm_to_trainer.items():
                if norm_k.startswith(stem):
                    fq2 = trainer_starts.get(orig_k)
                    if fq2:
                        return len(fq2), sum(fq2)
            return None

        rebuilt_races = 0
        total_runners = 0
        matched_horses = 0
        matched_jockeys = 0
        modified_entries: list[HorseEntry] = []

        for rid in sorted(grouped_races.keys()):
            r_entries = grouped_races[rid]

            # 1. 当該レースの事前統計構築（すべて prior_race_id < rid の累積のみ使用）
            local_ped_pairs: dict[str, tuple[str, str]] = {}
            local_sire_cond: dict[tuple[str, str, str], tuple[int, int]] = {}
            local_bms_cond: dict[tuple[str, str, str], tuple[int, int]] = {}
            local_sire_kick: dict[tuple[str, str], tuple[int, float]] = {}

            for e in r_entries:
                pair = ped_map.get(e.horse_name) or ped_map.get(
                    normalize_pedigree_horse_name(e.horse_name)
                )
                if pair is not None:
                    local_ped_pairs[e.horse_name] = pair
                eff_sire = e.sire_name.strip() or (pair[0] if pair else "")
                eff_bms = e.bms_name.strip() or (pair[1] if pair else "")
                surf, bucket = parse_course_surface_and_bucket(e.course)
                if eff_sire:
                    sc = sire_cond_counts.get((eff_sire, surf, bucket))
                    if sc is not None:
                        local_sire_cond[(eff_sire, surf, bucket)] = (sc[0], sc[1])
                    sk = sire_kick_counts.get((eff_sire, surf))
                    if sk is not None:
                        local_sire_kick[(eff_sire, surf)] = (int(sk[0]), float(sk[1]))
                if eff_bms:
                    bc = bms_cond_counts.get((eff_bms, surf, bucket))
                    if bc is not None:
                        local_bms_cond[(eff_bms, surf, bucket)] = (bc[0], bc[1])

            if not since_prefix or rid >= since_prefix:
                local_hist: dict[str, list[dict[str, object]]] = {}
                local_jockeys: dict[str, tuple[int, int]] = {}
                local_trainers: dict[str, tuple[int, int]] = {}
                for e in r_entries:
                    if e.horse_name in horse_hist:
                        hist_list = list(horse_hist[e.horse_name])
                        local_hist[e.horse_name] = hist_list
                        pj = str(hist_list[0].get("jockey_name") or "")
                        if pj and pj not in local_jockeys:
                            jst_p = _resolve_jockey_stat(pj)
                            if jst_p is not None:
                                local_jockeys[pj] = jst_p
                    if (
                        e.jockey_name
                        and e.jockey_name != "未定"
                        and e.jockey_name not in local_jockeys
                    ):
                        jst = _resolve_jockey_stat(e.jockey_name)
                        if jst is not None:
                            local_jockeys[e.jockey_name] = jst
                    if (
                        e.trainer_name
                        and e.trainer_name not in ("未定", "不明")
                        and e.trainer_name not in local_trainers
                    ):
                        tst = _resolve_trainer_stat(e.trainer_name)
                        if tst is not None:
                            local_trainers[e.trainer_name] = tst

                enriched, rep = self._enrich_entries_from_maps(
                    entries=r_entries,
                    horse_hist_map=local_hist,
                    jockey_stats_map=local_jockeys,
                    trainer_stats_map=local_trainers,
                    pedigree_pairs=local_ped_pairs,
                    sire_cond_stats=local_sire_cond,
                    bms_cond_stats=local_bms_cond,
                    sire_kick_stats=local_sire_kick,
                    overwrite_core_stats=True,
                )
                modified_entries.extend(enriched)
                rebuilt_races += 1
                total_runners += rep.total_runners
                matched_horses += rep.matched_horses
                matched_jockeys += rep.matched_jockeys
            else:
                # since_prefix より前のレースはコア過去走特徴量を維持しつつ血統3特徴量のみPIT補完
                race_changed = False
                patched_race: list[HorseEntry] = []
                for e in r_entries:
                    pair = local_ped_pairs.get(e.horse_name)
                    eff_sire = e.sire_name.strip() or (pair[0] if pair else "")
                    eff_bms = e.bms_name.strip() or (pair[1] if pair else "")
                    if eff_sire or eff_bms:
                        surf, bucket = parse_course_surface_and_bucket(e.course)
                        pu = _resolve_pedigree_eb_updates(
                            entry=e,
                            eff_sire=eff_sire,
                            eff_bms=eff_bms,
                            target_surface=surf,
                            target_bucket=bucket,
                            sire_cond_stats=local_sire_cond,
                            bms_cond_stats=local_bms_cond,
                            sire_kick_stats=local_sire_kick,
                            overwrite_core_stats=True,
                        )
                        if pu:
                            patched_race.append(e.model_copy(update=pu))
                            race_changed = True
                        else:
                            patched_race.append(e)
                    else:
                        patched_race.append(e)
                if race_changed:
                    modified_entries.extend(patched_race)

            # 2. 全馬スコアリング完了後、確定結果のみ時系列状態へ蓄積（同一レース内リーク完全遮断）
            completed_runners = [e for e in r_entries if e.finish_position is not None]
            if not completed_runners:
                continue
            head_count = len(completed_runners)
            for e in completed_runners:
                tel = telemetry_map.get((e.race_id, e.horse_number))
                hist_row: dict[str, object] = {
                    "horse_name": e.horse_name,
                    "race_id": e.race_id,
                    "course": e.course,
                    "jockey_name": e.jockey_name,
                    "speed_index": e.speed_index,
                    "last_3f_avg": e.last_3f_avg,
                    "running_style": e.running_style.value,
                    "finish_position": e.finish_position,
                    "horse_weight": e.horse_weight,
                    "surface_aptitude_index": e.surface_aptitude_index,
                    "distance_aptitude_index": e.distance_aptitude_index,
                    "closing_kick_index": e.closing_kick_index,
                    "high_pace_aptitude": e.high_pace_aptitude,
                    "slow_pace_aptitude": e.slow_pace_aptitude,
                    "corner_gain_index": e.corner_gain_index,
                    "prev_outside_loss": e.prev_outside_loss,
                    "realized_speed_fig": tel.get("realized_speed_fig") if tel else None,
                    "realized_last3f": tel.get("realized_last3f") if tel else None,
                    "realized_last3f_rank": tel.get("realized_last3f_rank") if tel else None,
                    "realized_closing_kick": tel.get("realized_closing_kick") if tel else None,
                    "realized_corner_gain": tel.get("realized_corner_gain") if tel else None,
                    "realized_outside_loss": tel.get("realized_outside_loss") if tel else None,
                    "realized_style": tel.get("realized_style") if tel else None,
                    "race_pace_diff": tel.get("race_pace_diff") if tel else None,
                    "race_class_code": tel.get("race_class_code") if tel else None,
                    "distance_m": tel.get("distance_m") if tel else None,
                    "head_count": tel.get("head_count", head_count) if tel else head_count,
                }
                horse_hist[e.horse_name].appendleft(hist_row)

                is_win = 1 if e.finish_position == 1 else 0
                if e.jockey_name and e.jockey_name != "未定":
                    jockey_rides[e.jockey_name].append(is_win)
                    j_stem = _norm_person_stem(e.jockey_name, is_trainer=False)
                    if len(j_stem) >= 2:
                        norm_to_jockey[j_stem] = e.jockey_name
                if e.trainer_name and e.trainer_name not in ("未定", "不明"):
                    trainer_starts[e.trainer_name].append(is_win)
                    t_stem = _norm_person_stem(e.trainer_name, is_trainer=True)
                    if len(t_stem) >= 2:
                        norm_to_trainer[t_stem] = e.trainer_name

                pair = local_ped_pairs.get(e.horse_name)
                eff_sire = e.sire_name.strip() or (pair[0] if pair else "")
                eff_bms = e.bms_name.strip() or (pair[1] if pair else "")
                surf, bucket = parse_course_surface_and_bucket(e.course)
                if eff_sire:
                    s_key = (eff_sire, surf, bucket)
                    sc = sire_cond_counts.get(s_key)
                    if sc is None:
                        sire_cond_counts[s_key] = [1, is_win]
                    else:
                        sc[0] += 1
                        sc[1] += is_win

                    eff_kick = (
                        float(tel["realized_closing_kick"])  # type: ignore[arg-type]
                        if (tel is not None and tel.get("realized_closing_kick") is not None)
                        else float(e.closing_kick_index)
                    )
                    sk_key = (eff_sire, surf)
                    sk = sire_kick_counts.get(sk_key)
                    if sk is None:
                        sire_kick_counts[sk_key] = [1.0, eff_kick]
                    else:
                        sk[0] += 1.0
                        sk[1] += eff_kick

                if eff_bms:
                    b_key = (eff_bms, surf, bucket)
                    bc = bms_cond_counts.get(b_key)
                    if bc is None:
                        bms_cond_counts[b_key] = [1, is_win]
                    else:
                        bc[0] += 1
                        bc[1] += is_win

        if modified_entries:
            self._repository.bulk_replace_entries(modified_entries)

        return {
            "rebuilt_races": rebuilt_races,
            "total_runners": total_runners,
            "matched_horses": matched_horses,
            "matched_jockeys": matched_jockeys,
        }
