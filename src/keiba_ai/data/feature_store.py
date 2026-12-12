"""DuckDB 過去走履歴を用いたポイント・イン・タイム（ゼロリーク）26特徴量・自動補完エンジン。

手作業での指数計算や特徴量入力を不要にするため、出馬表の馬名・騎手名・開催コース・レースIDから
当該レースより前 (race_id < target_race_id) の確定履歴のみを高速一括検索し、26次元推論に必要な
全ドメイン特徴量（指数・上がり・脚質・休養日数・芝ダ/距離適性・展開耐性・外回しロス・騎手勝率）を自動合成する。
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date
from typing import Final

from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import infer_race_class_code
from keiba_ai.schemas import FeatureEnrichmentSummary, HorseEntry, RunningStyle

_DIST_PATTERN: Final[re.Pattern[str]] = re.compile(r"(\d{3,4})\s*m?")

# 騎手・調教師勝率の経験ベイズ縮小推定ハイパーパラメータ
_JOCKEY_PRIOR_MEAN: Final[float] = 0.07
_JOCKEY_PRIOR_STRENGTH: Final[float] = 15.0
_TRAINER_PRIOR_MEAN: Final[float] = 0.07
_TRAINER_PRIOR_STRENGTH: Final[float] = 20.0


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


class DuckDBFeatureStore:
    """DuckDB リポジトリ上の過去確定履歴から26次元特徴量を自動補完する Feature Store。"""

    def __init__(self, repository: RaceDataRepository) -> None:
        self._repository = repository

    def enrich_entries(
        self,
        entries: list[HorseEntry],
        overwrite_core_stats: bool = False,
    ) -> tuple[list[HorseEntry], FeatureEnrichmentSummary]:
        """出走馬リストに対して当該レースより前の過去走・騎手履歴から特徴量を一括自動補完する。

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
        target_dt = _parse_race_id_date(race_id)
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

            # 2. 競走馬の過去走プロファイル補完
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
                    }
                )

            enriched_list.append(entry.model_copy(update=updates) if updates else entry)

        summary = FeatureEnrichmentSummary(
            race_id=race_id,
            total_runners=len(entries),
            matched_horses=matched_horses,
            matched_jockeys=matched_jockeys,
            cold_start_horses=len(entries) - matched_horses,
        )
        return enriched_list, summary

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
        """指定プレフィックス以降の全レースを時系列昇順で走査し、ゼロリークPIT特徴量を再構築する。"""
        race_ids = self._repository.list_race_ids_since(since_race_id=since_race_id)
        total_runners = 0
        matched_horses = 0
        matched_jockeys = 0
        for rid in race_ids:
            rep = self.enrich_race_in_db(race_id=rid, overwrite_core_stats=True)
            total_runners += rep.total_runners
            matched_horses += rep.matched_horses
            matched_jockeys += rep.matched_jockeys
        return {
            "rebuilt_races": len(race_ids),
            "total_runners": total_runners,
            "matched_horses": matched_horses,
            "matched_jockeys": matched_jockeys,
        }
