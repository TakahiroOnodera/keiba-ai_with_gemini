"""DuckDB および Pydantic v2 を用いたレースデータ取込・クエリ基盤。

英語標準ヘッダーに加え、国内競馬データの日本語CSVヘッダー・日本語脚質表記の自動正規化、
および拡張ドメイン特徴量（枠番・馬体重増減・休養日数・コース/距離適性・騎手/調教師勝率）に対応する。
"""

from __future__ import annotations

import csv
import json
import re
import tempfile
import threading
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from keiba_ai.schemas import (
    BetLedgerEntry,
    BetLedgerSummary,
    CrawlProgressSummary,
    HorseEntry,
    HorsePedigreeRecord,
    HorseReviewSignal,
    LedgerModeStats,
    MarketOddsRecord,
    MarketOddsSnapshotRecord,
    PredictionSnapshotRecord,
    RacePayoutRecord,
    RaceReviewReport,
    RaceStrategyReport,
    RaceTelemetryRecord,
    ReviewLoopSummary,
    RunningStyle,
    ScoredHorse,
    TicketPortfolioSheet,
)

_MINIMAL_REQUIRED_COLUMNS = (
    "race_id",
    "horse_number",
    "horse_name",
    "odds",
)

_REQUIRED_COLUMNS = (
    "race_id",
    "race_name",
    "course",
    "track_condition",
    "horse_number",
    "horse_name",
    "jockey_name",
    "weight_carried",
    "odds",
    "last_3f_avg",
    "speed_index",
    "running_style",
)

_OPTIONAL_NUMERIC_COLUMNS = (
    "bracket_number",
    "horse_weight",
    "horse_weight_diff",
    "days_since_last_race",
    "surface_aptitude_index",
    "distance_aptitude_index",
    "jockey_win_rate",
    "trainer_win_rate",
    "closing_kick_index",
    "high_pace_aptitude",
    "slow_pace_aptitude",
    "corner_gain_index",
    "prev_outside_loss",
    "jockey_win_rate_delta",
    "distance_change_m",
    "prev_class_diff",
    "trainer_name",
    "sex_age",
    "sire_name",
    "bms_name",
    "prev_last3f_rank_pct",
    "recent3_top2_last3f_rate",
    "sire_cond_win_rate",
    "bms_cond_win_rate",
    "sire_closing_kick_avg",
)

# 日本語 CSV カラム名 -> 標準スキーマ名へのエイリアスマップ
_COLUMN_ALIASES: dict[str, str] = {
    "レースID": "race_id",
    "レース名": "race_name",
    "コース": "course",
    "馬場": "track_condition",
    "馬場状態": "track_condition",
    "枠": "bracket_number",
    "枠番": "bracket_number",
    "馬番": "horse_number",
    "馬名": "horse_name",
    "騎手": "jockey_name",
    "騎手名": "jockey_name",
    "斤量": "weight_carried",
    "負担重量": "weight_carried",
    "オッズ": "odds",
    "単勝オッズ": "odds",
    "単勝": "odds",
    "上がり3F": "last_3f_avg",
    "平均上がり3F": "last_3f_avg",
    "スピード指数": "speed_index",
    "指数": "speed_index",
    "脚質": "running_style",
    "メモ": "qualitative_note",
    "コメント": "qualitative_note",
    "備考": "qualitative_note",
    "着順": "finish_position",
    "確定着順": "finish_position",
    "馬体重": "horse_weight",
    "馬体重(増減)": "horse_weight",
    "増減": "horse_weight_diff",
    "場体重増減": "horse_weight_diff",
    "休養日数": "days_since_last_race",
    "間隔日数": "days_since_last_race",
    "馬場適性": "surface_aptitude_index",
    "距離適性": "distance_aptitude_index",
    "騎手勝率": "jockey_win_rate",
    "調教師勝率": "trainer_win_rate",
    "対レース上がり差": "closing_kick_index",
    "ハイペース適性": "high_pace_aptitude",
    "スロー適性": "slow_pace_aptitude",
    "位置押し上げ": "corner_gain_index",
    "前走外回しロス": "prev_outside_loss",
    "鞍上強化差": "jockey_win_rate_delta",
    "距離増減": "distance_change_m",
    "前走格差": "prev_class_diff",
    "調教師": "trainer_name",
    "調教師名": "trainer_name",
    "厩舎": "trainer_name",
    "性齢": "sex_age",
    "父": "sire_name",
    "種牡馬": "sire_name",
    "母父": "bms_name",
    "前走上がり順位率": "prev_last3f_rank_pct",
    "直近上がり2位内率": "recent3_top2_last3f_rate",
    "父条件勝率": "sire_cond_win_rate",
    "母父条件勝率": "bms_cond_win_rate",
    "父上がり優位": "sire_closing_kick_avg",
}

_RUNNING_STYLE_ALIASES: dict[str, str] = {
    "逃げ": "escape",
    "先行": "lead",
    "差し": "stalk",
    "追込": "closer",
    "追い込み": "closer",
}

_ALL_DB_COLUMNS = (
    "race_id",
    "race_name",
    "course",
    "track_condition",
    "horse_number",
    "horse_name",
    "jockey_name",
    "weight_carried",
    "odds",
    "last_3f_avg",
    "speed_index",
    "running_style",
    "qualitative_note",
    "finish_position",
    "bracket_number",
    "horse_weight",
    "horse_weight_diff",
    "days_since_last_race",
    "surface_aptitude_index",
    "distance_aptitude_index",
    "jockey_win_rate",
    "trainer_win_rate",
    "closing_kick_index",
    "high_pace_aptitude",
    "slow_pace_aptitude",
    "corner_gain_index",
    "prev_outside_loss",
    "jockey_win_rate_delta",
    "distance_change_m",
    "prev_class_diff",
    "trainer_name",
    "sex_age",
    "sire_name",
    "bms_name",
    "prev_last3f_rank_pct",
    "recent3_top2_last3f_rate",
    "sire_cond_win_rate",
    "bms_cond_win_rate",
    "sire_closing_kick_avg",
)

_HORSE_PREFIX_TAG_RE = re.compile(r"^(?:\[(?:外|地|父|市|抽|東|西)\]|\((?:外|地|父|市|抽)\))+")
_REPO_DIST_RE = re.compile(r"(\d{3,4})\s*m?")


def normalize_pedigree_horse_name(name: str) -> str:
    """血統マスタ突合用に馬名先頭の [外]/[地] 等と前後空白を除去する。"""
    cleaned = name.strip()
    cleaned = _HORSE_PREFIX_TAG_RE.sub("", cleaned).strip()
    return cleaned


def _course_surface_and_bucket(course: str) -> tuple[str, str]:
    """コース文字列から馬場区分 ('芝'/'ダ') と距離帯バケットを返す。"""
    surface = "芝" if "芝" in course else "ダ"
    m = _REPO_DIST_RE.search(course)
    dist_m = int(m.group(1)) if m else 1800
    if dist_m <= 1400:
        bucket = "sprint"
    elif dist_m <= 1700:
        bucket = "mile"
    elif dist_m <= 2100:
        bucket = "mid"
    else:
        bucket = "long"
    return surface, bucket


def normalize_column_name(raw_name: str) -> str:
    """CSV ヘッダー名をトリムし、日本語エイリアスがあれば標準カラム名へ変換する。"""
    cleaned = raw_name.strip()
    return _COLUMN_ALIASES.get(cleaned, cleaned)


def normalize_running_style(raw_value: str) -> str:
    """脚質の日本語表記または英語表記を標準 Enum 値へ正規化する。"""
    cleaned = raw_value.strip().lower()
    return _RUNNING_STYLE_ALIASES.get(raw_value.strip(), cleaned)


class RaceDataRepository:
    """CSV データの検証・正規化と DuckDB への蓄積・検索を担うリポジトリ。"""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = duckdb.connect(self._db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        """DuckDB 上の出走表・結果テーブルを初期化（既存テーブルへの自動カラム追加対応）する。"""
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS race_entries (
                race_id VARCHAR NOT NULL,
                race_name VARCHAR NOT NULL,
                course VARCHAR NOT NULL,
                track_condition VARCHAR NOT NULL,
                horse_number INTEGER NOT NULL,
                horse_name VARCHAR NOT NULL,
                jockey_name VARCHAR NOT NULL,
                weight_carried DOUBLE NOT NULL,
                odds DOUBLE NOT NULL,
                last_3f_avg DOUBLE NOT NULL,
                speed_index DOUBLE NOT NULL,
                running_style VARCHAR NOT NULL,
                qualitative_note VARCHAR NOT NULL,
                finish_position INTEGER,
                bracket_number INTEGER DEFAULT 0,
                horse_weight DOUBLE DEFAULT 470.0,
                horse_weight_diff DOUBLE DEFAULT 0.0,
                days_since_last_race INTEGER DEFAULT 35,
                surface_aptitude_index DOUBLE DEFAULT 0.0,
                distance_aptitude_index DOUBLE DEFAULT 0.0,
                jockey_win_rate DOUBLE DEFAULT 0.07,
                trainer_win_rate DOUBLE DEFAULT 0.07,
                closing_kick_index DOUBLE DEFAULT 0.0,
                high_pace_aptitude DOUBLE DEFAULT 0.0,
                slow_pace_aptitude DOUBLE DEFAULT 0.0,
                corner_gain_index DOUBLE DEFAULT 0.0,
                prev_outside_loss DOUBLE DEFAULT 0.0,
                jockey_win_rate_delta DOUBLE DEFAULT 0.0,
                distance_change_m DOUBLE DEFAULT 0.0,
                prev_class_diff DOUBLE DEFAULT 0.0,
                trainer_name VARCHAR DEFAULT '',
                sex_age VARCHAR DEFAULT '',
                sire_name VARCHAR DEFAULT '',
                bms_name VARCHAR DEFAULT '',
                prev_last3f_rank_pct DOUBLE DEFAULT 0.5,
                recent3_top2_last3f_rate DOUBLE DEFAULT 0.15,
                sire_cond_win_rate DOUBLE DEFAULT 0.07,
                bms_cond_win_rate DOUBLE DEFAULT 0.07,
                sire_closing_kick_avg DOUBLE DEFAULT 0.0,
                PRIMARY KEY (race_id, horse_number)
            )
            """
        )
        extra_cols = (
            ("bracket_number", "INTEGER DEFAULT 0"),
            ("horse_weight", "DOUBLE DEFAULT 470.0"),
            ("horse_weight_diff", "DOUBLE DEFAULT 0.0"),
            ("days_since_last_race", "INTEGER DEFAULT 35"),
            ("surface_aptitude_index", "DOUBLE DEFAULT 0.0"),
            ("distance_aptitude_index", "DOUBLE DEFAULT 0.0"),
            ("jockey_win_rate", "DOUBLE DEFAULT 0.07"),
            ("trainer_win_rate", "DOUBLE DEFAULT 0.07"),
            ("closing_kick_index", "DOUBLE DEFAULT 0.0"),
            ("high_pace_aptitude", "DOUBLE DEFAULT 0.0"),
            ("slow_pace_aptitude", "DOUBLE DEFAULT 0.0"),
            ("corner_gain_index", "DOUBLE DEFAULT 0.0"),
            ("prev_outside_loss", "DOUBLE DEFAULT 0.0"),
            ("jockey_win_rate_delta", "DOUBLE DEFAULT 0.0"),
            ("distance_change_m", "DOUBLE DEFAULT 0.0"),
            ("prev_class_diff", "DOUBLE DEFAULT 0.0"),
            ("trainer_name", "VARCHAR DEFAULT ''"),
            ("sex_age", "VARCHAR DEFAULT ''"),
            ("sire_name", "VARCHAR DEFAULT ''"),
            ("bms_name", "VARCHAR DEFAULT ''"),
            ("prev_last3f_rank_pct", "DOUBLE DEFAULT 0.5"),
            ("recent3_top2_last3f_rate", "DOUBLE DEFAULT 0.15"),
            ("sire_cond_win_rate", "DOUBLE DEFAULT 0.07"),
            ("bms_cond_win_rate", "DOUBLE DEFAULT 0.07"),
            ("sire_closing_kick_avg", "DOUBLE DEFAULT 0.0"),
        )
        for col_name, col_def in extra_cols:
            self._conn.execute(
                f"ALTER TABLE race_entries ADD COLUMN IF NOT EXISTS {col_name} {col_def}"
            )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS horse_pedigrees (
                horse_name VARCHAR PRIMARY KEY,
                sire_name VARCHAR NOT NULL,
                dam_name VARCHAR DEFAULT '',
                bms_name VARCHAR DEFAULT '',
                horse_id VARCHAR DEFAULT '',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS race_payouts (
                race_id VARCHAR NOT NULL,
                bet_type VARCHAR NOT NULL,
                combination VARCHAR NOT NULL,
                payout_yen INTEGER NOT NULL,
                popularity INTEGER,
                PRIMARY KEY (race_id, bet_type, combination)
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS race_telemetry (
                race_id VARCHAR NOT NULL,
                horse_number INTEGER NOT NULL,
                horse_name VARCHAR NOT NULL,
                realized_speed_fig DOUBLE NOT NULL,
                realized_last3f DOUBLE NOT NULL,
                realized_closing_kick DOUBLE DEFAULT 0.0,
                realized_corner_gain DOUBLE DEFAULT 0.0,
                realized_outside_loss DOUBLE DEFAULT 0.0,
                realized_style VARCHAR NOT NULL,
                race_pace_diff DOUBLE,
                race_class_code INTEGER DEFAULT 2,
                distance_m INTEGER DEFAULT 1800,
                realized_incident_note VARCHAR DEFAULT '',
                PRIMARY KEY (race_id, horse_number)
            )
            """
        )
        self._conn.execute(
            """
            ALTER TABLE race_telemetry
            ADD COLUMN IF NOT EXISTS realized_incident_note VARCHAR DEFAULT ''
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS crawl_checkpoints (
                site_race_id VARCHAR PRIMARY KEY,
                norm_race_id VARCHAR NOT NULL,
                kaisai_date VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                error_message VARCHAR DEFAULT '',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS race_market_odds (
                race_id VARCHAR NOT NULL,
                bet_type VARCHAR NOT NULL,
                combination VARCHAR NOT NULL,
                odds DOUBLE NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (race_id, bet_type, combination)
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS market_odds_snapshots (
                race_id VARCHAR NOT NULL,
                captured_at VARCHAR NOT NULL,
                official_odds_datetime VARCHAR DEFAULT '',
                bet_type VARCHAR NOT NULL,
                combination VARCHAR NOT NULL,
                odds DOUBLE NOT NULL,
                PRIMARY KEY (race_id, captured_at, bet_type, combination)
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bet_ledger (
                race_id VARCHAR NOT NULL,
                race_name VARCHAR NOT NULL,
                score_mode VARCHAR NOT NULL,
                portfolio_mode VARCHAR NOT NULL,
                bet_type VARCHAR NOT NULL,
                combination VARCHAR NOT NULL,
                stake_yen INTEGER NOT NULL,
                odds_at_bet DOUBLE NOT NULL,
                odds_source VARCHAR DEFAULT 'estimated',
                estimated_ev DOUBLE DEFAULT 1.0,
                status VARCHAR DEFAULT 'pending',
                payout_yen INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (race_id, score_mode, portfolio_mode, bet_type, combination)
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_snapshots (
                race_id VARCHAR PRIMARY KEY,
                race_name VARCHAR NOT NULL,
                course VARCHAR NOT NULL,
                track_condition VARCHAR NOT NULL,
                score_mode VARCHAR NOT NULL,
                should_invest BOOLEAN NOT NULL,
                pace_scenario VARCHAR NOT NULL,
                top_pick_horse_number INTEGER NOT NULL,
                top_pick_horse_name VARCHAR NOT NULL,
                scored_horses_json VARCHAR NOT NULL,
                strategy_json VARCHAR DEFAULT '',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS race_reviews (
                race_id VARCHAR PRIMARY KEY,
                race_name VARCHAR NOT NULL,
                course VARCHAR NOT NULL,
                venue_name VARCHAR NOT NULL,
                surface VARCHAR NOT NULL,
                distance_bucket VARCHAR NOT NULL,
                track_condition VARCHAR NOT NULL,
                review_mode VARCHAR NOT NULL,
                has_pre_snapshot BOOLEAN NOT NULL,
                has_ledger_bets BOOLEAN NOT NULL,
                predicted_pace VARCHAR NOT NULL,
                realized_pace VARCHAR NOT NULL,
                realized_pace_diff DOUBLE,
                track_bias_label VARCHAR NOT NULL,
                top_pick_horse_number INTEGER,
                top_pick_finish_position INTEGER,
                winner_horse_number INTEGER,
                winner_horse_name VARCHAR DEFAULT '',
                winner_pure_rank INTEGER,
                winner_market_rank INTEGER,
                brier_score DOUBLE,
                ledger_staked_yen INTEGER DEFAULT 0,
                ledger_payout_yen INTEGER DEFAULT 0,
                failure_category VARCHAR NOT NULL,
                executive_summary VARCHAR NOT NULL,
                pace_and_bias_diagnosis VARCHAR NOT NULL,
                course_lesson VARCHAR NOT NULL,
                used_model VARCHAR DEFAULT '',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS horse_review_signals (
                source_race_id VARCHAR NOT NULL,
                source_race_name VARCHAR NOT NULL,
                source_course VARCHAR NOT NULL,
                horse_number INTEGER NOT NULL,
                horse_name VARCHAR NOT NULL,
                finish_position INTEGER NOT NULL,
                signal_type VARCHAR NOT NULL,
                severity DOUBLE NOT NULL,
                logit_adjustment DOUBLE NOT NULL,
                tags_json VARCHAR NOT NULL,
                reason VARCHAR NOT NULL,
                source VARCHAR NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (source_race_id, horse_number)
            )
            """
        )

    def ingest_csv(self, csv_path: Path, allow_minimal: bool = False) -> int:
        """英語・日本語ヘッダーの CSV を Pydantic で検証し、DuckDB に冪等登録する。

        allow_minimal=True 指定時は race_id・馬番・馬名・オッズのみの最小出馬表 CSV を受け付け、
        欠損している過去走特徴量カラムには Feature Store 補完前の初期値を自動設定する。
        """
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp)
            raw_fields = reader.fieldnames or []
            header_map = {raw: normalize_column_name(raw) for raw in raw_fields}
            canonical_fields = set(header_map.values())

            req_cols = _MINIMAL_REQUIRED_COLUMNS if allow_minimal else _REQUIRED_COLUMNS
            missing = [col for col in req_cols if col not in canonical_fields]
            if missing:
                missing_str = ", ".join(missing)
                raise ValueError(f"CSV に必須カラムが不足しています: {missing_str}")

            validated_entries: list[HorseEntry] = []
            for raw_row in reader:
                mapped: dict[str, object] = {}
                for raw_col, canonical_col in header_map.items():
                    val = (raw_row.get(raw_col) or "").strip()
                    if canonical_col in _OPTIONAL_NUMERIC_COLUMNS and val == "":
                        continue
                    mapped[canonical_col] = val

                if allow_minimal:
                    if not str(mapped.get("race_name", "")).strip():
                        mapped["race_name"] = "取得レース"
                    if not str(mapped.get("course", "")).strip():
                        mapped["course"] = "芝2000m"
                    if not str(mapped.get("track_condition", "")).strip():
                        mapped["track_condition"] = "良"
                    if not str(mapped.get("jockey_name", "")).strip():
                        mapped["jockey_name"] = "未定"
                    if not str(mapped.get("weight_carried", "")).strip():
                        mapped["weight_carried"] = 57.0
                    if not str(mapped.get("last_3f_avg", "")).strip():
                        mapped["last_3f_avg"] = 35.5
                    if not str(mapped.get("speed_index", "")).strip():
                        mapped["speed_index"] = 88.0
                    if not str(mapped.get("running_style", "")).strip():
                        mapped["running_style"] = "stalk"

                mapped.setdefault("qualitative_note", "")
                mapped["running_style"] = normalize_running_style(
                    str(mapped.get("running_style", ""))
                )

                raw_pos = str(mapped.get("finish_position", "")).strip()
                mapped["finish_position"] = int(raw_pos) if raw_pos.isdigit() else None

                validated_entries.append(HorseEntry.model_validate(mapped))

        if not validated_entries:
            return 0
        return self.ingest_entries(validated_entries)

    def ingest_entries(self, entries: list[HorseEntry]) -> int:
        """検証済み HorseEntry リストを DuckDB にレース単位で冪等保存する。"""
        if not entries:
            return 0

        race_ids = sorted({entry.race_id for entry in entries})
        params = [
            (
                e.race_id,
                e.race_name,
                e.course,
                e.track_condition,
                e.horse_number,
                e.horse_name,
                e.jockey_name,
                e.weight_carried,
                e.odds,
                e.last_3f_avg,
                e.speed_index,
                e.running_style.value,
                e.qualitative_note,
                e.finish_position,
                e.bracket_number,
                e.horse_weight,
                e.horse_weight_diff,
                e.days_since_last_race,
                e.surface_aptitude_index,
                e.distance_aptitude_index,
                e.jockey_win_rate,
                e.trainer_win_rate,
                e.closing_kick_index,
                e.high_pace_aptitude,
                e.slow_pace_aptitude,
                e.corner_gain_index,
                e.prev_outside_loss,
                e.jockey_win_rate_delta,
                e.distance_change_m,
                e.prev_class_diff,
                e.trainer_name,
                e.sex_age,
                e.sire_name,
                e.bms_name,
                e.prev_last3f_rank_pct,
                e.recent3_top2_last3f_rate,
                e.sire_cond_win_rate,
                e.bms_cond_win_rate,
                e.sire_closing_kick_avg,
            )
            for e in entries
        ]
        placeholders = ", ".join(["?"] * len(_ALL_DB_COLUMNS))
        col_list = ", ".join(_ALL_DB_COLUMNS)
        with self._lock:
            cur = self._conn.cursor()
            try:
                for rid in race_ids:
                    cur.execute("DELETE FROM race_entries WHERE race_id = ?", [rid])
                cur.executemany(
                    f"INSERT INTO race_entries ({col_list}) VALUES ({placeholders})",  # noqa: S608
                    params,
                )
            finally:
                cur.close()
        return len(entries)

    def get_race_entries(self, race_id: str) -> list[HorseEntry]:
        """指定レースIDの出走馬一覧を馬番昇順で取得する（スレッドセーフ）。"""
        col_list = ", ".join(_ALL_DB_COLUMNS)
        with self._lock:
            cur = self._conn.cursor()
            try:
                rel = cur.execute(
                    f"""
                    SELECT {col_list}
                    FROM race_entries
                    WHERE race_id = ?
                    ORDER BY horse_number ASC
                    """,  # noqa: S608
                    [race_id],
                )
                columns = [desc[0] for desc in rel.description]
                rows = rel.fetchall()
            finally:
                cur.close()
        return [HorseEntry.model_validate(dict(zip(columns, row, strict=True))) for row in rows]

    @staticmethod
    def _fast_row_to_entry(row: tuple[Any, ...]) -> HorseEntry:
        """検証済み DuckDB 行タプル (_ALL_DB_COLUMNS 順) から高速に HorseEntry を復元する。"""
        return HorseEntry.model_construct(
            race_id=str(row[0]),
            race_name=str(row[1]),
            course=str(row[2]),
            track_condition=str(row[3]),
            horse_number=int(row[4]),
            horse_name=str(row[5]),
            jockey_name=str(row[6]),
            weight_carried=float(row[7]),
            odds=float(row[8]),
            last_3f_avg=float(row[9]),
            speed_index=float(row[10]),
            running_style=RunningStyle(str(row[11])),
            qualitative_note=str(row[12] or ""),
            finish_position=int(row[13]) if row[13] is not None else None,
            bracket_number=int(row[14] or 0),
            horse_weight=float(row[15] or 470.0),
            horse_weight_diff=float(row[16] or 0.0),
            days_since_last_race=int(row[17] if row[17] is not None else 35),
            surface_aptitude_index=float(row[18] or 0.0),
            distance_aptitude_index=float(row[19] or 0.0),
            jockey_win_rate=float(row[20] if row[20] is not None else 0.07),
            trainer_win_rate=float(row[21] if row[21] is not None else 0.07),
            closing_kick_index=float(row[22] or 0.0),
            high_pace_aptitude=float(row[23] or 0.0),
            slow_pace_aptitude=float(row[24] or 0.0),
            corner_gain_index=float(row[25] or 0.0),
            prev_outside_loss=float(row[26] or 0.0),
            jockey_win_rate_delta=float(row[27] or 0.0),
            distance_change_m=float(row[28] or 0.0),
            prev_class_diff=float(row[29] or 0.0),
            trainer_name=str(row[30] or "") if len(row) > 30 else "",
            sex_age=str(row[31] or "") if len(row) > 31 else "",
            sire_name=str(row[32] or "") if len(row) > 32 else "",
            bms_name=str(row[33] or "") if len(row) > 33 else "",
            prev_last3f_rank_pct=float(row[34] if row[34] is not None else 0.5)
            if len(row) > 34
            else 0.5,
            recent3_top2_last3f_rate=float(row[35] if row[35] is not None else 0.15)
            if len(row) > 35
            else 0.15,
            sire_cond_win_rate=float(row[36] if row[36] is not None else 0.07)
            if len(row) > 36
            else 0.07,
            bms_cond_win_rate=float(row[37] if row[37] is not None else 0.07)
            if len(row) > 37
            else 0.07,
            sire_closing_kick_avg=float(row[38] if row[38] is not None else 0.0)
            if len(row) > 38
            else 0.0,
        )

    def get_completed_races(self) -> dict[str, list[HorseEntry]]:
        """確定着順を持つ過去レース群を race_id 昇順で高速取得する（スレッドセーフ）。"""
        col_list = ", ".join(_ALL_DB_COLUMNS)
        with self._lock:
            cur = self._conn.cursor()
            try:
                raw_rows = cur.execute(
                    f"""
                    SELECT {col_list}
                    FROM race_entries
                    WHERE finish_position IS NOT NULL
                    ORDER BY race_id ASC, horse_number ASC
                    """  # noqa: S608
                ).fetchall()
            finally:
                cur.close()
        grouped: dict[str, list[HorseEntry]] = defaultdict(list)
        for row in raw_rows:
            entry = RaceDataRepository._fast_row_to_entry(row)
            grouped[entry.race_id].append(entry)
        return dict(grouped)

    def list_races(self, limit: int = 300) -> list[dict[str, object]]:
        """DB に格納されている直近レースの概要一覧を返す（スレッドセーフ）。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                rel = cur.execute(
                    """
                    SELECT
                        race_id,
                        ANY_VALUE(race_name) AS race_name,
                        ANY_VALUE(course) AS course,
                        ANY_VALUE(track_condition) AS track_condition,
                        COUNT(*) AS head_count
                    FROM race_entries
                    GROUP BY race_id
                    ORDER BY race_id DESC
                    LIMIT ?
                    """,
                    [limit],
                )
                cols = [desc[0] for desc in rel.description]
                raw_rows = rel.fetchall()
            finally:
                cur.close()
        return [dict(zip(cols, row, strict=True)) for row in raw_rows]

    def list_race_ids_since(self, since_race_id: str = "") -> list[str]:
        """指定 race_id プレフィックス以降の全登録レースIDを時系列昇順で返す（スレッドセーフ）。"""
        prefix = since_race_id.strip()
        with self._lock:
            cur = self._conn.cursor()
            try:
                if prefix:
                    rows = cur.execute(
                        """
                        SELECT DISTINCT race_id
                        FROM race_entries
                        WHERE race_id >= ?
                        ORDER BY race_id ASC
                        """,
                        [prefix],
                    ).fetchall()
                else:
                    rows = cur.execute(
                        """
                        SELECT DISTINCT race_id
                        FROM race_entries
                        ORDER BY race_id ASC
                        """
                    ).fetchall()
            finally:
                cur.close()
        return [str(r[0]) for r in rows]

    def ingest_bulk_normalized_csv(self, csv_path: Path) -> int:
        """正規化済み標準ヘッダー CSV を DuckDB ネイティブローダーで高速一括取込する。"""
        col_list = ", ".join(_ALL_DB_COLUMNS)
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    CREATE TEMP TABLE tmp_raw_csv AS
                    SELECT * FROM read_csv_auto(?, header=true, all_varchar=true)
                    """,
                    [str(csv_path)],
                )
                desc_rows = cur.execute("DESCRIBE tmp_raw_csv").fetchall()
                present_cols = {str(r[0]) for r in desc_rows}

                def _opt_expr(col_name: str, sql_type: str, default_lit: str) -> str:
                    if col_name in present_cols:
                        return f"COALESCE(TRY_CAST({col_name} AS {sql_type}), {default_lit})"
                    return f"CAST({default_lit} AS {sql_type})"

                b_expr = _opt_expr("bracket_number", "INTEGER", "0")
                hw_expr = _opt_expr("horse_weight", "DOUBLE", "470.0")
                hwd_expr = _opt_expr("horse_weight_diff", "DOUBLE", "0.0")
                days_expr = _opt_expr("days_since_last_race", "INTEGER", "35")
                surf_expr = _opt_expr("surface_aptitude_index", "DOUBLE", "0.0")
                dist_expr = _opt_expr("distance_aptitude_index", "DOUBLE", "0.0")
                jwr_expr = _opt_expr("jockey_win_rate", "DOUBLE", "0.07")
                twr_expr = _opt_expr("trainer_win_rate", "DOUBLE", "0.07")
                ck_expr = _opt_expr("closing_kick_index", "DOUBLE", "0.0")
                hpa_expr = _opt_expr("high_pace_aptitude", "DOUBLE", "0.0")
                spa_expr = _opt_expr("slow_pace_aptitude", "DOUBLE", "0.0")
                cg_expr = _opt_expr("corner_gain_index", "DOUBLE", "0.0")
                pol_expr = _opt_expr("prev_outside_loss", "DOUBLE", "0.0")
                jwrd_expr = _opt_expr("jockey_win_rate_delta", "DOUBLE", "0.0")
                dcm_expr = _opt_expr("distance_change_m", "DOUBLE", "0.0")
                pcd_expr = _opt_expr("prev_class_diff", "DOUBLE", "0.0")
                trn_expr = (
                    "COALESCE(CAST(trainer_name AS VARCHAR), '')"
                    if "trainer_name" in present_cols
                    else "CAST('' AS VARCHAR)"
                )
                sa_expr = (
                    "COALESCE(CAST(sex_age AS VARCHAR), '')"
                    if "sex_age" in present_cols
                    else "CAST('' AS VARCHAR)"
                )
                sire_expr = (
                    "COALESCE(CAST(sire_name AS VARCHAR), '')"
                    if "sire_name" in present_cols
                    else "CAST('' AS VARCHAR)"
                )
                bms_expr = (
                    "COALESCE(CAST(bms_name AS VARCHAR), '')"
                    if "bms_name" in present_cols
                    else "CAST('' AS VARCHAR)"
                )
                p3f_expr = _opt_expr("prev_last3f_rank_pct", "DOUBLE", "0.5")
                r3t2_expr = _opt_expr("recent3_top2_last3f_rate", "DOUBLE", "0.15")
                scwr_expr = _opt_expr("sire_cond_win_rate", "DOUBLE", "0.07")
                bcwr_expr = _opt_expr("bms_cond_win_rate", "DOUBLE", "0.07")
                scka_expr = _opt_expr("sire_closing_kick_avg", "DOUBLE", "0.0")

                cur.execute(
                    f"""
                    CREATE TEMP TABLE tmp_bulk AS
                    SELECT
                        CAST(race_id AS VARCHAR) AS race_id,
                        CAST(race_name AS VARCHAR) AS race_name,
                        CAST(course AS VARCHAR) AS course,
                        CAST(track_condition AS VARCHAR) AS track_condition,
                        CAST(horse_number AS INTEGER) AS horse_number,
                        CAST(horse_name AS VARCHAR) AS horse_name,
                        CAST(jockey_name AS VARCHAR) AS jockey_name,
                        CAST(weight_carried AS DOUBLE) AS weight_carried,
                        CAST(odds AS DOUBLE) AS odds,
                        CAST(last_3f_avg AS DOUBLE) AS last_3f_avg,
                        CAST(speed_index AS DOUBLE) AS speed_index,
                        CAST(running_style AS VARCHAR) AS running_style,
                        COALESCE(CAST(qualitative_note AS VARCHAR), '') AS qualitative_note,
                        TRY_CAST(finish_position AS INTEGER) AS finish_position,
                        {b_expr} AS bracket_number,
                        {hw_expr} AS horse_weight,
                        {hwd_expr} AS horse_weight_diff,
                        {days_expr} AS days_since_last_race,
                        {surf_expr} AS surface_aptitude_index,
                        {dist_expr} AS distance_aptitude_index,
                        {jwr_expr} AS jockey_win_rate,
                        {twr_expr} AS trainer_win_rate,
                        {ck_expr} AS closing_kick_index,
                        {hpa_expr} AS high_pace_aptitude,
                        {spa_expr} AS slow_pace_aptitude,
                        {cg_expr} AS corner_gain_index,
                        {pol_expr} AS prev_outside_loss,
                        {jwrd_expr} AS jockey_win_rate_delta,
                        {dcm_expr} AS distance_change_m,
                        {pcd_expr} AS prev_class_diff,
                        {trn_expr} AS trainer_name,
                        {sa_expr} AS sex_age,
                        {sire_expr} AS sire_name,
                        {bms_expr} AS bms_name,
                        {p3f_expr} AS prev_last3f_rank_pct,
                        {r3t2_expr} AS recent3_top2_last3f_rate,
                        {scwr_expr} AS sire_cond_win_rate,
                        {bcwr_expr} AS bms_cond_win_rate,
                        {scka_expr} AS sire_closing_kick_avg
                    FROM tmp_raw_csv
                    """  # noqa: S608
                )
                cur.execute(
                    """
                    DELETE FROM race_entries
                    WHERE race_id IN (SELECT DISTINCT race_id FROM tmp_bulk)
                    """
                )
                cur.execute(
                    f"INSERT INTO race_entries ({col_list}) SELECT {col_list} FROM tmp_bulk"  # noqa: S608
                )
                row = cur.execute("SELECT COUNT(*) FROM tmp_bulk").fetchone()
                count = int(row[0]) if row else 0
                cur.execute("DROP TABLE tmp_bulk")
                cur.execute("DROP TABLE tmp_raw_csv")
            finally:
                cur.close()
        return count

    def ingest_payouts(self, payouts: list[RacePayoutRecord]) -> int:
        """検証済み確定払戻リストを DuckDB にレース単位で冪等保存する（スレッドセーフ）。"""
        if not payouts:
            return 0

        race_ids = sorted({p.race_id for p in payouts})
        deduped: dict[tuple[str, str, str], RacePayoutRecord] = {}
        for p in payouts:
            deduped[(p.race_id, p.bet_type, p.combination)] = p

        params = [
            (p.race_id, p.bet_type, p.combination, p.payout_yen, p.popularity)
            for p in deduped.values()
        ]
        with self._lock:
            cur = self._conn.cursor()
            try:
                for rid in race_ids:
                    cur.execute("DELETE FROM race_payouts WHERE race_id = ?", [rid])
                cur.executemany(
                    """
                    INSERT INTO race_payouts
                        (race_id, bet_type, combination, payout_yen, popularity)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    params,
                )
            finally:
                cur.close()
        return len(params)

    def ingest_bulk_payouts_csv(self, csv_path: Path) -> int:
        """正規化済み確定払戻 CSV を DuckDB ネイティブローダーで高速一括取込する。"""
        if not csv_path.exists():
            return 0
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    CREATE TEMP TABLE tmp_payouts AS
                    SELECT
                        CAST(race_id AS VARCHAR) AS race_id,
                        CAST(bet_type AS VARCHAR) AS bet_type,
                        CAST(combination AS VARCHAR) AS combination,
                        CAST(payout_yen AS INTEGER) AS payout_yen,
                        TRY_CAST(popularity AS INTEGER) AS popularity
                    FROM read_csv_auto(?, header=true, all_varchar=true)
                    WHERE TRY_CAST(payout_yen AS INTEGER) >= 100
                    QUALIFY ROW_NUMBER() OVER (
                        PARTITION BY race_id, bet_type, combination
                        ORDER BY TRY_CAST(payout_yen AS INTEGER) DESC
                    ) = 1
                    """,
                    [str(csv_path)],
                )
                cur.execute(
                    """
                    DELETE FROM race_payouts
                    WHERE race_id IN (SELECT DISTINCT race_id FROM tmp_payouts)
                    """
                )
                cur.execute(
                    """
                    INSERT INTO race_payouts
                        (race_id, bet_type, combination, payout_yen, popularity)
                    SELECT race_id, bet_type, combination, payout_yen, popularity
                    FROM tmp_payouts
                    """
                )
                row = cur.execute("SELECT COUNT(*) FROM tmp_payouts").fetchone()
                count = int(row[0]) if row else 0
                cur.execute("DROP TABLE tmp_payouts")
            finally:
                cur.close()
        return count

    def get_race_payouts(self, race_id: str) -> list[RacePayoutRecord]:
        """指定レースの確定払戻金一覧を取得する（スレッドセーフ）。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    """
                    SELECT race_id, bet_type, combination, payout_yen, popularity
                    FROM race_payouts
                    WHERE race_id = ?
                    ORDER BY bet_type ASC, combination ASC
                    """,
                    [race_id],
                ).fetchall()
            finally:
                cur.close()
        return [
            RacePayoutRecord(
                race_id=str(r[0]),
                bet_type=str(r[1]),
                combination=str(r[2]),
                payout_yen=int(r[3]),
                popularity=int(r[4]) if r[4] is not None else None,
            )
            for r in rows
        ]

    def get_payout_lookup(
        self,
        race_ids: Iterable[str] | None = None,
    ) -> dict[str, dict[tuple[str, str], int]]:
        """バックテスト高速精算用の {race_id: {(bet_type, combination): payout_yen}} 辞書を返す。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    """
                    SELECT race_id, bet_type, combination, payout_yen
                    FROM race_payouts
                    """
                ).fetchall()
            finally:
                cur.close()

        allowed = set(race_ids) if race_ids is not None else None
        lookup: dict[str, dict[tuple[str, str], int]] = defaultdict(dict)
        for rid, btype, combo, yen in rows:
            rid_str = str(rid)
            if allowed is not None and rid_str not in allowed:
                continue
            lookup[rid_str][(str(btype), str(combo))] = int(yen)
        return dict(lookup)

    def fetch_prior_horse_history(
        self,
        horse_names: list[str],
        before_race_id: str,
        max_starts_per_horse: int = 8,
    ) -> dict[str, list[dict[str, object]]]:
        """指定 race_id より前の確定過去走履歴を馬名ごとに直近順で一括取得する（ゼロリーク）。"""
        clean_names = sorted({n.strip() for n in horse_names if n.strip()})
        if not clean_names:
            return {}

        placeholders = ", ".join(["?"] * len(clean_names))
        query_params: list[object] = [
            before_race_id,
            *clean_names,
            before_race_id,
            *clean_names,
            max_starts_per_horse,
        ]
        with self._lock:
            cur = self._conn.cursor()
            try:
                rel = cur.execute(
                    f"""
                    WITH target_races AS (
                        SELECT DISTINCT race_id
                        FROM race_entries
                        WHERE race_id < ?
                          AND finish_position IS NOT NULL
                          AND horse_name IN ({placeholders})
                    ),
                    race_sizes AS (
                        SELECT re.race_id, COUNT(*) AS head_count
                        FROM race_entries re
                        INNER JOIN target_races tr ON re.race_id = tr.race_id
                        WHERE re.finish_position IS NOT NULL
                        GROUP BY re.race_id
                    ),
                    race_3f_ranks AS (
                        SELECT
                            re.race_id,
                            re.horse_number,
                            CASE
                                WHEN rt.realized_last3f IS NOT NULL
                                THEN RANK() OVER (
                                    PARTITION BY re.race_id
                                    ORDER BY COALESCE(rt.realized_last3f, 999.0) ASC
                                )
                                ELSE NULL
                            END AS realized_last3f_rank
                        FROM race_entries re
                        INNER JOIN target_races tr ON re.race_id = tr.race_id
                        LEFT JOIN race_telemetry rt
                            ON re.race_id = rt.race_id AND re.horse_number = rt.horse_number
                        WHERE re.finish_position IS NOT NULL
                    ),
                    ranked AS (
                        SELECT
                            re.horse_name,
                            re.race_id,
                            re.course,
                            re.jockey_name,
                            re.speed_index,
                            re.last_3f_avg,
                            re.running_style,
                            re.finish_position,
                            re.horse_weight,
                            re.surface_aptitude_index,
                            re.distance_aptitude_index,
                            re.closing_kick_index,
                            re.high_pace_aptitude,
                            re.slow_pace_aptitude,
                            re.corner_gain_index,
                            re.prev_outside_loss,
                            rt.realized_speed_fig,
                            rt.realized_last3f,
                            r3f.realized_last3f_rank,
                            rt.realized_closing_kick,
                            rt.realized_corner_gain,
                            rt.realized_outside_loss,
                            rt.realized_style,
                            rt.race_pace_diff,
                            rt.race_class_code,
                            rt.distance_m,
                            rs.head_count,
                            ROW_NUMBER() OVER (
                                PARTITION BY re.horse_name
                                ORDER BY re.race_id DESC
                            ) AS rn
                        FROM race_entries re
                        INNER JOIN race_sizes rs ON re.race_id = rs.race_id
                        LEFT JOIN race_3f_ranks r3f
                            ON re.race_id = r3f.race_id AND re.horse_number = r3f.horse_number
                        LEFT JOIN race_telemetry rt
                            ON re.race_id = rt.race_id AND re.horse_number = rt.horse_number
                        WHERE re.race_id < ?
                          AND re.finish_position IS NOT NULL
                          AND re.horse_name IN ({placeholders})
                    )
                    SELECT *
                    FROM ranked
                    WHERE rn <= ?
                    ORDER BY horse_name ASC, race_id DESC
                    """,  # noqa: S608
                    query_params,
                )
                cols = [d[0] for d in rel.description]
                raw_rows = rel.fetchall()
            finally:
                cur.close()

        grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in raw_rows:
            rec = dict(zip(cols, row, strict=True))
            grouped[str(rec["horse_name"])].append(rec)
        return dict(grouped)

    def fetch_prior_jockey_stats(
        self,
        jockey_names: list[str],
        before_race_id: str,
        max_rides: int = 300,
    ) -> dict[str, tuple[int, int]]:
        """指定 race_id より前の騎手ごとの直近騎乗数と勝利数 (rides, wins) を一括取得する。"""
        clean_names = sorted({n.strip() for n in jockey_names if n.strip() and n.strip() != "未定"})
        if not clean_names:
            return {}

        placeholders = ", ".join(["?"] * len(clean_names))
        params: list[object] = [before_race_id, *clean_names, max_rides]
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    f"""
                    WITH ranked_rides AS (
                        SELECT
                            jockey_name,
                            finish_position,
                            ROW_NUMBER() OVER (
                                PARTITION BY jockey_name
                                ORDER BY race_id DESC, horse_number ASC
                            ) AS rn
                        FROM race_entries
                        WHERE race_id < ?
                          AND finish_position IS NOT NULL
                          AND jockey_name IN ({placeholders})
                    )
                    SELECT
                        jockey_name,
                        COUNT(*) AS rides,
                        SUM(CASE WHEN finish_position = 1 THEN 1 ELSE 0 END) AS wins
                    FROM ranked_rides
                    WHERE rn <= ?
                    GROUP BY jockey_name
                    """,  # noqa: S608
                    params,
                ).fetchall()
            finally:
                cur.close()

        result_map = {str(r[0]): (int(r[1]), int(r[2])) for r in rows}
        missing = [n for n in clean_names if n not in result_map]
        if not missing:
            return result_map

        # 当日出馬表の略称騎手名（例: '川田'->'川田将雅', '▲吉村'->'吉村誠之助',
        # 'Ｍデムーロ'/'ルメール'->'Ｍ．デムーロ'/'Ｃ．ルメール'）を過去履歴へ解決
        with self._lock:
            cur = self._conn.cursor()
            try:
                for raw_q in missing:
                    stem = re.sub(r"^[▲△☆◇★\s]+", "", raw_q)
                    stem = re.sub(r"[．.・\s]+", "", stem)
                    if len(stem) < 2:
                        continue
                    norm_expr = (
                        "REPLACE(REPLACE(REPLACE(jockey_name, '．', ''), '.', ''), '・', '')"
                    )
                    if len(stem) >= 3:
                        cand_row = cur.execute(
                            f"""
                            SELECT jockey_name
                            FROM race_entries
                            WHERE race_id < ?
                              AND finish_position IS NOT NULL
                              AND ({norm_expr} LIKE ? OR {norm_expr} LIKE ?)
                            GROUP BY jockey_name
                            ORDER BY MAX(race_id) DESC, COUNT(*) DESC
                            LIMIT 1
                            """,  # noqa: S608
                            [before_race_id, f"{stem}%", f"%{stem}"],
                        ).fetchone()
                    else:
                        cand_row = cur.execute(
                            f"""
                            SELECT jockey_name
                            FROM race_entries
                            WHERE race_id < ?
                              AND finish_position IS NOT NULL
                              AND {norm_expr} LIKE ?
                            GROUP BY jockey_name
                            ORDER BY MAX(race_id) DESC, COUNT(*) DESC
                            LIMIT 1
                            """,  # noqa: S608
                            [before_race_id, f"{stem}%"],
                        ).fetchone()
                    if cand_row is None:
                        continue
                    resolved_name = str(cand_row[0])
                    stat_row = cur.execute(
                        """
                        WITH ranked_one AS (
                            SELECT
                                finish_position,
                                ROW_NUMBER() OVER (
                                    ORDER BY race_id DESC, horse_number ASC
                                ) AS rn
                            FROM race_entries
                            WHERE race_id < ?
                              AND finish_position IS NOT NULL
                              AND jockey_name = ?
                        )
                        SELECT
                            COUNT(*) AS rides,
                            COALESCE(SUM(CASE WHEN finish_position = 1 THEN 1 ELSE 0 END), 0)
                        FROM ranked_one
                        WHERE rn <= ?
                        """,
                        [before_race_id, resolved_name, max_rides],
                    ).fetchone()
                    if stat_row is not None and int(stat_row[0]) > 0:
                        result_map[raw_q] = (int(stat_row[0]), int(stat_row[1]))
            finally:
                cur.close()

        return result_map

    def fetch_prior_trainer_stats(
        self,
        trainer_names: list[str],
        before_race_id: str,
        max_starts: int = 400,
    ) -> dict[str, tuple[int, int]]:
        """指定 race_id より前の調教師ごとの直近出走数と勝利数 (starts, wins) を一括取得する。"""
        clean_names = sorted(
            {n.strip() for n in trainer_names if n.strip() and n.strip() not in ("未定", "不明")}
        )
        if not clean_names:
            return {}

        placeholders = ", ".join(["?"] * len(clean_names))
        params: list[object] = [before_race_id, *clean_names, max_starts]
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    f"""
                    WITH ranked_starts AS (
                        SELECT
                            trainer_name,
                            finish_position,
                            ROW_NUMBER() OVER (
                                PARTITION BY trainer_name
                                ORDER BY race_id DESC, horse_number ASC
                            ) AS rn
                        FROM race_entries
                        WHERE race_id < ?
                          AND finish_position IS NOT NULL
                          AND trainer_name != ''
                          AND trainer_name IN ({placeholders})
                    )
                    SELECT
                        trainer_name,
                        COUNT(*) AS starts,
                        SUM(CASE WHEN finish_position = 1 THEN 1 ELSE 0 END) AS wins
                    FROM ranked_starts
                    WHERE rn <= ?
                    GROUP BY trainer_name
                    """,  # noqa: S608
                    params,
                ).fetchall()
            finally:
                cur.close()

        result_map = {str(r[0]): (int(r[1]), int(r[2])) for r in rows}
        missing = [n for n in clean_names if n not in result_map]
        if not missing:
            return result_map

        with self._lock:
            cur = self._conn.cursor()
            try:
                for raw_t in missing:
                    stem = re.sub(r"^(?:\[?[東西地外]\]?|美浦|栗東|地方|海外)[\s・]*", "", raw_t)
                    stem = re.sub(r"[．.・\s]+", "", stem)
                    if len(stem) < 2:
                        continue
                    norm_expr = (
                        "REPLACE(REPLACE(REPLACE(trainer_name, '．', ''), '.', ''), '・', '')"
                    )
                    cand_row = cur.execute(
                        f"""
                        SELECT trainer_name
                        FROM race_entries
                        WHERE race_id < ?
                          AND finish_position IS NOT NULL
                          AND trainer_name != ''
                          AND {norm_expr} LIKE ?
                        GROUP BY trainer_name
                        ORDER BY MAX(race_id) DESC, COUNT(*) DESC
                        LIMIT 1
                        """,  # noqa: S608
                        [before_race_id, f"{stem}%"],
                    ).fetchone()
                    if cand_row is None:
                        continue
                    resolved_t = str(cand_row[0])
                    stat_row = cur.execute(
                        """
                        WITH ranked_t AS (
                            SELECT
                                finish_position,
                                ROW_NUMBER() OVER (
                                    ORDER BY race_id DESC, horse_number ASC
                                ) AS rn
                            FROM race_entries
                            WHERE race_id < ?
                              AND finish_position IS NOT NULL
                              AND trainer_name = ?
                        )
                        SELECT
                            COUNT(*) AS starts,
                            COALESCE(SUM(CASE WHEN finish_position = 1 THEN 1 ELSE 0 END), 0)
                        FROM ranked_t
                        WHERE rn <= ?
                        """,
                        [before_race_id, resolved_t, max_starts],
                    ).fetchone()
                    if stat_row is not None and int(stat_row[0]) > 0:
                        result_map[raw_t] = (int(stat_row[0]), int(stat_row[1]))
            finally:
                cur.close()

        return result_map

    def ingest_telemetry(self, records: list[RaceTelemetryRecord]) -> int:
        """確定レースの実績テレメトリを事前特徴量とは分離して冪等保存する（スレッドセーフ）。"""
        if not records:
            return 0
        race_ids = sorted({r.race_id for r in records})
        deduped = {(r.race_id, r.horse_number): r for r in records}
        params = [
            (
                r.race_id,
                r.horse_number,
                r.horse_name,
                r.realized_speed_fig,
                r.realized_last3f,
                r.realized_closing_kick,
                r.realized_corner_gain,
                r.realized_outside_loss,
                r.realized_style.value,
                r.race_pace_diff,
                r.race_class_code,
                r.distance_m,
                r.realized_incident_note,
            )
            for r in deduped.values()
        ]
        with self._lock:
            cur = self._conn.cursor()
            try:
                for rid in race_ids:
                    cur.execute("DELETE FROM race_telemetry WHERE race_id = ?", [rid])
                cur.executemany(
                    """
                    INSERT INTO race_telemetry (
                        race_id, horse_number, horse_name,
                        realized_speed_fig, realized_last3f, realized_closing_kick,
                        realized_corner_gain, realized_outside_loss, realized_style,
                        race_pace_diff, race_class_code, distance_m, realized_incident_note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    params,
                )
            finally:
                cur.close()
        return len(params)

    def record_crawl_checkpoint(
        self,
        site_race_id: str,
        norm_race_id: str,
        kaisai_date: str,
        status: str,
        error_message: str = "",
    ) -> None:
        """過去レースクローラーの取得チェックポイントを冪等記録する。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO crawl_checkpoints
                        (site_race_id, norm_race_id, kaisai_date, status, error_message, updated_at)
                    VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    """,
                    [site_race_id, norm_race_id, kaisai_date, status, error_message[:500]],
                )
            finally:
                cur.close()

    def get_completed_checkpoint_ids(self) -> set[str]:
        """取得完了または障害除外済みの site_race_id 集合を返す。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    """
                    SELECT site_race_id
                    FROM crawl_checkpoints
                    WHERE status IN ('done', 'skipped_obstacle')
                    """
                ).fetchall()
            finally:
                cur.close()
        return {str(r[0]) for r in rows}

    def get_existing_completed_norm_race_ids(self) -> set[str]:
        """すでに DB 内に確定結果が存在する正規化 race_id 集合を返す。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    """
                    SELECT DISTINCT race_id
                    FROM race_entries
                    WHERE finish_position IS NOT NULL
                    """
                ).fetchall()
            finally:
                cur.close()
        return {str(r[0]) for r in rows}

    def get_crawl_progress_summary(self) -> CrawlProgressSummary:
        """DB 内の確定レース年別カバレッジおよびクローラー進捗を集計する。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                agg = cur.execute(
                    """
                    SELECT
                        COUNT(DISTINCT race_id),
                        MIN(race_id),
                        MAX(race_id)
                    FROM race_entries
                    WHERE finish_position IS NOT NULL
                    """
                ).fetchone()
                year_rows = cur.execute(
                    """
                    SELECT SUBSTR(race_id, 1, 4) AS yr, COUNT(DISTINCT race_id)
                    FROM race_entries
                    WHERE finish_position IS NOT NULL
                      AND LENGTH(race_id) >= 8
                    GROUP BY yr
                    ORDER BY yr ASC
                    """
                ).fetchall()
                cp_rows = cur.execute(
                    """
                    SELECT status, COUNT(*), MAX(kaisai_date)
                    FROM crawl_checkpoints
                    WHERE site_race_id NOT LIKE 'DAY:%'
                      AND site_race_id NOT LIKE 'MONTH:%'
                    GROUP BY status
                    """
                ).fetchall()
            finally:
                cur.close()

        total_completed = int(agg[0]) if agg and agg[0] is not None else 0
        min_rid = str(agg[1]) if agg and agg[1] is not None else None
        max_rid = str(agg[2]) if agg and agg[2] is not None else None
        by_year = {str(r[0]): int(r[1]) for r in year_rows if str(r[0]).isdigit()}

        done_cnt = 0
        skip_obs_cnt = 0
        fail_cnt = 0
        latest_dt: str | None = None
        for status_val, cnt_val, max_dt in cp_rows:
            st = str(status_val)
            if st == "done":
                done_cnt = int(cnt_val)
                if max_dt is not None:
                    latest_dt = str(max_dt)
            elif st == "skipped_obstacle":
                skip_obs_cnt = int(cnt_val)
            elif st == "failed":
                fail_cnt = int(cnt_val)

        return CrawlProgressSummary(
            db_total_completed_races=total_completed,
            db_min_race_id=min_rid,
            db_max_race_id=max_rid,
            crawled_done_count=done_cnt,
            crawled_skipped_obstacle_count=skip_obs_cnt,
            crawled_failed_count=fail_cnt,
            latest_crawled_date=latest_dt,
            by_year=by_year,
        )

    def ingest_market_odds(
        self,
        records: list[MarketOddsRecord],
        official_odds_datetime: str | None = None,
        captured_at: str | None = None,
    ) -> int:
        """連勝式・複勝・単勝等の発走前実オッズを最新状態へ冪等更新し、時系列履歴にも追記する。"""
        if not records:
            return 0
        deduped = {(r.race_id, r.bet_type, r.combination): r for r in records}
        snap_ts = captured_at or datetime.now(UTC).isoformat(timespec="microseconds")
        off_dt = (official_odds_datetime or "").strip()
        params = [(r.race_id, r.bet_type, r.combination, r.odds) for r in deduped.values()]
        snap_params = [
            (r.race_id, snap_ts, off_dt, r.bet_type, r.combination, r.odds)
            for r in deduped.values()
        ]
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.executemany(
                    """
                    INSERT OR REPLACE INTO race_market_odds
                        (race_id, bet_type, combination, odds, updated_at)
                    VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                    """,
                    params,
                )
                cur.executemany(
                    """
                    INSERT OR REPLACE INTO market_odds_snapshots
                        (race_id, captured_at, official_odds_datetime, bet_type, combination, odds)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    snap_params,
                )
            finally:
                cur.close()
        return len(params)

    def get_race_market_odds_map(self, race_id: str) -> dict[str, float]:
        """指定レースの登録済み連勝式実オッズを {'馬連:1-4': 9.8, ...} 形式で取得する。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    """
                    SELECT bet_type, combination, odds
                    FROM race_market_odds
                    WHERE race_id = ?
                    ORDER BY bet_type ASC, combination ASC
                    """,
                    [race_id],
                ).fetchall()
            finally:
                cur.close()
        return {f"{r[0]}:{r[1]}": float(r[2]) for r in rows}

    def record_portfolio_to_ledger(
        self,
        sheet: TicketPortfolioSheet,
        score_mode: str = "benter",
    ) -> int:
        """購入シートの100円単位買い目群を実戦台帳へ記録し、払戻確定済みなら即時自動精算する。"""
        if not sheet.items:
            return 0
        params = [
            (
                sheet.race_id,
                sheet.race_name,
                score_mode,
                sheet.mode,
                it.bet_type,
                it.combination,
                it.stake_yen,
                it.estimated_odds,
                it.odds_source,
                it.estimated_ev,
            )
            for it in sheet.items
        ]
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.executemany(
                    """
                    INSERT OR REPLACE INTO bet_ledger (
                        race_id, race_name, score_mode, portfolio_mode,
                        bet_type, combination, stake_yen, odds_at_bet,
                        odds_source, estimated_ev, status, payout_yen, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, CURRENT_TIMESTAMP)
                    """,
                    params,
                )
            finally:
                cur.close()
        self.settle_pending_ledger_bets()
        return len(params)

    def settle_pending_ledger_bets(self) -> int:
        """確定払戻 (race_payouts) が登録済みの未精算台帳レコードを自動突合・精算する。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                pending_rows = cur.execute(
                    """
                    SELECT
                        bl.race_id,
                        bl.score_mode,
                        bl.portfolio_mode,
                        bl.bet_type,
                        bl.combination,
                        bl.stake_yen,
                        rp.payout_yen
                    FROM bet_ledger bl
                    INNER JOIN (
                        SELECT DISTINCT race_id FROM race_payouts
                    ) settled_races ON bl.race_id = settled_races.race_id
                    LEFT JOIN race_payouts rp
                        ON bl.race_id = rp.race_id
                       AND bl.bet_type = rp.bet_type
                       AND bl.combination = rp.combination
                    WHERE bl.status = 'pending'
                    """
                ).fetchall()
                if not pending_rows:
                    return 0

                updates: list[tuple[str, int, str, str, str, str, str]] = []
                for rid, sm, pm, bt, combo, stake_val, unit_pay in pending_rows:
                    stake = int(stake_val)
                    if unit_pay is not None and int(unit_pay) > 0:
                        total_pay = (stake // 100) * int(unit_pay)
                        updates.append(
                            ("hit", total_pay, str(rid), str(sm), str(pm), str(bt), str(combo))
                        )
                    else:
                        updates.append(("miss", 0, str(rid), str(sm), str(pm), str(bt), str(combo)))

                cur.executemany(
                    """
                    UPDATE bet_ledger
                    SET status = ?, payout_yen = ?
                    WHERE race_id = ?
                      AND score_mode = ?
                      AND portfolio_mode = ?
                      AND bet_type = ?
                      AND combination = ?
                    """,
                    updates,
                )
            finally:
                cur.close()
        return len(updates)

    def get_bet_ledger_summary(self, limit_recent: int = 20) -> BetLedgerSummary:
        """実戦ベット台帳の通算ROI・未確定残高・モード別成績・資産曲線を集計する。"""
        self.settle_pending_ledger_bets()
        with self._lock:
            cur = self._conn.cursor()
            try:
                all_rows = cur.execute(
                    """
                    SELECT
                        race_id, race_name, score_mode, portfolio_mode,
                        bet_type, combination, stake_yen, odds_at_bet,
                        odds_source, estimated_ev, status, payout_yen
                    FROM bet_ledger
                    ORDER BY race_id ASC, created_at ASC, bet_type ASC, combination ASC
                    """
                ).fetchall()
            finally:
                cur.close()

        total_entries = len(all_rows)
        pending_bets = 0
        pending_stake = 0
        settled_bets = 0
        hits = 0
        staked_sum = 0
        return_sum = 0

        mode_acc: dict[str, list[int]] = {}
        race_net_by_id: dict[str, int] = {}
        parsed_entries: list[BetLedgerEntry] = []

        for row in all_rows:
            rid, rname, sm, pm, bt, combo, stk, o_bet, o_src, ev_val, st, pay = row
            stake_i = int(stk)
            pay_i = int(pay)
            status_s = str(st)
            net_i = (pay_i - stake_i) if status_s in ("hit", "miss") else 0

            parsed_entries.append(
                BetLedgerEntry(
                    race_id=str(rid),
                    race_name=str(rname),
                    score_mode=str(sm),
                    portfolio_mode=str(pm),
                    bet_type=str(bt),
                    combination=str(combo),
                    stake_yen=stake_i,
                    odds_at_bet=float(o_bet),
                    odds_source=str(o_src),
                    estimated_ev=float(ev_val),
                    status=status_s,
                    payout_yen=pay_i,
                    net_profit_yen=net_i,
                )
            )

            if status_s == "pending":
                pending_bets += 1
                pending_stake += stake_i
            else:
                settled_bets += 1
                staked_sum += stake_i
                return_sum += pay_i
                if status_s == "hit":
                    hits += 1
                mkey = "gemini" if str(pm) == "gemini" else str(sm)
                acc = mode_acc.setdefault(mkey, [0, 0, 0, 0])
                acc[0] += 1
                acc[1] += 1 if status_s == "hit" else 0
                acc[2] += stake_i
                acc[3] += pay_i
                race_net_by_id[str(rid)] = race_net_by_id.get(str(rid), 0) + net_i

        equity_curve: list[int] = []
        running_net = 0
        for rid_sorted in sorted(race_net_by_id.keys()):
            running_net += race_net_by_id[rid_sorted]
            equity_curve.append(running_net)

        by_mode_list = [
            LedgerModeStats(
                mode_key=mk,
                settled_bets=vals[0],
                hits=vals[1],
                staked_yen=vals[2],
                return_yen=vals[3],
                net_profit_yen=vals[3] - vals[2],
                roi_pct=round((vals[3] / vals[2] * 100.0) if vals[2] > 0 else 0.0, 2),
            )
            for mk, vals in sorted(mode_acc.items())
        ]
        hit_rate = (hits / settled_bets) if settled_bets > 0 else 0.0
        roi_pct = (return_sum / staked_sum * 100.0) if staked_sum > 0 else 0.0
        recent = list(reversed(parsed_entries))[:limit_recent]

        return BetLedgerSummary(
            total_entries=total_entries,
            pending_bets=pending_bets,
            pending_stake_yen=pending_stake,
            settled_bets=settled_bets,
            hits=hits,
            hit_rate=round(hit_rate, 4),
            total_staked_yen=staked_sum,
            total_return_yen=return_sum,
            net_profit_yen=return_sum - staked_sum,
            roi_pct=round(roi_pct, 2),
            by_mode=by_mode_list,
            equity_curve=equity_curve,
            recent_entries=recent,
        )

    def save_prediction_snapshot(
        self,
        snapshot: PredictionSnapshotRecord,
        is_completed_race: bool = False,
    ) -> None:
        """発走前予想スナップショットを冪等保存する（確定後の上書きやGemini戦略のDry-Run上書きを防止）。"""
        scored_json = json.dumps(
            [s.model_dump() for s in snapshot.scored_horses],
            ensure_ascii=False,
        )
        strat_json = snapshot.strategy.model_dump_json() if snapshot.strategy is not None else ""
        with self._lock:
            cur = self._conn.cursor()
            try:
                existing = cur.execute(
                    "SELECT strategy_json FROM prediction_snapshots WHERE race_id = ?",
                    [snapshot.race_id],
                ).fetchone()
                if existing is not None:
                    if is_completed_race:
                        return
                    prev_strat = str(existing[0] or "")
                    if prev_strat and not strat_json:
                        return
                cur.execute(
                    """
                    INSERT OR REPLACE INTO prediction_snapshots (
                        race_id, race_name, course, track_condition, score_mode,
                        should_invest, pace_scenario, top_pick_horse_number,
                        top_pick_horse_name, scored_horses_json, strategy_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    """,
                    [
                        snapshot.race_id,
                        snapshot.race_name,
                        snapshot.course,
                        snapshot.track_condition,
                        snapshot.score_mode,
                        snapshot.should_invest,
                        snapshot.pace_scenario,
                        snapshot.top_pick_horse_number,
                        snapshot.top_pick_horse_name,
                        scored_json,
                        strat_json,
                    ],
                )
            finally:
                cur.close()

    def get_prediction_snapshot(self, race_id: str) -> PredictionSnapshotRecord | None:
        """指定レースの保存済み事前予想スナップショットを取得する。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                row = cur.execute(
                    """
                    SELECT
                        race_id, race_name, course, track_condition, score_mode,
                        should_invest, pace_scenario, top_pick_horse_number,
                        top_pick_horse_name, scored_horses_json, strategy_json
                    FROM prediction_snapshots
                    WHERE race_id = ?
                    """,
                    [race_id],
                ).fetchone()
            finally:
                cur.close()
        if row is None:
            return None
        raw_horses = json.loads(str(row[9] or "[]"))
        scored_list = [ScoredHorse.model_validate(item) for item in raw_horses]
        raw_strat = str(row[10] or "").strip()
        strategy_obj = RaceStrategyReport.model_validate_json(raw_strat) if raw_strat else None
        return PredictionSnapshotRecord(
            race_id=str(row[0]),
            race_name=str(row[1]),
            course=str(row[2]),
            track_condition=str(row[3]),
            score_mode=str(row[4]),
            should_invest=bool(row[5]),
            pace_scenario=str(row[6]),
            top_pick_horse_number=int(row[7]),
            top_pick_horse_name=str(row[8]),
            scored_horses=scored_list,
            strategy=strategy_obj,
        )

    def get_race_telemetry(self, race_id: str) -> list[RaceTelemetryRecord]:
        """指定レースの確定実績テレメトリレコード一覧を取得する。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    """
                    SELECT
                        race_id, horse_number, horse_name, realized_speed_fig,
                        realized_last3f, realized_closing_kick, realized_corner_gain,
                        realized_outside_loss, realized_style, race_pace_diff,
                        race_class_code, distance_m, realized_incident_note
                    FROM race_telemetry
                    WHERE race_id = ?
                    ORDER BY horse_number ASC
                    """,
                    [race_id],
                ).fetchall()
            finally:
                cur.close()
        return [
            RaceTelemetryRecord(
                race_id=str(r[0]),
                horse_number=int(r[1]),
                horse_name=str(r[2]),
                realized_speed_fig=float(r[3]),
                realized_last3f=float(r[4]),
                realized_closing_kick=float(r[5] if r[5] is not None else 0.0),
                realized_corner_gain=float(r[6] if r[6] is not None else 0.0),
                realized_outside_loss=float(r[7] if r[7] is not None else 0.0),
                realized_style=RunningStyle(normalize_running_style(str(r[8]))),
                race_pace_diff=float(r[9]) if r[9] is not None else None,
                race_class_code=int(r[10] if r[10] is not None else 2),
                distance_m=int(r[11] if r[11] is not None else 1800),
                realized_incident_note=str(r[12] or ""),
            )
            for r in rows
        ]

    def get_race_ledger_entries(self, race_id: str) -> list[BetLedgerEntry]:
        """指定レースの実戦ベット台帳記録（自動精算後）を取得する。"""
        self.settle_pending_ledger_bets()
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    """
                    SELECT
                        race_id, race_name, score_mode, portfolio_mode,
                        bet_type, combination, stake_yen, odds_at_bet,
                        odds_source, estimated_ev, status, payout_yen
                    FROM bet_ledger
                    WHERE race_id = ?
                    ORDER BY created_at ASC, bet_type ASC, combination ASC
                    """,
                    [race_id],
                ).fetchall()
            finally:
                cur.close()
        out: list[BetLedgerEntry] = []
        for row in rows:
            rid, rname, sm, pm, bt, combo, stk, o_bet, o_src, ev_val, st, pay = row
            stake_i = int(stk)
            pay_i = int(pay)
            status_s = str(st)
            net_i = (pay_i - stake_i) if status_s in ("hit", "miss") else 0
            out.append(
                BetLedgerEntry(
                    race_id=str(rid),
                    race_name=str(rname),
                    score_mode=str(sm),
                    portfolio_mode=str(pm),
                    bet_type=str(bt),
                    combination=str(combo),
                    stake_yen=stake_i,
                    odds_at_bet=float(o_bet),
                    odds_source=str(o_src),
                    estimated_ev=float(ev_val),
                    status=status_s,
                    payout_yen=pay_i,
                    net_profit_yen=net_i,
                )
            )
        return out

    def save_race_review(self, report: RaceReviewReport) -> None:
        """レース回顧レポートおよび抽出された個体別次走シグナルを原子的に保存する。"""
        sig_params = [
            (
                s.source_race_id,
                s.source_race_name or report.race_name,
                s.source_course or report.course,
                s.horse_number,
                s.horse_name,
                s.finish_position,
                s.signal_type,
                s.severity,
                s.logit_adjustment,
                json.dumps(s.tags, ensure_ascii=False),
                s.reason,
                s.source,
            )
            for s in report.horse_signals
        ]
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO race_reviews (
                        race_id, race_name, course, venue_name, surface, distance_bucket,
                        track_condition, review_mode, has_pre_snapshot, has_ledger_bets,
                        predicted_pace, realized_pace, realized_pace_diff, track_bias_label,
                        top_pick_horse_number, top_pick_finish_position,
                        winner_horse_number, winner_horse_name, winner_pure_rank,
                        winner_market_rank, brier_score, ledger_staked_yen, ledger_payout_yen,
                        failure_category, executive_summary, pace_and_bias_diagnosis,
                        course_lesson, used_model, updated_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?,
                        ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?, ?,
                        ?, ?, CURRENT_TIMESTAMP
                    )
                    """,
                    [
                        report.race_id,
                        report.race_name,
                        report.course,
                        report.venue_name,
                        report.surface,
                        report.distance_bucket,
                        report.track_condition,
                        report.review_mode,
                        report.has_pre_snapshot,
                        report.has_ledger_bets,
                        report.predicted_pace,
                        report.realized_pace,
                        report.realized_pace_diff,
                        report.track_bias_label,
                        report.top_pick_horse_number,
                        report.top_pick_finish_position,
                        report.winner_horse_number,
                        report.winner_horse_name,
                        report.winner_pure_rank,
                        report.winner_market_rank,
                        report.brier_score,
                        report.ledger_staked_yen,
                        report.ledger_payout_yen,
                        report.failure_category,
                        report.executive_summary,
                        report.pace_and_bias_diagnosis,
                        report.course_lesson,
                        report.used_model or "",
                    ],
                )
                cur.execute(
                    "DELETE FROM horse_review_signals WHERE source_race_id = ?",
                    [report.race_id],
                )
                if sig_params:
                    cur.executemany(
                        """
                        INSERT INTO horse_review_signals (
                            source_race_id, source_race_name, source_course,
                            horse_number, horse_name, finish_position,
                            signal_type, severity, logit_adjustment,
                            tags_json, reason, source, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                        """,
                        sig_params,
                    )
            finally:
                cur.close()

    def _hydrate_horse_signal_row(self, row: tuple[Any, ...]) -> HorseReviewSignal:
        sig_type = "overbet_trap" if str(row[6]) == "overbet_trap" else "next_out_value"
        src_lit = "gemini" if str(row[11]) == "gemini" else "quant"
        raw_tags = json.loads(str(row[9] or "[]"))
        tags_list = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
        return HorseReviewSignal(
            source_race_id=str(row[0]),
            source_race_name=str(row[1]),
            source_course=str(row[2]),
            horse_number=int(row[3]),
            horse_name=str(row[4]),
            finish_position=int(row[5]),
            signal_type=sig_type,  # type: ignore[arg-type]
            severity=float(row[7]),
            logit_adjustment=float(row[8]),
            tags=tags_list,
            reason=str(row[10]),
            source=src_lit,  # type: ignore[arg-type]
        )

    def _hydrate_race_review_row(
        self,
        row: tuple[Any, ...],
        signals: list[HorseReviewSignal],
    ) -> RaceReviewReport:
        rev_mode = "gemini" if str(row[7]) == "gemini" else "quant"
        used_m = str(row[27] or "").strip() or None
        return RaceReviewReport(
            race_id=str(row[0]),
            race_name=str(row[1]),
            course=str(row[2]),
            venue_name=str(row[3]),
            surface=str(row[4]),
            distance_bucket=str(row[5]),
            track_condition=str(row[6]),
            review_mode=rev_mode,  # type: ignore[arg-type]
            has_pre_snapshot=bool(row[8]),
            has_ledger_bets=bool(row[9]),
            predicted_pace=str(row[10]),
            realized_pace=str(row[11]),
            realized_pace_diff=float(row[12]) if row[12] is not None else None,
            track_bias_label=str(row[13]),
            top_pick_horse_number=int(row[14]) if row[14] is not None else None,
            top_pick_finish_position=int(row[15]) if row[15] is not None else None,
            winner_horse_number=int(row[16]) if row[16] is not None else None,
            winner_horse_name=str(row[17] or ""),
            winner_pure_rank=int(row[18]) if row[18] is not None else None,
            winner_market_rank=int(row[19]) if row[19] is not None else None,
            brier_score=float(row[20]) if row[20] is not None else None,
            ledger_staked_yen=int(row[21] or 0),
            ledger_payout_yen=int(row[22] or 0),
            failure_category=str(row[23]),
            executive_summary=str(row[24]),
            pace_and_bias_diagnosis=str(row[25]),
            course_lesson=str(row[26]),
            horse_signals=signals,
            used_model=used_m,
        )

    def get_race_review(self, race_id: str) -> RaceReviewReport | None:
        """指定レースの保存済み回顧レポートを取得する。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                rev_row = cur.execute(
                    """
                    SELECT
                        race_id, race_name, course, venue_name, surface, distance_bucket,
                        track_condition, review_mode, has_pre_snapshot, has_ledger_bets,
                        predicted_pace, realized_pace, realized_pace_diff, track_bias_label,
                        top_pick_horse_number, top_pick_finish_position,
                        winner_horse_number, winner_horse_name, winner_pure_rank,
                        winner_market_rank, brier_score, ledger_staked_yen, ledger_payout_yen,
                        failure_category, executive_summary, pace_and_bias_diagnosis,
                        course_lesson, used_model
                    FROM race_reviews
                    WHERE race_id = ?
                    """,
                    [race_id],
                ).fetchone()
                if rev_row is None:
                    return None
                sig_rows = cur.execute(
                    """
                    SELECT
                        source_race_id, source_race_name, source_course,
                        horse_number, horse_name, finish_position,
                        signal_type, severity, logit_adjustment,
                        tags_json, reason, source
                    FROM horse_review_signals
                    WHERE source_race_id = ?
                    ORDER BY severity DESC, horse_number ASC
                    """,
                    [race_id],
                ).fetchall()
            finally:
                cur.close()
        signals = [self._hydrate_horse_signal_row(sr) for sr in sig_rows]
        return self._hydrate_race_review_row(rev_row, signals)

    def fetch_prior_horse_review_signals(
        self,
        horse_names: list[str],
        before_race_id: str,
        max_starts_ago: int = 2,
    ) -> dict[str, tuple[HorseReviewSignal, int]]:
        """対象レースより前 (source_race_id < before_race_id) の有効な個体別次走シグナルを取得する。

        シグナル抽出後に max_starts_ago 走以上を消化済みの場合は鮮度切れとして自動失効させる。
        返却値は {馬名: (HorseReviewSignal, starts_ago)} であり starts_ago=1 は直前走を意味する。
        """
        clean_names = sorted({n.strip() for n in horse_names if n.strip()})
        if not clean_names:
            return {}
        placeholders = ", ".join(["?"] * len(clean_names))
        params: list[object] = [before_race_id, *clean_names, before_race_id]
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    f"""
                    WITH latest_sig AS (
                        SELECT
                            source_race_id, source_race_name, source_course,
                            horse_number, horse_name, finish_position,
                            signal_type, severity, logit_adjustment,
                            tags_json, reason, source,
                            ROW_NUMBER() OVER (
                                PARTITION BY horse_name
                                ORDER BY source_race_id DESC
                            ) AS rn
                        FROM horse_review_signals
                        WHERE source_race_id < ?
                          AND horse_name IN ({placeholders})
                    )
                    SELECT
                        ls.source_race_id, ls.source_race_name, ls.source_course,
                        ls.horse_number, ls.horse_name, ls.finish_position,
                        ls.signal_type, ls.severity, ls.logit_adjustment,
                        ls.tags_json, ls.reason, ls.source,
                        (
                            SELECT COUNT(DISTINCT re.race_id)
                            FROM race_entries re
                            WHERE re.horse_name = ls.horse_name
                              AND re.race_id > ls.source_race_id
                              AND re.race_id < ?
                              AND re.finish_position IS NOT NULL
                        ) AS subsequent_starts
                    FROM latest_sig ls
                    WHERE ls.rn = 1
                    ORDER BY ls.horse_name ASC
                    """,  # noqa: S608
                    params,
                ).fetchall()
            finally:
                cur.close()

        result: dict[str, tuple[HorseReviewSignal, int]] = {}
        for row in rows:
            subsequent = int(row[12] or 0)
            starts_ago = subsequent + 1
            if starts_ago <= max_starts_ago:
                sig = self._hydrate_horse_signal_row(row[:12])
                result[sig.horse_name] = (sig, starts_ago)
        return result

    def fetch_prior_course_lessons(
        self,
        venue_name: str,
        surface: str,
        distance_bucket: str,
        before_race_id: str,
        limit: int = 3,
    ) -> list[str]:
        """対象レースより前の同馬場区分・距離帯回顧から再利用可能な反省ルールを優先順で取得する。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    """
                    SELECT course_lesson
                    FROM race_reviews
                    WHERE race_id < ?
                      AND surface = ?
                      AND distance_bucket = ?
                      AND course_lesson != ''
                    ORDER BY
                        CASE WHEN venue_name = ? AND venue_name != '' THEN 0 ELSE 1 END ASC,
                        CASE
                            WHEN review_mode = 'gemini' THEN 0
                            WHEN has_pre_snapshot THEN 1
                            ELSE 2
                        END ASC,
                        race_id DESC
                    LIMIT 15
                    """,
                    [before_race_id, surface, distance_bucket, venue_name],
                ).fetchall()
            finally:
                cur.close()

        lessons: list[str] = []
        seen: set[str] = set()
        for (raw_lesson,) in rows:
            txt = str(raw_lesson or "").strip()
            if txt and txt not in seen:
                seen.add(txt)
                lessons.append(txt)
                if len(lessons) >= limit:
                    break
        return lessons

    def get_review_loop_summary(self, limit_recent: int = 10) -> ReviewLoopSummary:
        """蓄積済みレース回顧・敗因カテゴリ内訳・直近次走特注馬の集計サマリーを返す。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                counts_row = cur.execute(
                    """
                    SELECT
                        COUNT(*),
                        COALESCE(SUM(CASE WHEN review_mode = 'gemini' THEN 1 ELSE 0 END), 0)
                    FROM race_reviews
                    """
                ).fetchone()
                sig_counts = cur.execute(
                    """
                    SELECT signal_type, COUNT(*)
                    FROM horse_review_signals
                    GROUP BY signal_type
                    """
                ).fetchall()
                cat_rows = cur.execute(
                    """
                    SELECT failure_category, COUNT(*)
                    FROM race_reviews
                    GROUP BY failure_category
                    ORDER BY COUNT(*) DESC, failure_category ASC
                    """
                ).fetchall()
                rev_rows = cur.execute(
                    """
                    SELECT
                        race_id, race_name, course, venue_name, surface, distance_bucket,
                        track_condition, review_mode, has_pre_snapshot, has_ledger_bets,
                        predicted_pace, realized_pace, realized_pace_diff, track_bias_label,
                        top_pick_horse_number, top_pick_finish_position,
                        winner_horse_number, winner_horse_name, winner_pure_rank,
                        winner_market_rank, brier_score, ledger_staked_yen, ledger_payout_yen,
                        failure_category, executive_summary, pace_and_bias_diagnosis,
                        course_lesson, used_model
                    FROM race_reviews
                    ORDER BY race_id DESC
                    LIMIT ?
                    """,
                    [limit_recent],
                ).fetchall()
                val_sig_rows = cur.execute(
                    """
                    SELECT
                        source_race_id, source_race_name, source_course,
                        horse_number, horse_name, finish_position,
                        signal_type, severity, logit_adjustment,
                        tags_json, reason, source
                    FROM horse_review_signals
                    WHERE signal_type = 'next_out_value'
                    ORDER BY source_race_id DESC, severity DESC, horse_number ASC
                    LIMIT ?
                    """,
                    [limit_recent],
                ).fetchall()

                recent_rids = [str(r[0]) for r in rev_rows]
                sigs_by_rid: dict[str, list[HorseReviewSignal]] = defaultdict(list)
                if recent_rids:
                    ph = ", ".join(["?"] * len(recent_rids))
                    all_rev_sigs = cur.execute(
                        f"""
                        SELECT
                            source_race_id, source_race_name, source_course,
                            horse_number, horse_name, finish_position,
                            signal_type, severity, logit_adjustment,
                            tags_json, reason, source
                        FROM horse_review_signals
                        WHERE source_race_id IN ({ph})
                        ORDER BY severity DESC, horse_number ASC
                        """,  # noqa: S608
                        recent_rids,
                    ).fetchall()
                    for sr in all_rev_sigs:
                        h_sig = self._hydrate_horse_signal_row(sr)
                        sigs_by_rid[h_sig.source_race_id].append(h_sig)
            finally:
                cur.close()

        total_rev = int(counts_row[0] or 0) if counts_row else 0
        gemini_rev = int(counts_row[1] or 0) if counts_row else 0
        sig_map = {str(k): int(v) for k, v in sig_counts}
        failure_bd = {str(k): int(v) for k, v in cat_rows}
        recent_revs = [
            self._hydrate_race_review_row(rr, sigs_by_rid.get(str(rr[0]), [])) for rr in rev_rows
        ]
        recent_vals = [self._hydrate_horse_signal_row(sr) for sr in val_sig_rows]

        return ReviewLoopSummary(
            total_reviewed_races=total_rev,
            gemini_reviewed_races=gemini_rev,
            active_value_horse_signals=sig_map.get("next_out_value", 0),
            active_trap_horse_signals=sig_map.get("overbet_trap", 0),
            failure_breakdown=failure_bd,
            recent_reviews=recent_revs,
            recent_value_signals=recent_vals,
        )

    def fetch_win_odds_snapshots(self, race_id: str) -> list[MarketOddsSnapshotRecord]:
        """指定レースの時系列単勝オッズスナップショットを取得時刻昇順で返す。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    """
                    SELECT
                        race_id, bet_type, combination, odds,
                        captured_at, official_odds_datetime
                    FROM market_odds_snapshots
                    WHERE race_id = ?
                      AND bet_type = '単勝'
                    ORDER BY captured_at ASC, combination ASC
                    """,
                    [race_id],
                ).fetchall()
            finally:
                cur.close()
        return [
            MarketOddsSnapshotRecord(
                race_id=str(r[0]),
                bet_type=str(r[1]),
                combination=str(r[2]),
                odds=float(r[3]),
                captured_at=str(r[4]),
                official_odds_datetime=str(r[5]) if r[5] else None,
            )
            for r in rows
        ]

    def fetch_same_day_prior_races(
        self,
        target_race_id: str,
        venue_name: str,
        surface: str,
    ) -> dict[str, tuple[list[HorseEntry], dict[int, RaceTelemetryRecord]]]:
        """同日・同場・同馬場で target_race_id より前の確定レース群を取得する。"""
        if len(target_race_id) < 10 or not target_race_id[:8].isdigit():
            return {}
        day_prefix = target_race_id[:8]
        venue_prefix = target_race_id[:10] if target_race_id[:10].isdigit() else ""

        with self._lock:
            cur = self._conn.cursor()
            try:
                cand_rows = cur.execute(
                    """
                    SELECT DISTINCT race_id, MAX(course)
                    FROM race_entries
                    WHERE race_id >= ?
                      AND race_id < ?
                      AND finish_position IS NOT NULL
                    GROUP BY race_id
                    ORDER BY race_id ASC
                    """,
                    [f"{day_prefix}0000", target_race_id],
                ).fetchall()
            finally:
                cur.close()

        matched_ids: list[str] = []
        for raw_rid, raw_course in cand_rows:
            rid = str(raw_rid)
            course_str = str(raw_course or "")
            same_venue = (bool(venue_name) and venue_name in course_str) or (
                bool(venue_prefix) and rid.startswith(venue_prefix)
            )
            if not same_venue:
                continue
            row_surf = "ダ" if "ダ" in course_str else "芝"
            if row_surf != surface:
                continue
            matched_ids.append(rid)

        result: dict[str, tuple[list[HorseEntry], dict[int, RaceTelemetryRecord]]] = {}
        for rid in matched_ids:
            ents = self.get_race_entries(rid)
            tels = {t.horse_number: t for t in self.get_race_telemetry(rid)}
            if ents:
                result[rid] = (ents, tels)
        return result

    def fetch_prior_horse_incident_notes(
        self,
        horse_names: list[str],
        before_race_id: str,
    ) -> dict[str, tuple[str, str]]:
        """直近1走前 (race_id < before_race_id) の不利・制裁備考をPIT取得する。"""
        clean_names = sorted({n.strip() for n in horse_names if n and n.strip()})
        if not clean_names:
            return {}
        ph = ", ".join(["?"] * len(clean_names))
        with self._lock:
            cur = self._conn.cursor()
            try:
                rows = cur.execute(
                    f"""
                    WITH ranked_prior AS (
                        SELECT
                            re.horse_name,
                            re.race_id,
                            COALESCE(rt.realized_incident_note, '') AS inc_note,
                            ROW_NUMBER() OVER (
                                PARTITION BY re.horse_name
                                ORDER BY re.race_id DESC
                            ) AS rn
                        FROM race_entries re
                        LEFT JOIN race_telemetry rt
                          ON re.race_id = rt.race_id
                         AND re.horse_number = rt.horse_number
                        WHERE re.horse_name IN ({ph})
                          AND re.race_id < ?
                          AND re.finish_position IS NOT NULL
                    )
                    SELECT horse_name, race_id, inc_note
                    FROM ranked_prior
                    WHERE rn = 1
                      AND inc_note != ''
                    """,  # noqa: S608
                    [*clean_names, before_race_id],
                ).fetchall()
            finally:
                cur.close()
        return {str(r[0]): (str(r[1]), str(r[2])) for r in rows}

    def upsert_horse_pedigrees(self, records: list[HorsePedigreeRecord]) -> int:
        """馬名キーで父・母・母父の血統マスタレコードを DuckDB へ冪等保存する。"""
        if not records:
            return 0
        deduped: dict[str, HorsePedigreeRecord] = {}
        for rec in records:
            raw_name = rec.horse_name.strip()
            sire = rec.sire_name.strip()
            if not raw_name or not sire:
                continue
            deduped[raw_name] = rec
            norm_name = normalize_pedigree_horse_name(raw_name)
            if norm_name and norm_name not in deduped:
                deduped[norm_name] = rec.model_copy(update={"horse_name": norm_name})
        if not deduped:
            return 0

        params = [
            (
                key,
                r.sire_name.strip(),
                r.dam_name.strip(),
                r.bms_name.strip(),
                r.horse_id.strip(),
            )
            for key, r in deduped.items()
        ]
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.executemany(
                    """
                    INSERT OR REPLACE INTO horse_pedigrees
                        (horse_name, sire_name, dam_name, bms_name, horse_id, updated_at)
                    VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    """,
                    params,
                )
            finally:
                cur.close()
        return len(params)

    def get_pedigree_map(
        self,
        horse_names: Iterable[str] | None = None,
    ) -> dict[str, HorsePedigreeRecord]:
        """登録済み血統マスタを馬名キーで取得する（正規化名フォールバック対応）。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                if horse_names is None:
                    rows = cur.execute(
                        """
                        SELECT horse_name, sire_name, dam_name, bms_name, horse_id
                        FROM horse_pedigrees
                        """
                    ).fetchall()
                else:
                    query_names = {n.strip() for n in horse_names if n and n.strip()} | {
                        normalize_pedigree_horse_name(n)
                        for n in horse_names
                        if n and normalize_pedigree_horse_name(n)
                    }
                    if not query_names:
                        return {}
                    sorted_q = sorted(query_names)
                    ph = ", ".join(["?"] * len(sorted_q))
                    rows = cur.execute(
                        f"""
                        SELECT horse_name, sire_name, dam_name, bms_name, horse_id
                        FROM horse_pedigrees
                        WHERE horse_name IN ({ph})
                        """,  # noqa: S608
                        sorted_q,
                    ).fetchall()
            finally:
                cur.close()

        raw_map: dict[str, HorsePedigreeRecord] = {}
        for r in rows:
            rec = HorsePedigreeRecord(
                horse_name=str(r[0]),
                sire_name=str(r[1] or ""),
                dam_name=str(r[2] or ""),
                bms_name=str(r[3] or ""),
                horse_id=str(r[4] or ""),
            )
            raw_map[rec.horse_name] = rec
            norm_k = normalize_pedigree_horse_name(rec.horse_name)
            if norm_k and norm_k not in raw_map:
                raw_map[norm_k] = rec

        if horse_names is None:
            return raw_map

        resolved: dict[str, HorsePedigreeRecord] = {}
        for orig in horse_names:
            clean = orig.strip()
            if not clean:
                continue
            hit = raw_map.get(clean) or raw_map.get(normalize_pedigree_horse_name(clean))
            if hit is not None:
                resolved[orig] = hit
        return resolved

    def get_completed_race_horse_sets_for_pedigree(
        self,
        since_date: str = "20240101",
    ) -> tuple[dict[str, tuple[str, set[str]]], set[str], dict[str, int]]:
        """貪欲集合被覆向けに取得済みレースの出走馬集合・済PED ID・馬別出走数を返す。"""
        kdt = since_date.strip().replace("-", "")
        with self._lock:
            cur = self._conn.cursor()
            try:
                race_rows = cur.execute(
                    """
                    SELECT
                        cp.site_race_id,
                        cp.norm_race_id,
                        re.horse_name
                    FROM crawl_checkpoints cp
                    INNER JOIN race_entries re
                      ON cp.norm_race_id = re.race_id
                    WHERE cp.status = 'done'
                      AND cp.site_race_id NOT LIKE 'DAY:%'
                      AND cp.site_race_id NOT LIKE 'MONTH:%'
                      AND cp.site_race_id NOT LIKE 'PED:%'
                      AND LENGTH(cp.site_race_id) = 12
                      AND cp.kaisai_date >= ?
                      AND re.finish_position IS NOT NULL
                    """,
                    [kdt],
                ).fetchall()
                attempted_rows = cur.execute(
                    """
                    SELECT SUBSTR(site_race_id, 5)
                    FROM crawl_checkpoints
                    WHERE status = 'done'
                      AND site_race_id LIKE 'PED:%'
                    """
                ).fetchall()
                count_rows = cur.execute(
                    """
                    SELECT horse_name, COUNT(*)
                    FROM race_entries
                    WHERE finish_position IS NOT NULL
                      AND LENGTH(race_id) >= 8
                      AND SUBSTR(race_id, 1, 8) >= ?
                    GROUP BY horse_name
                    """,
                    [kdt],
                ).fetchall()
            finally:
                cur.close()

        race_map: dict[str, tuple[str, set[str]]] = {}
        for sid, nid, hname in race_rows:
            s_str = str(sid)
            n_str = str(nid)
            h_clean = normalize_pedigree_horse_name(str(hname or ""))
            if not h_clean:
                continue
            if s_str not in race_map:
                race_map[s_str] = (n_str, set())
            race_map[s_str][1].add(h_clean)

        attempted_ped_sids = {str(r[0]) for r in attempted_rows if r[0]}
        horse_start_counts: dict[str, int] = defaultdict(int)
        for hname, cnt in count_rows:
            h_clean = normalize_pedigree_horse_name(str(hname or ""))
            if h_clean:
                horse_start_counts[h_clean] += int(cnt)
        return race_map, attempted_ped_sids, dict(horse_start_counts)

    def fetch_prior_pedigree_stats(
        self,
        sire_names: list[str],
        bms_names: list[str],
        before_race_id: str,
    ) -> tuple[
        dict[tuple[str, str, str], tuple[int, int]],
        dict[tuple[str, str, str], tuple[int, int]],
        dict[tuple[str, str], tuple[int, float]],
    ]:
        """指定 race_id より前 (race_id < before_race_id) の父・母父実績を集計する。"""
        clean_sires = sorted({s.strip() for s in sire_names if s and s.strip()})
        clean_bmss = sorted({b.strip() for b in bms_names if b and b.strip()})
        if not clean_sires and not clean_bmss:
            return {}, {}, {}

        sire_cond_stats: dict[tuple[str, str, str], list[int]] = {}
        bms_cond_stats: dict[tuple[str, str, str], list[int]] = {}
        sire_kick_stats: dict[tuple[str, str], list[float]] = {}

        with self._lock:
            cur = self._conn.cursor()
            try:
                if clean_sires:
                    s_ph = ", ".join(["?"] * len(clean_sires))
                    sire_rows = cur.execute(
                        f"""
                        WITH horse_sires AS (
                            SELECT
                                re.race_id,
                                re.course,
                                re.finish_position,
                                COALESCE(NULLIF(re.sire_name, ''), hp.sire_name, '') AS eff_sire,
                                COALESCE(
                                    rt.realized_closing_kick, re.closing_kick_index
                                ) AS eff_kick
                            FROM race_entries re
                            LEFT JOIN horse_pedigrees hp
                              ON re.horse_name = hp.horse_name
                            LEFT JOIN race_telemetry rt
                              ON re.race_id = rt.race_id AND re.horse_number = rt.horse_number
                            WHERE re.race_id < ?
                              AND re.finish_position IS NOT NULL
                        )
                        SELECT
                            eff_sire,
                            course,
                            finish_position,
                            eff_kick
                        FROM horse_sires
                        WHERE eff_sire IN ({s_ph})
                        """,  # noqa: S608
                        [before_race_id, *clean_sires],
                    ).fetchall()
                    for eff_sire, course, pos, eff_kick in sire_rows:
                        s_name = str(eff_sire)
                        surf, bucket = _course_surface_and_bucket(str(course or ""))
                        key3 = (s_name, surf, bucket)
                        pair = sire_cond_stats.get(key3)
                        if pair is None:
                            pair = [0, 0]
                            sire_cond_stats[key3] = pair
                        pair[0] += 1
                        if int(pos) == 1:
                            pair[1] += 1

                        if eff_kick is not None:
                            key2 = (s_name, surf)
                            kpair = sire_kick_stats.get(key2)
                            if kpair is None:
                                kpair = [0.0, 0.0]
                                sire_kick_stats[key2] = kpair
                            kpair[0] += 1.0
                            kpair[1] += float(eff_kick)

                if clean_bmss:
                    b_ph = ", ".join(["?"] * len(clean_bmss))
                    bms_rows = cur.execute(
                        f"""
                        WITH horse_bmss AS (
                            SELECT
                                re.race_id,
                                re.course,
                                re.finish_position,
                                COALESCE(NULLIF(re.bms_name, ''), hp.bms_name, '') AS eff_bms
                            FROM race_entries re
                            LEFT JOIN horse_pedigrees hp
                              ON re.horse_name = hp.horse_name
                            WHERE re.race_id < ?
                              AND re.finish_position IS NOT NULL
                        )
                        SELECT
                            eff_bms,
                            course,
                            finish_position
                        FROM horse_bmss
                        WHERE eff_bms IN ({b_ph})
                        """,  # noqa: S608
                        [before_race_id, *clean_bmss],
                    ).fetchall()
                    for eff_bms, course, pos in bms_rows:
                        b_name = str(eff_bms)
                        surf, bucket = _course_surface_and_bucket(str(course or ""))
                        key3 = (b_name, surf, bucket)
                        pair = bms_cond_stats.get(key3)
                        if pair is None:
                            pair = [0, 0]
                            bms_cond_stats[key3] = pair
                        pair[0] += 1
                        if int(pos) == 1:
                            pair[1] += 1
            finally:
                cur.close()

        return (
            {k: (v[0], v[1]) for k, v in sire_cond_stats.items()},
            {k: (v[0], v[1]) for k, v in bms_cond_stats.items()},
            {k: (int(v[0]), float(v[1])) for k, v in sire_kick_stats.items()},
        )

    def fetch_all_entries_and_telemetry_for_rebuild(
        self,
    ) -> tuple[
        list[HorseEntry],
        dict[tuple[str, int], dict[str, object]],
        dict[str, tuple[str, str]],
    ]:
        """高速インメモリ PIT 再構築向けに全出走馬・テレメトリ順位・血統を一括取得する。"""
        col_list = ", ".join(_ALL_DB_COLUMNS)
        with self._lock:
            cur = self._conn.cursor()
            try:
                entry_rows = cur.execute(
                    f"""
                    SELECT {col_list}
                    FROM race_entries
                    ORDER BY race_id ASC, horse_number ASC
                    """  # noqa: S608
                ).fetchall()
                tel_rows = cur.execute(
                    """
                    WITH race_sizes AS (
                        SELECT race_id, COUNT(*) AS head_count
                        FROM race_entries
                        WHERE finish_position IS NOT NULL
                        GROUP BY race_id
                    )
                    SELECT
                        rt.race_id,
                        rt.horse_number,
                        rt.realized_speed_fig,
                        rt.realized_last3f,
                        rt.realized_closing_kick,
                        rt.realized_corner_gain,
                        rt.realized_outside_loss,
                        rt.realized_style,
                        rt.race_pace_diff,
                        rt.race_class_code,
                        rt.distance_m,
                        CASE
                            WHEN rt.realized_last3f IS NOT NULL
                            THEN RANK() OVER (
                                PARTITION BY rt.race_id
                                ORDER BY rt.realized_last3f ASC
                            )
                            ELSE NULL
                        END AS realized_last3f_rank,
                        COALESCE(rs.head_count, 14) AS head_count
                    FROM race_telemetry rt
                    LEFT JOIN race_sizes rs ON rt.race_id = rs.race_id
                    """
                ).fetchall()
                ped_rows = cur.execute(
                    """
                    SELECT horse_name, sire_name, bms_name
                    FROM horse_pedigrees
                    """
                ).fetchall()
            finally:
                cur.close()

        entries = [RaceDataRepository._fast_row_to_entry(r) for r in entry_rows]
        telemetry_map: dict[tuple[str, int], dict[str, object]] = {}
        for tr in tel_rows:
            telemetry_map[(str(tr[0]), int(tr[1]))] = {
                "realized_speed_fig": tr[2],
                "realized_last3f": tr[3],
                "realized_closing_kick": tr[4],
                "realized_corner_gain": tr[5],
                "realized_outside_loss": tr[6],
                "realized_style": tr[7],
                "race_pace_diff": tr[8],
                "race_class_code": tr[9],
                "distance_m": tr[10],
                "realized_last3f_rank": tr[11],
                "head_count": tr[12],
            }
        ped_map: dict[str, tuple[str, str]] = {}
        for hname, sname, bname in ped_rows:
            clean_h = str(hname or "").strip()
            if clean_h and sname:
                pair = (str(sname).strip(), str(bname or "").strip())
                ped_map[clean_h] = pair
                norm_h = normalize_pedigree_horse_name(clean_h)
                if norm_h and norm_h not in ped_map:
                    ped_map[norm_h] = pair
        return entries, telemetry_map, ped_map

    def bulk_replace_entries(self, entries: list[HorseEntry]) -> int:
        """大量の HorseEntry 群を一時CSV経由で DuckDB ネイティブ高速置換する。"""
        if not entries:
            return 0
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "bulk_entries.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as fp:
                writer = csv.writer(fp, lineterminator="\n")
                writer.writerow(_ALL_DB_COLUMNS)
                for e in entries:
                    safe_note = e.qualitative_note.replace("\r", " ").replace("\n", " ")
                    safe_rname = e.race_name.replace("\r", " ").replace("\n", " ")
                    writer.writerow(
                        [
                            e.race_id,
                            safe_rname,
                            e.course,
                            e.track_condition,
                            e.horse_number,
                            e.horse_name,
                            e.jockey_name,
                            e.weight_carried,
                            e.odds,
                            e.last_3f_avg,
                            e.speed_index,
                            e.running_style.value,
                            safe_note,
                            "" if e.finish_position is None else e.finish_position,
                            e.bracket_number,
                            e.horse_weight,
                            e.horse_weight_diff,
                            e.days_since_last_race,
                            e.surface_aptitude_index,
                            e.distance_aptitude_index,
                            e.jockey_win_rate,
                            e.trainer_win_rate,
                            e.closing_kick_index,
                            e.high_pace_aptitude,
                            e.slow_pace_aptitude,
                            e.corner_gain_index,
                            e.prev_outside_loss,
                            e.jockey_win_rate_delta,
                            e.distance_change_m,
                            e.prev_class_diff,
                            e.trainer_name,
                            e.sex_age,
                            e.sire_name,
                            e.bms_name,
                            e.prev_last3f_rank_pct,
                            e.recent3_top2_last3f_rate,
                            e.sire_cond_win_rate,
                            e.bms_cond_win_rate,
                            e.sire_closing_kick_avg,
                        ]
                    )
            return self.ingest_bulk_normalized_csv(csv_path)

    def update_last3f_ranks_from_csv(self, csv_path: Path) -> int:
        """前走上がり順位率・直近2位内率を CSV から一括 UPDATE する。"""
        if not csv_path.exists():
            return 0
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    CREATE TEMP TABLE tmp_last3f_patch AS
                    SELECT
                        CAST(race_id AS VARCHAR) AS race_id,
                        CAST(horse_number AS INTEGER) AS horse_number,
                        CAST(prev_last3f_rank_pct AS DOUBLE) AS prev_last3f_rank_pct,
                        CAST(recent3_top2_last3f_rate AS DOUBLE) AS recent3_top2_last3f_rate
                    FROM read_csv_auto(?, header=true, all_varchar=true)
                    """,
                    [str(csv_path)],
                )
                row = cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM race_entries re
                    INNER JOIN tmp_last3f_patch p
                      ON re.race_id = p.race_id AND re.horse_number = p.horse_number
                    """
                ).fetchone()
                matched = int(row[0]) if row else 0
                cur.execute(
                    """
                    UPDATE race_entries AS re
                    SET
                        prev_last3f_rank_pct = p.prev_last3f_rank_pct,
                        recent3_top2_last3f_rate = p.recent3_top2_last3f_rate
                    FROM tmp_last3f_patch p
                    WHERE re.race_id = p.race_id
                      AND re.horse_number = p.horse_number
                    """
                )
                cur.execute("DROP TABLE tmp_last3f_patch")
            finally:
                cur.close()
        return matched

    def fetch_prior_course_empirical_stats(
        self,
        course: str,
        before_race_id: str,
        horse_names: list[str] | None = None,
        race_name: str = "",
        min_course_runners: int = 60,
    ) -> dict[str, Any]:
        """before_race_id 未満の過去確定走からコース・同名重賞・各馬同コース成績を集計する。"""
        base_cols = (
            "re.race_id, re.race_name, re.bracket_number, re.distance_change_m, "
            "re.prev_last3f_rank_pct, re.running_style, re.sex_age, re.finish_position"
        )

        def _rows_to_dicts(rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for r in rows:
                rid = str(r[0])
                month_val = int(rid[4:6]) if len(rid) >= 6 and rid[4:6].isdigit() else None
                out.append(
                    {
                        "race_id": rid,
                        "month": month_val,
                        "race_name": str(r[1] or ""),
                        "bracket_number": int(r[2]) if r[2] is not None else 0,
                        "distance_change_m": float(r[3]) if r[3] is not None else None,
                        "prev_last3f_rank_pct": float(r[4]) if r[4] is not None else None,
                        "running_style": str(r[5] or "stalk"),
                        "sex_age": str(r[6] or ""),
                        "finish_position": int(r[7]),
                    }
                )
            return out

        # 重賞・特別の同名判定用コア文字列抽出（例: "ターコイズS(G3)" -> "ターコイズ"）
        core_race = re.sub(r"第\d+回", "", race_name or "").strip()
        core_race = re.sub(r"[\(（\[\s]*(?:G[ⅠⅡⅢ123]|Jpn[ⅠⅡⅢ123]|L|OP).*$", "", core_race)
        core_race = re.sub(r"(?:ステークス|カップ|賞|記念|トロフィー|ハンデ|Ｓ|S)$", "", core_race)
        core_race = core_race.strip()

        with self._lock:
            cur = self._conn.cursor()
            try:
                exact_rows = cur.execute(
                    f"""
                    SELECT {base_cols}
                    FROM race_entries re
                    WHERE re.course = ?
                      AND re.race_id < ?
                      AND re.finish_position IS NOT NULL
                      AND re.finish_position >= 1
                    """,  # noqa: S608
                    [course, before_race_id],
                ).fetchall()

                if len(exact_rows) >= min_course_runners:
                    sample_rows = _rows_to_dicts(exact_rows)
                    scope_label = f"{course} 直接集計"
                else:
                    target_sb = _course_surface_and_bucket(course)
                    all_courses = cur.execute(
                        "SELECT DISTINCT course FROM race_entries WHERE course IS NOT NULL"
                    ).fetchall()
                    matched_courses = [
                        str(c[0])
                        for c in all_courses
                        if _course_surface_and_bucket(str(c[0])) == target_sb
                    ]
                    if not matched_courses:
                        sample_rows = _rows_to_dicts(exact_rows)
                        scope_label = f"{course} 少標本フォールバック"
                    else:
                        placeholders = ", ".join(["?"] * len(matched_courses))
                        fb_rows = cur.execute(
                            f"""
                            SELECT {base_cols}
                            FROM race_entries re
                            WHERE re.course IN ({placeholders})
                              AND re.race_id < ?
                              AND re.finish_position IS NOT NULL
                              AND re.finish_position >= 1
                            """,  # noqa: S608
                            [*matched_courses, before_race_id],
                        ).fetchall()
                        sample_rows = _rows_to_dicts(fb_rows)
                        scope_label = f"{target_sb[0]}{target_sb[1]} フォールバック"

                graded_rows: list[dict[str, Any]] = []
                if len(core_race) >= 3:
                    g_raw = cur.execute(
                        f"""
                        SELECT {base_cols}
                        FROM race_entries re
                        WHERE re.course = ?
                          AND re.race_id < ?
                          AND re.finish_position IS NOT NULL
                          AND re.finish_position >= 1
                          AND re.race_name LIKE ?
                        """,  # noqa: S608
                        [course, before_race_id, f"%{core_race}%"],
                    ).fetchall()
                    graded_rows = _rows_to_dicts(g_raw)

                horse_course_records: dict[str, dict[str, Any]] = {}
                clean_names = [n.strip() for n in (horse_names or []) if n and n.strip()]
                if clean_names:
                    h_placeholders = ", ".join(["?"] * len(clean_names))
                    h_rows = cur.execute(
                        f"""
                        SELECT
                            re.horse_name,
                            COUNT(*) AS starts,
                            SUM(CASE WHEN re.finish_position = 1 THEN 1 ELSE 0 END) AS wins,
                            SUM(CASE WHEN re.finish_position = 2 THEN 1 ELSE 0 END) AS seconds,
                            SUM(CASE WHEN re.finish_position = 3 THEN 1 ELSE 0 END) AS thirds
                        FROM race_entries re
                        WHERE re.course = ?
                          AND re.race_id < ?
                          AND re.finish_position IS NOT NULL
                          AND re.finish_position >= 1
                          AND re.horse_name IN ({h_placeholders})
                        GROUP BY re.horse_name
                        """,  # noqa: S608
                        [course, before_race_id, *clean_names],
                    ).fetchall()
                    for hr in h_rows:
                        hname = str(hr[0])
                        starts = int(hr[1] or 0)
                        wins = int(hr[2] or 0)
                        seconds = int(hr[3] or 0)
                        thirds = int(hr[4] or 0)
                        outs = max(0, starts - wins - seconds - thirds)
                        horse_course_records[hname] = {
                            "starts": starts,
                            "wins": wins,
                            "top3": wins + seconds + thirds,
                            "record_str": f"[{wins}-{seconds}-{thirds}-{outs}]",
                        }
            finally:
                cur.close()

        return {
            "course": course,
            "scope_label": scope_label,
            "before_race_id": before_race_id,
            "rows": sample_rows,
            "graded_rows": graded_rows,
            "horse_course_records": horse_course_records,
        }

    def close(self) -> None:
        """DuckDB 接続を明示的にクローズする。"""
        with self._lock:
            self._conn.close()
