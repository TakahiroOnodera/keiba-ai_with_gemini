"""DuckDB および Pydantic v2 を用いたレースデータ取込・クエリ基盤。

英語標準ヘッダーに加え、一般的な国内競馬データ（日本語CSVヘッダーおよび日本語脚質表記）の
自動正規化マッピングをサポートする。
"""

from __future__ import annotations

import csv
import threading
from collections import defaultdict
from pathlib import Path

import duckdb

from keiba_ai.schemas import HorseEntry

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

# 日本語 CSV カラム名 -> 標準スキーマ名へのエイリアスマップ
_COLUMN_ALIASES: dict[str, str] = {
    "レースID": "race_id",
    "レース名": "race_name",
    "コース": "course",
    "馬場": "track_condition",
    "馬場状態": "track_condition",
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
}

# 日本語脚質ラベル -> RunningStyle 値への正規化マップ
_RUNNING_STYLE_ALIASES: dict[str, str] = {
    "逃げ": "escape",
    "先行": "lead",
    "差し": "stalk",
    "追込": "closer",
    "追い込み": "closer",
}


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
        """DuckDB 上の出走表・結果テーブルを初期化する。"""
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
                PRIMARY KEY (race_id, horse_number)
            )
            """
        )

    def ingest_csv(self, csv_path: Path) -> int:
        """英語・日本語ヘッダーの CSV を Pydantic で検証し、DuckDB に冪等登録する。"""
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp)
            raw_fields = reader.fieldnames or []
            header_map = {raw: normalize_column_name(raw) for raw in raw_fields}
            canonical_fields = set(header_map.values())

            missing = [col for col in _REQUIRED_COLUMNS if col not in canonical_fields]
            if missing:
                missing_str = ", ".join(missing)
                raise ValueError(f"CSV に必須カラムが不足しています: {missing_str}")

            validated_entries: list[HorseEntry] = []
            for raw_row in reader:
                mapped: dict[str, object] = {}
                for raw_col, canonical_col in header_map.items():
                    val = (raw_row.get(raw_col) or "").strip()
                    mapped[canonical_col] = val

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
            )
            for e in entries
        ]
        with self._lock:
            cur = self._conn.cursor()
            try:
                for rid in race_ids:
                    cur.execute("DELETE FROM race_entries WHERE race_id = ?", [rid])
                cur.executemany(
                    """
                    INSERT INTO race_entries
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    params,
                )
            finally:
                cur.close()
        return len(entries)

    def get_race_entries(self, race_id: str) -> list[HorseEntry]:
        """指定レースIDの出走馬一覧を馬番昇順で取得する（スレッドセーフ）。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                rel = cur.execute(
                    """
                    SELECT
                        race_id,
                        race_name,
                        course,
                        track_condition,
                        horse_number,
                        horse_name,
                        jockey_name,
                        weight_carried,
                        odds,
                        last_3f_avg,
                        speed_index,
                        running_style,
                        qualitative_note,
                        finish_position
                    FROM race_entries
                    WHERE race_id = ?
                    ORDER BY horse_number ASC
                    """,
                    [race_id],
                )
                columns = [desc[0] for desc in rel.description]
                rows = rel.fetchall()
            finally:
                cur.close()
        return [HorseEntry.model_validate(dict(zip(columns, row, strict=True))) for row in rows]

    def get_completed_races(self) -> dict[str, list[HorseEntry]]:
        """確定着順を持つ過去レース群を race_id 昇順で取得する（スレッドセーフ）。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                rel = cur.execute(
                    """
                    SELECT
                        race_id,
                        race_name,
                        course,
                        track_condition,
                        horse_number,
                        horse_name,
                        jockey_name,
                        weight_carried,
                        odds,
                        last_3f_avg,
                        speed_index,
                        running_style,
                        qualitative_note,
                        finish_position
                    FROM race_entries
                    WHERE finish_position IS NOT NULL
                    ORDER BY race_id ASC, horse_number ASC
                    """
                )
                columns = [desc[0] for desc in rel.description]
                raw_rows = rel.fetchall()
            finally:
                cur.close()
        grouped: dict[str, list[HorseEntry]] = defaultdict(list)
        for row in raw_rows:
            entry = HorseEntry.model_validate(dict(zip(columns, row, strict=True)))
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

    def ingest_bulk_normalized_csv(self, csv_path: Path) -> int:
        """正規化済み標準ヘッダー CSV を DuckDB ネイティブローダーで高速一括取込する。"""
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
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
                        TRY_CAST(finish_position AS INTEGER) AS finish_position
                    FROM read_csv_auto(?, header=true, all_varchar=true)
                    """,
                    [str(csv_path)],
                )
                cur.execute(
                    """
                    DELETE FROM race_entries
                    WHERE race_id IN (SELECT DISTINCT race_id FROM tmp_bulk)
                    """
                )
                cur.execute("INSERT INTO race_entries SELECT * FROM tmp_bulk")
                row = cur.execute("SELECT COUNT(*) FROM tmp_bulk").fetchone()
                count = int(row[0]) if row else 0
                cur.execute("DROP TABLE tmp_bulk")
            finally:
                cur.close()
        return count

    def close(self) -> None:
        """DuckDB 接続を明示的にクローズする。"""
        with self._lock:
            self._conn.close()
