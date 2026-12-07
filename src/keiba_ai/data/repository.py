"""DuckDB および Pydantic v2 を用いたレースデータ取込・クエリ基盤。"""

from __future__ import annotations

import csv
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
    "qualitative_note",
)


class RaceDataRepository:
    """CSV データの検証・正規化と DuckDB への蓄積・検索を担うリポジトリ。"""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(self._db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        """DuckDB 上の出走表テーブルを初期化する。"""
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
                PRIMARY KEY (race_id, horse_number)
            )
            """
        )

    def ingest_csv(self, csv_path: Path) -> int:
        """CSV ファイルを Pydantic で厳密検証し、DuckDB に冪等登録する。"""
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
            reader = csv.DictReader(fp)
            fieldnames = reader.fieldnames or []
            missing = [col for col in _REQUIRED_COLUMNS if col not in fieldnames]
            if missing:
                missing_str = ", ".join(missing)
                raise ValueError(f"CSV に必須カラムが不足しています: {missing_str}")

            validated_entries: list[HorseEntry] = []
            for raw_row in reader:
                cleaned = {col: (raw_row.get(col) or "").strip() for col in _REQUIRED_COLUMNS}
                validated_entries.append(HorseEntry.model_validate(cleaned))

        if not validated_entries:
            return 0

        race_ids = sorted({entry.race_id for entry in validated_entries})
        for rid in race_ids:
            self._conn.execute("DELETE FROM race_entries WHERE race_id = ?", [rid])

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
            )
            for e in validated_entries
        ]
        self._conn.executemany(
            """
            INSERT INTO race_entries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            params,
        )
        return len(validated_entries)

    def get_race_entries(self, race_id: str) -> list[HorseEntry]:
        """指定レースIDの出走馬一覧を馬番昇順で取得する。"""
        rel = self._conn.execute(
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
                qualitative_note
            FROM race_entries
            WHERE race_id = ?
            ORDER BY horse_number ASC
            """,
            [race_id],
        )
        columns = [desc[0] for desc in rel.description]
        rows = rel.fetchall()
        return [HorseEntry.model_validate(dict(zip(columns, row, strict=True))) for row in rows]

    def close(self) -> None:
        """DuckDB 接続を明示的にクローズする。"""
        self._conn.close()
