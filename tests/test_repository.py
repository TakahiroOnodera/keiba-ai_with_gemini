"""DuckDB データリポジトリのユニットテスト。"""

from __future__ import annotations

from pathlib import Path

import pytest

from keiba_ai.data.repository import RaceDataRepository

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample" / "sample_entries.csv"


def test_ingest_and_query_race_entries() -> None:
    """サンプル CSV の取込・冪等更新・馬番順取得を検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        count = repo.ingest_csv(SAMPLE_CSV)
        assert count == 6

        # 同一 CSV の再取込でもレコードが重複せず冪等に更新されることを確認
        count_second = repo.ingest_csv(SAMPLE_CSV)
        assert count_second == 6

        entries = repo.get_race_entries("202612270611")
        assert len(entries) == 6
        assert [e.horse_number for e in entries] == [1, 2, 3, 4, 5, 6]
        assert entries[0].course == "中山芝2500m"
    finally:
        repo.close()


def test_ingest_csv_missing_columns_raises(tmp_path: Path) -> None:
    """必須カラム欠落時に ValueError が送出されることを検証する。"""
    invalid_csv = tmp_path / "invalid.csv"
    invalid_csv.write_text("race_id,horse_name\n20260101,テスト号\n", encoding="utf-8")

    repo = RaceDataRepository(db_path=":memory:")
    try:
        with pytest.raises(ValueError, match="必須カラムが不足しています"):
            repo.ingest_csv(invalid_csv)
    finally:
        repo.close()
