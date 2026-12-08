"""DuckDB データリポジトリおよび日本語 CSV 正規化のユニットテスト。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.schemas import RunningStyle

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
        assert entries[0].finish_position is None
    finally:
        repo.close()


def test_japanese_header_and_running_style_mapping(tmp_path: Path) -> None:
    """日本語カラム名・日本語脚質表記・着順カラムが正しく正規化されることを検証する。"""
    jp_csv = tmp_path / "jp_results.csv"
    jp_csv.write_text(
        "レースID,レース名,コース,馬場,馬番,馬名,騎手,斤量,単勝オッズ,上がり3F,スピード指数,脚質,コメント,着順\n"
        "20260701,テスト特別,東京芝1800m,良,1,ニゲイチバン,武豊,57.0,4.5,34.2,95.0,逃げ,好仕上がり,2\n"
        "20260701,テスト特別,東京芝1800m,良,2,サシキリオー,ルメール,57.0,2.8,33.4,98.0,差し,決め手上位,1\n",
        encoding="utf-8",
    )

    repo = RaceDataRepository(db_path=":memory:")
    try:
        ingested = repo.ingest_csv(jp_csv)
        assert ingested == 2

        completed = repo.get_completed_races()
        assert "20260701" in completed
        runners = completed["20260701"]
        assert runners[0].running_style == RunningStyle.ESCAPE
        assert runners[1].running_style == RunningStyle.STALK
        assert runners[1].finish_position == 1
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


def test_concurrent_repository_access() -> None:
    """複数スレッドから同時にクエリを実行しても ResourceInUseException が起きないことを検証する。"""
    repo = RaceDataRepository(db_path=":memory:")
    try:
        repo.ingest_csv(SAMPLE_CSV)

        def _worker(idx: int) -> int:
            if idx % 2 == 0:
                return len(repo.get_race_entries("202612270611"))
            return len(repo.list_races())

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(24)))

        assert results.count(6) == 12
        assert results.count(1) == 12
    finally:
        repo.close()
