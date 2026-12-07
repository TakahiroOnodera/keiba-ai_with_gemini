"""コマンドラインからハイブリッド競馬AIパイプラインを実行するエントリポイント。"""

from __future__ import annotations

import argparse
from pathlib import Path

from keiba_ai.config import Settings
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.gemini.analyzer import GeminiRaceAnalyzer
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.pipeline import HybridKeibaPipeline


def parse_args() -> argparse.Namespace:
    """CLI 引数を解析する。"""
    parser = argparse.ArgumentParser(
        description="ハイブリッド競馬AI（LightGBM 定量EV + Gemini Interactions/Decisions API）"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/sample/sample_entries.csv"),
        help="取り込む出馬表 CSV ファイルパス",
    )
    parser.add_argument(
        "--race-id",
        type=str,
        default="202612270611",
        help="推論対象のレースID",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Gemini API を呼び出さずローカル定量EV計算のみを実行する",
    )
    return parser.parse_args()


def main() -> None:
    """パイプラインを実行し、結果を JSON 形式で標準出力へ表示する。"""
    args = parse_args()
    settings = Settings.from_env()
    repo = RaceDataRepository(db_path=settings.duckdb_path)
    try:
        predictor = QuantitativePredictor()
        analyzer = GeminiRaceAnalyzer(settings=settings)
        pipeline = HybridKeibaPipeline(
            repository=repo,
            predictor=predictor,
            analyzer=analyzer,
            settings=settings,
        )
        pipeline.ingest_csv(args.csv)
        result = pipeline.run_race(race_id=args.race_id, dry_run=args.dry_run)
        print(result.model_dump_json(indent=2))
    finally:
        repo.close()


if __name__ == "__main__":
    main()
