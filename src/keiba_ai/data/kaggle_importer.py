"""Kaggle JRA 過去レースデータセットの自動取得およびリーク防止ドメイン特徴量変換パイプライン。

当該レースの走破タイム・上がり3F・通過順・着順を説明変数に一切混入させないよう、
DuckDB のウィンドウ関数 (PRECEDING) を用いて厳密に当該レースより前の履歴のみから
スピード指数・平均上がり3F・脚質・休養日数・芝ダ適性・距離適性・騎手/調教師勝率を算出する。
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb

from keiba_ai.ml.exotic import format_combination_key
from keiba_ai.schemas import KaggleImportSummary, RacePayoutRecord

if TYPE_CHECKING:
    from keiba_ai.data.repository import RaceDataRepository

DEFAULT_KAGGLE_DATASET = "takamotoki/jra-horse-racing-dataset"
DEFAULT_RAW_FILENAME = "19860105-20210731_race_result.csv"
DEFAULT_ODDS_FILENAME = "19860105-20210731_odds.csv"
DEFAULT_LAPTIME_FILENAME = "19860105-20210731_laptime.csv"
DEFAULT_CORNER_FILENAME = "20020615-20210731_corner_passing_order.csv"

# (券種名, 最大同着スロット数, 馬番カラム接尾辞タプル)
_PAYOUT_SLOT_SPECS: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    ("単勝", 2, ("馬番",)),
    ("複勝", 5, ("馬番",)),
    ("馬連", 2, ("組合せ1", "組合せ2")),
    ("ワイド", 7, ("組合せ1", "組合せ2")),
    ("馬単", 2, ("組合せ1", "組合せ2")),
    ("三連複", 3, ("組合せ1", "組合せ2", "組合せ3")),
    ("三連単", 3, ("組合せ1", "組合せ2", "組合せ3")),
)


def find_kaggle_jra_odds_csv(raw_race_csv_path: Path) -> Path | None:
    """レース結果 CSV と同一ディレクトリ配下から確定払戻 (odds) CSV を自動検出する。"""
    sibling = raw_race_csv_path.parent / DEFAULT_ODDS_FILENAME
    if sibling.exists():
        return sibling
    candidates = sorted(raw_race_csv_path.parent.rglob("*odds*.csv"))
    return candidates[0] if candidates else None


def find_kaggle_jra_laptime_csv(raw_race_csv_path: Path) -> Path | None:
    """レース結果 CSV と同一ディレクトリ配下からラップタイム CSV を自動検出する。"""
    sibling = raw_race_csv_path.parent / DEFAULT_LAPTIME_FILENAME
    if sibling.exists():
        return sibling
    candidates = sorted(raw_race_csv_path.parent.rglob("*laptime*.csv"))
    return candidates[0] if candidates else None


def find_kaggle_jra_corner_csv(raw_race_csv_path: Path) -> Path | None:
    """レース結果 CSV と同一ディレクトリ配下からコーナー通過順隊列 CSV を自動検出する。"""
    sibling = raw_race_csv_path.parent / DEFAULT_CORNER_FILENAME
    if sibling.exists():
        return sibling
    candidates = sorted(raw_race_csv_path.parent.rglob("*corner_passing_order*.csv"))
    return candidates[0] if candidates else None


def parse_corner_outside_depths(formation: str) -> dict[int, int]:
    """JRA コーナー通過順文字列から各馬の並走外回し深度 (0=最内, 1=2頭目外...) を抽出する。"""
    text = (formation or "").strip()
    if not text:
        return {}
    depths: dict[int, int] = {}
    in_paren = False
    current_depth = 0
    idx = 0
    length = len(text)
    while idx < length:
        ch = text[idx]
        if ch == "(":
            in_paren = True
            current_depth = 0
            idx += 1
        elif ch == ")":
            in_paren = False
            current_depth = 0
            idx += 1
        elif ch == ",":
            if in_paren:
                current_depth += 1
            idx += 1
        elif ch.isdigit():
            end = idx
            while end < length and text[end].isdigit():
                end += 1
            horse_num = int(text[idx:end])
            if 1 <= horse_num <= 18 and horse_num not in depths:
                depths[horse_num] = current_depth if in_paren else 0
            idx = end
        else:
            idx += 1
    return depths


def _populate_laptime_and_corner_tables(
    conn: duckdb.DuckDBPyConnection,
    laptime_csv: Path | None,
    corner_csv: Path | None,
    lookback_year: str,
) -> None:
    """インメモリ DuckDB 上にラップタイムおよびコーナー外回し深度の参照テーブルを構築する。"""
    conn.execute(
        """
        CREATE TEMP TABLE laptime_ref (
            raw_race_id VARCHAR PRIMARY KEY,
            race_last3f DOUBLE,
            race_pace_diff DOUBLE
        )
        """
    )
    conn.execute(
        """
        CREATE TEMP TABLE corner_outside_ref (
            raw_race_id VARCHAR,
            horse_number INTEGER,
            outside_depth DOUBLE,
            PRIMARY KEY (raw_race_id, horse_number)
        )
        """
    )
    conn.execute("CREATE TEMP TABLE corner_race_ids_ref (raw_race_id VARCHAR PRIMARY KEY)")

    if laptime_csv is not None and laptime_csv.exists():
        conn.execute(
            """
            INSERT INTO laptime_ref
            WITH raw_lp AS (
                SELECT
                    TRIM("レースID") AS raw_race_id,
                    TRY_CAST(TRIM("ラップタイム1") AS DOUBLE) AS lap1,
                    TRY_CAST(TRIM("前半3ハロン") AS DOUBLE) AS raw_first3f,
                    CASE
                        WHEN TRY_CAST(TRIM("上がり3ハロン") AS DOUBLE) BETWEEN 31.0 AND 45.0
                        THEN TRY_CAST(TRIM("上がり3ハロン") AS DOUBLE)
                        ELSE NULL
                    END AS clean_last3f
                FROM read_csv_auto(?, header=true, all_varchar=true)
                WHERE TRIM(COALESCE("レースID", '')) != ''
                  AND SUBSTR(TRIM("レースID"), 1, 4) >= ?
                QUALIFY ROW_NUMBER() OVER (PARTITION BY TRIM("レースID")) = 1
            ),
            equiv_lp AS (
                SELECT
                    raw_race_id,
                    clean_last3f,
                    CASE
                        WHEN raw_first3f IS NOT NULL AND lap1 > 4.0 AND lap1 < 9.5
                             AND (raw_first3f * 1.2) BETWEEN 31.0 AND 45.0
                        THEN raw_first3f * 1.2
                        WHEN raw_first3f BETWEEN 31.0 AND 45.0
                        THEN raw_first3f
                        ELSE NULL
                    END AS first3f_600m_equiv
                FROM raw_lp
            )
            SELECT
                raw_race_id,
                clean_last3f,
                CASE
                    WHEN first3f_600m_equiv IS NOT NULL AND clean_last3f IS NOT NULL
                    THEN ROUND(first3f_600m_equiv - clean_last3f, 3)
                    ELSE NULL
                END AS race_pace_diff
            FROM equiv_lp
            WHERE clean_last3f IS NOT NULL
            """,
            [str(laptime_csv), lookback_year],
        )

    if corner_csv is not None and corner_csv.exists():
        cp_rows = conn.execute(
            """
            SELECT
                TRIM("レースID") AS raw_race_id,
                COALESCE("3コーナー", '') AS c3,
                COALESCE("4コーナー", '') AS c4
            FROM read_csv_auto(?, header=true, all_varchar=true)
            WHERE TRIM(COALESCE("レースID", '')) != ''
              AND SUBSTR(TRIM("レースID"), 1, 4) >= ?
            QUALIFY ROW_NUMBER() OVER (PARTITION BY TRIM("レースID")) = 1
            """,
            [str(corner_csv), lookback_year],
        ).fetchall()

        valid_race_ids: list[str] = []
        depth_tuples: list[str] = []
        for raw_rid, c3_raw, c4_raw in cp_rows:
            rid = str(raw_rid).strip()
            if not rid or "'" in rid:
                continue
            d3 = parse_corner_outside_depths(str(c3_raw))
            d4 = parse_corner_outside_depths(str(c4_raw))
            if d3 or d4:
                valid_race_ids.append(f"('{rid}')")
            for num in set(d3.keys()) | set(d4.keys()):
                if num in d3 and num in d4:
                    val = round(0.4 * d3[num] + 0.6 * d4[num], 2)
                elif num in d4:
                    val = float(d4[num])
                else:
                    val = float(d3[num])
                if val > 0.0:
                    depth_tuples.append(f"('{rid}', {num}, {val})")

        batch_size = 5000
        for start in range(0, len(valid_race_ids), batch_size):
            chunk = ", ".join(valid_race_ids[start : start + batch_size])
            conn.execute(f"INSERT INTO corner_race_ids_ref VALUES {chunk}")  # noqa: S608
        for start in range(0, len(depth_tuples), batch_size):
            chunk = ", ".join(depth_tuples[start : start + batch_size])
            conn.execute(f"INSERT INTO corner_outside_ref VALUES {chunk}")  # noqa: S608


def _parse_clean_int(raw_val: object) -> int | None:
    if raw_val is None:
        return None
    cleaned = str(raw_val).strip().replace(",", "")
    if cleaned.isdigit():
        return int(cleaned)
    return None


def _unpack_odds_rows_to_payouts(
    joined_rows: list[dict[str, object]],
) -> list[RacePayoutRecord]:
    """JOIN 済みの Kaggle odds 行リストから正規化 RacePayoutRecord 一覧を展開する。"""
    deduped: dict[tuple[str, str, str], RacePayoutRecord] = {}
    for row in joined_rows:
        race_id = str(row.get("norm_race_id") or "").strip()
        if not race_id:
            continue
        for bet_type, max_slots, suffixes in _PAYOUT_SLOT_SPECS:
            for slot in range(1, max_slots + 1):
                payout_yen = _parse_clean_int(row.get(f"{bet_type}{slot}_オッズ"))
                if payout_yen is None or payout_yen < 100:
                    continue
                nums: list[int] = []
                valid = True
                for suffix in suffixes:
                    num = _parse_clean_int(row.get(f"{bet_type}{slot}_{suffix}"))
                    if num is None or not (1 <= num <= 18):
                        valid = False
                        break
                    nums.append(num)
                if not valid or len(set(nums)) != len(nums):
                    continue
                combo_key = format_combination_key(bet_type, nums)
                pop = _parse_clean_int(row.get(f"{bet_type}{slot}_人気"))
                deduped[(race_id, bet_type, combo_key)] = RacePayoutRecord(
                    race_id=race_id,
                    bet_type=bet_type,
                    combination=combo_key,
                    payout_yen=payout_yen,
                    popularity=pop if (pop is not None and pop >= 1) else None,
                )
    return sorted(deduped.values(), key=lambda r: (r.race_id, r.bet_type, r.combination))


def _write_payouts_csv(payouts: list[RacePayoutRecord], output_csv_path: Path) -> None:
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with output_csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["race_id", "bet_type", "combination", "payout_yen", "popularity"])
        for p in payouts:
            writer.writerow(
                [
                    p.race_id,
                    p.bet_type,
                    p.combination,
                    p.payout_yen,
                    "" if p.popularity is None else p.popularity,
                ]
            )


def extract_kaggle_jra_payouts(
    raw_race_csv_path: Path,
    raw_odds_csv_path: Path,
    output_payout_csv_path: Path,
    target_race_ids: set[str] | list[str] | None = None,
    since_date: str = "2019-01-01",
) -> tuple[int, int]:
    """Kaggle 生レース CSV と odds CSV を突合し、正規化済み確定払戻 CSV を出力する。

    Returns:
        (確定払戻を取得できたレース数, 確定払戻レコード総数)
    """
    conn = duckdb.connect(":memory:")
    try:
        desc = conn.execute(
            "DESCRIBE SELECT * FROM read_csv_auto(?, header=true, all_varchar=true)",
            [str(raw_race_csv_path)],
        ).fetchall()
        raw_cols = {str(r[0]) for r in desc}
        if "レースID" not in raw_cols:
            return 0, 0

        conn.execute(
            """
            CREATE TEMP TABLE race_bridge AS
            SELECT DISTINCT
                TRIM("レースID") AS raw_race_id,
                REPLACE(TRIM("レース日付"), '-', '')
                    || LPAD(TRIM("競馬場コード"), 2, '0')
                    || LPAD(TRIM("レース番号"), 2, '0') AS norm_race_id
            FROM read_csv_auto(?, header=true, all_varchar=true)
            WHERE TRIM(COALESCE("レースID", '')) != ''
              AND TRIM(COALESCE("レース日付", '')) >= ?
            """,
            [str(raw_race_csv_path), since_date],
        )

        if target_race_ids is not None:
            conn.execute("CREATE TEMP TABLE target_filter (norm_race_id VARCHAR)")
            conn.executemany(
                "INSERT INTO target_filter VALUES (?)",
                [(str(rid),) for rid in target_race_ids],
            )
            rel = conn.execute(
                """
                SELECT b.norm_race_id, o.*
                FROM race_bridge b
                INNER JOIN target_filter tf ON b.norm_race_id = tf.norm_race_id
                INNER JOIN read_csv_auto(?, header=true, all_varchar=true) o
                    ON b.raw_race_id = TRIM(o."レースID")
                """,
                [str(raw_odds_csv_path)],
            )
        else:
            rel = conn.execute(
                """
                SELECT b.norm_race_id, o.*
                FROM race_bridge b
                INNER JOIN read_csv_auto(?, header=true, all_varchar=true) o
                    ON b.raw_race_id = TRIM(o."レースID")
                """,
                [str(raw_odds_csv_path)],
            )

        cols = [d[0] for d in rel.description]
        joined_rows = [dict(zip(cols, row, strict=True)) for row in rel.fetchall()]
    finally:
        conn.close()

    payouts = _unpack_odds_rows_to_payouts(joined_rows)
    _write_payouts_csv(payouts, output_payout_csv_path)
    matched_races = len({p.race_id for p in payouts})
    return matched_races, len(payouts)


def download_kaggle_jra_csv(dataset_slug: str = DEFAULT_KAGGLE_DATASET) -> Path:
    """kagglehub を用いて公開 JRA データセットを取得し、レース結果 CSV パスを返す。"""
    import kagglehub

    extracted_dir = Path(kagglehub.dataset_download(dataset_slug))
    primary = extracted_dir / DEFAULT_RAW_FILENAME
    if primary.exists():
        return primary

    csv_files = sorted(extracted_dir.rglob("*race_result*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"ダウンロード先に race_result CSV が見つかりませんでした: {extracted_dir}"
        )
    return csv_files[0]


def prepare_kaggle_jra_dataset(
    raw_csv_path: Path,
    output_csv_path: Path,
    lookback_date: str = "2017-01-01",
    target_since_date: str = "2019-06-01",
    max_races: int = 4000,
    odds_csv_path: Path | None = None,
    output_payout_csv_path: Path | None = None,
    laptime_csv_path: Path | None = None,
    corner_csv_path: Path | None = None,
) -> KaggleImportSummary:
    """生 JRA CSV・ラップ・通過順データからゼロリーク26次元相当ドメイン特徴量を生成する。"""
    if max_races < 2:
        raise ValueError("max_races は 2 以上で指定してください。")

    resolved_lap = (
        laptime_csv_path
        if laptime_csv_path is not None
        else find_kaggle_jra_laptime_csv(raw_csv_path)
    )
    resolved_corner = (
        corner_csv_path if corner_csv_path is not None else find_kaggle_jra_corner_csv(raw_csv_path)
    )
    lookback_year = lookback_date[:4] if len(lookback_date) >= 4 else "2017"

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(":memory:")
    try:
        desc = conn.execute(
            "DESCRIBE SELECT * FROM read_csv_auto(?, header=true, all_varchar=true)",
            [str(raw_csv_path)],
        ).fetchall()
        raw_cols = {str(r[0]) for r in desc}

        _populate_laptime_and_corner_tables(
            conn=conn,
            laptime_csv=resolved_lap if "レースID" in raw_cols else None,
            corner_csv=resolved_corner if "レースID" in raw_cols else None,
            lookback_year=lookback_year,
        )

        def _col_or_null(col_ja: str) -> str:
            return f'"{col_ja}"' if col_ja in raw_cols else "NULL"

        raw_id_col = _col_or_null("レースID")
        bracket_col = _col_or_null("枠番")
        trainer_col = _col_or_null("調教師")
        hw_col = _col_or_null("馬体重")
        hwd_col = _col_or_null("場体重増減")
        cond_col = _col_or_null("競争条件")
        grade_col = _col_or_null("リステッド・重賞競走")

        conn.execute(
            f"""
            CREATE TEMP TABLE causal_all AS
            WITH raw_filtered AS (
                SELECT
                    TRIM(COALESCE({raw_id_col}, '')) AS raw_race_id,
                    TRIM(COALESCE("レース日付", '')) AS race_date,
                    TRY_CAST(TRIM("レース日付") AS DATE) AS race_dt,
                    REPLACE(TRIM("レース日付"), '-', '')
                        || LPAD(TRIM("競馬場コード"), 2, '0')
                        || LPAD(TRIM("レース番号"), 2, '0') AS norm_race_id,
                    COALESCE(
                        NULLIF(TRIM("レース名"), ''),
                        NULLIF(TRIM({cond_col}), ''),
                        'JRAレース'
                    ) AS race_name,
                    CASE
                        WHEN UPPER(TRIM(COALESCE({grade_col}, ''))) IN ('G1', 'GI', 'J.G1')
                             OR TRIM(COALESCE("レース名", '')) LIKE '%(G1)%' THEN 7
                        WHEN UPPER(TRIM(COALESCE({grade_col}, ''))) IN ('G2', 'GII', 'J.G2')
                             OR TRIM(COALESCE("レース名", '')) LIKE '%(G2)%' THEN 6
                        WHEN UPPER(TRIM(COALESCE({grade_col}, ''))) IN ('G3', 'GIII', 'J.G3')
                             OR TRIM(COALESCE("レース名", '')) LIKE '%(G3)%' THEN 5
                        WHEN UPPER(TRIM(COALESCE({grade_col}, ''))) IN ('L', 'OP')
                             OR TRIM(COALESCE({cond_col}, '')) LIKE '%オープン%' THEN 4
                        WHEN TRIM(COALESCE({cond_col}, '')) LIKE '%1600%'
                             OR TRIM(COALESCE({cond_col}, '')) LIKE '%3勝%' THEN 3
                        WHEN TRIM(COALESCE({cond_col}, '')) LIKE '%1000%'
                             OR TRIM(COALESCE({cond_col}, '')) LIKE '%2勝%' THEN 2
                        WHEN TRIM(COALESCE({cond_col}, '')) LIKE '%500%'
                             OR TRIM(COALESCE({cond_col}, '')) LIKE '%1勝%' THEN 1
                        WHEN TRIM(COALESCE({cond_col}, '')) LIKE '%未勝利%'
                             OR TRIM(COALESCE({cond_col}, '')) LIKE '%新馬%' THEN 0
                        ELSE 2
                    END AS class_code,
                    TRIM(COALESCE("競馬場名", ''))
                        || CASE WHEN TRIM("芝・ダート区分") = '芝' THEN '芝' ELSE 'ダ' END
                        || TRIM("距離(m)") || 'm' AS course,
                    CASE
                        WHEN TRIM("芝・ダート区分") = '芝' THEN '芝' ELSE 'ダ'
                    END AS surface_short,
                    TRY_CAST(TRIM("距離(m)") AS DOUBLE) AS dist_m,
                    CASE
                        WHEN TRY_CAST(TRIM("距離(m)") AS DOUBLE) <= 1400.0 THEN 'sprint'
                        WHEN TRY_CAST(TRIM("距離(m)") AS DOUBLE) <= 1700.0 THEN 'mile'
                        WHEN TRY_CAST(TRIM("距離(m)") AS DOUBLE) <= 2100.0 THEN 'mid'
                        ELSE 'long'
                    END AS dist_bucket,
                    COALESCE(NULLIF(TRIM("馬場状態1"), ''), '良') AS track_condition,
                    COALESCE(TRY_CAST(TRIM({bracket_col}) AS INTEGER), 0) AS bracket_raw,
                    TRY_CAST(TRIM("馬番") AS INTEGER) AS horse_number,
                    TRIM("馬名") AS horse_name,
                    COALESCE(NULLIF(TRIM("騎手"), ''), '不明') AS jockey_name,
                    COALESCE(NULLIF(TRIM({trainer_col}), ''), '不明') AS trainer_name,
                    TRY_CAST(TRIM("斤量") AS DOUBLE) AS weight_carried,
                    TRY_CAST(TRIM("単勝") AS DOUBLE) AS odds,
                    LEAST(
                        GREATEST(
                            COALESCE(TRY_CAST(TRIM({hw_col}) AS DOUBLE), 470.0),
                            330.0
                        ),
                        660.0
                    ) AS horse_weight,
                    LEAST(
                        GREATEST(
                            COALESCE(TRY_CAST(TRIM({hwd_col}) AS DOUBLE), 0.0),
                            -50.0
                        ),
                        50.0
                    ) AS horse_weight_diff,
                    TRY_CAST(TRIM("着順") AS INTEGER) AS finish_position,
                    TRIM(COALESCE("性別", '')) || TRIM(COALESCE("馬齢", '')) AS sex_age,
                    CASE
                        WHEN regexp_matches(TRIM(COALESCE("タイム", '')), '^\\d+:\\d+(\\.\\d+)?$')
                        THEN TRY_CAST(split_part(TRIM("タイム"), ':', 1) AS DOUBLE) * 60.0
                             + TRY_CAST(split_part(TRIM("タイム"), ':', 2) AS DOUBLE)
                        WHEN regexp_matches(TRIM(COALESCE("タイム", '')), '^\\d+(\\.\\d+)?$')
                        THEN TRY_CAST(TRIM("タイム") AS DOUBLE)
                        ELSE NULL
                    END AS finish_sec,
                    CASE
                        WHEN TRY_CAST(TRIM("上り") AS DOUBLE) BETWEEN 31.0 AND 44.5
                        THEN TRY_CAST(TRIM("上り") AS DOUBLE)
                        ELSE NULL
                    END AS this_last3f,
                    COALESCE(
                        TRY_CAST(TRIM("2コーナー") AS DOUBLE),
                        TRY_CAST(TRIM("3コーナー") AS DOUBLE),
                        TRY_CAST(TRIM("4コーナー") AS DOUBLE)
                    ) AS corner_pos,
                    COALESCE(
                        TRY_CAST(TRIM("3コーナー") AS DOUBLE),
                        TRY_CAST(TRIM("4コーナー") AS DOUBLE)
                    ) AS corner34_pos
                FROM read_csv_auto(?, header=true, all_varchar=true)
                WHERE TRIM(COALESCE("障害区分", '')) = ''
                  AND TRIM(COALESCE("芝・ダート区分", '')) IN ('芝', 'ダート')
                  AND TRIM(COALESCE("レース日付", '')) >= ?
                  AND TRIM(COALESCE("馬名", '')) != ''
                  AND TRY_CAST(TRIM("着順") AS INTEGER) BETWEEN 1 AND 18
                  AND TRY_CAST(TRIM("馬番") AS INTEGER) BETWEEN 1 AND 18
                  AND TRY_CAST(TRIM("斤量") AS DOUBLE) > 40.0
                  AND TRY_CAST(TRIM("斤量") AS DOUBLE) <= 65.0
                  AND TRY_CAST(TRIM("単勝") AS DOUBLE) >= 1.0
                  AND TRY_CAST(TRIM("距離(m)") AS DOUBLE) >= 1000.0
            ),
            deduped AS (
                SELECT
                    rf.*,
                    lp.race_last3f,
                    lp.race_pace_diff,
                    COALESCE(co.outside_depth, 0.0) AS this_outside_depth,
                    COUNT(*) OVER (PARTITION BY rf.norm_race_id) AS head_count,
                    ROUND(
                        AVG(rf.finish_sec) OVER (PARTITION BY rf.norm_race_id), 6
                    ) AS race_mean_sec
                FROM raw_filtered rf
                LEFT JOIN laptime_ref lp ON rf.raw_race_id = lp.raw_race_id
                LEFT JOIN corner_outside_ref co
                    ON rf.raw_race_id = co.raw_race_id AND rf.horse_number = co.horse_number
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY rf.norm_race_id, rf.horse_number ORDER BY rf.finish_position ASC
                ) = 1
            ),
            per_race_base AS (
                SELECT
                    *,
                    COALESCE(
                        AVG(CASE WHEN finish_position = 1 THEN 1.0 ELSE 0.0 END) OVER (
                            PARTITION BY jockey_name
                            ORDER BY race_date ASC, norm_race_id ASC, horse_number ASC
                            ROWS BETWEEN 300 PRECEDING AND 1 PRECEDING
                        ),
                        0.07
                    ) AS jockey_prior_wr,
                    COALESCE(
                        AVG(CASE WHEN finish_position = 1 THEN 1.0 ELSE 0.0 END) OVER (
                            PARTITION BY trainer_name
                            ORDER BY race_date ASC, norm_race_id ASC, horse_number ASC
                            ROWS BETWEEN 300 PRECEDING AND 1 PRECEDING
                        ),
                        0.07
                    ) AS trainer_prior_wr,
                    CASE
                        WHEN finish_sec IS NOT NULL AND race_mean_sec IS NOT NULL
                        THEN LEAST(
                            GREATEST(
                                95.0
                                + (race_mean_sec - finish_sec) * 5.5
                                - (
                                    CAST(finish_position - 1 AS DOUBLE)
                                    / GREATEST(head_count - 1, 1)
                                ) * 12.0
                                + CASE class_code
                                    WHEN 7 THEN 8.0
                                    WHEN 6 THEN 6.0
                                    WHEN 5 THEN 4.5
                                    WHEN 4 THEN 3.0
                                    WHEN 3 THEN 1.5
                                    WHEN 2 THEN 0.0
                                    WHEN 1 THEN -2.0
                                    ELSE -4.0
                                  END,
                                50.0
                            ),
                            135.0
                        )
                        ELSE NULL
                    END AS this_speed_fig,
                    CASE
                        WHEN corner_pos IS NOT NULL AND head_count > 0
                        THEN corner_pos / CAST(head_count AS DOUBLE)
                        ELSE NULL
                    END AS this_pos_ratio,
                    CASE
                        WHEN race_last3f IS NOT NULL AND this_last3f IS NOT NULL
                        THEN race_last3f - this_last3f
                        ELSE NULL
                    END AS this_closing_diff,
                    CASE
                        WHEN corner34_pos IS NOT NULL AND head_count > 1
                        THEN (corner34_pos - CAST(finish_position AS DOUBLE))
                             / CAST(head_count - 1 AS DOUBLE)
                        ELSE NULL
                    END AS this_corner_gain,
                    CASE
                        WHEN this_last3f IS NOT NULL AND head_count >= 2
                        THEN ROUND(
                            LEAST(
                                GREATEST(
                                    CAST(head_count - RANK() OVER (
                                        PARTITION BY norm_race_id
                                        ORDER BY COALESCE(this_last3f, 999.0) ASC
                                    ) AS DOUBLE) / CAST(GREATEST(head_count - 1, 1) AS DOUBLE),
                                    0.0
                                ),
                                1.0
                            ),
                            4
                        )
                        ELSE NULL
                    END AS this_last3f_rank_pct,
                    CASE
                        WHEN this_last3f IS NOT NULL
                        THEN CASE
                            WHEN RANK() OVER (
                                PARTITION BY norm_race_id
                                ORDER BY COALESCE(this_last3f, 999.0) ASC
                            ) <= 2 THEN 1.0 ELSE 0.0
                        END
                        ELSE NULL
                    END AS this_top2_last3f_flag
                FROM deduped
            ),
            per_race_perf AS (
                SELECT
                    *,
                    CASE
                        WHEN race_pace_diff IS NOT NULL AND race_pace_diff <= -0.8
                             AND this_speed_fig IS NOT NULL
                        THEN this_speed_fig - 90.0
                        ELSE NULL
                    END AS this_high_pace_perf,
                    CASE
                        WHEN race_pace_diff IS NOT NULL AND race_pace_diff >= 0.5
                             AND this_speed_fig IS NOT NULL
                        THEN this_speed_fig - 90.0
                        ELSE NULL
                    END AS this_slow_pace_perf
                FROM per_race_base
            ),
            causal_window AS (
                SELECT
                    raw_race_id,
                    norm_race_id AS race_id,
                    race_date,
                    race_dt,
                    head_count,
                    race_name,
                    course,
                    track_condition,
                    CASE
                        WHEN bracket_raw BETWEEN 1 AND 8 THEN bracket_raw
                        ELSE 0
                    END AS bracket_number,
                    horse_number,
                    horse_name,
                    jockey_name,
                    weight_carried,
                    odds,
                    horse_weight,
                    horse_weight_diff,
                    ROUND(
                        LEAST(
                            GREATEST(
                                COALESCE(
                                    AVG(this_last3f) OVER (
                                        PARTITION BY horse_name
                                        ORDER BY race_date ASC, norm_race_id ASC
                                        ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
                                    ),
                                    35.5
                                ),
                                31.0
                            ),
                            44.5
                        ),
                        2
                    ) AS last_3f_avg,
                    ROUND(
                        LEAST(
                            GREATEST(
                                COALESCE(
                                    AVG(this_speed_fig) OVER (
                                        PARTITION BY horse_name
                                        ORDER BY race_date ASC, norm_race_id ASC
                                        ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
                                    ),
                                    88.0
                                ),
                                50.0
                            ),
                            130.0
                        ),
                        2
                    ) AS speed_index,
                    COALESCE(
                        AVG(this_pos_ratio) OVER (
                            PARTITION BY horse_name
                            ORDER BY race_date ASC, norm_race_id ASC
                            ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
                        ),
                        0.55
                    ) AS avg_prior_pos_ratio,
                    COUNT(this_speed_fig) OVER (
                        PARTITION BY horse_name
                        ORDER BY race_date ASC, norm_race_id ASC
                        ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
                    ) AS prior_starts,
                    LAG(finish_position, 1) OVER (
                        PARTITION BY horse_name
                        ORDER BY race_date ASC, norm_race_id ASC
                    ) AS prev_finish,
                    LAG(race_dt, 1) OVER (
                        PARTITION BY horse_name
                        ORDER BY race_date ASC, norm_race_id ASC
                    ) AS prev_race_dt,
                    ROUND(
                        COALESCE(
                            AVG(this_speed_fig - 90.0) OVER (
                                PARTITION BY horse_name, surface_short
                                ORDER BY race_date ASC, norm_race_id ASC
                                ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
                            ),
                            0.0
                        ),
                        3
                    ) AS surface_aptitude_index,
                    ROUND(
                        COALESCE(
                            AVG(this_speed_fig - 90.0) OVER (
                                PARTITION BY horse_name, dist_bucket
                                ORDER BY race_date ASC, norm_race_id ASC
                                ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
                            ),
                            0.0
                        ),
                        3
                    ) AS distance_aptitude_index,
                    ROUND(LEAST(GREATEST(jockey_prior_wr, 0.0), 1.0), 4) AS jockey_win_rate,
                    ROUND(LEAST(GREATEST(trainer_prior_wr, 0.0), 1.0), 4) AS trainer_win_rate,
                    ROUND(
                        LEAST(
                            GREATEST(
                                COALESCE(
                                    AVG(this_closing_diff) OVER (
                                        PARTITION BY horse_name
                                        ORDER BY race_date ASC, norm_race_id ASC
                                        ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
                                    ),
                                    0.0
                                ),
                                -5.0
                            ),
                            5.0
                        ),
                        3
                    ) AS closing_kick_index,
                    ROUND(
                        LEAST(
                            GREATEST(
                                COALESCE(
                                    AVG(this_high_pace_perf) OVER (
                                        PARTITION BY horse_name
                                        ORDER BY race_date ASC, norm_race_id ASC
                                        ROWS BETWEEN 8 PRECEDING AND 1 PRECEDING
                                    ),
                                    0.0
                                ),
                                -30.0
                            ),
                            30.0
                        ),
                        3
                    ) AS high_pace_aptitude,
                    ROUND(
                        LEAST(
                            GREATEST(
                                COALESCE(
                                    AVG(this_slow_pace_perf) OVER (
                                        PARTITION BY horse_name
                                        ORDER BY race_date ASC, norm_race_id ASC
                                        ROWS BETWEEN 8 PRECEDING AND 1 PRECEDING
                                    ),
                                    0.0
                                ),
                                -30.0
                            ),
                            30.0
                        ),
                        3
                    ) AS slow_pace_aptitude,
                    ROUND(
                        LEAST(
                            GREATEST(
                                COALESCE(
                                    AVG(this_corner_gain) OVER (
                                        PARTITION BY horse_name
                                        ORDER BY race_date ASC, norm_race_id ASC
                                        ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
                                    ),
                                    0.0
                                ),
                                -1.0
                            ),
                            1.0
                        ),
                        4
                    ) AS corner_gain_index,
                    ROUND(
                        LEAST(
                            GREATEST(
                                COALESCE(
                                    LAG(this_outside_depth, 1) OVER (
                                        PARTITION BY horse_name
                                        ORDER BY race_date ASC, norm_race_id ASC
                                    ),
                                    0.0
                                ),
                                0.0
                            ),
                            6.0
                        ),
                        2
                    ) AS prev_outside_loss,
                    ROUND(
                        LEAST(
                            GREATEST(
                                jockey_prior_wr
                                - COALESCE(
                                    LAG(jockey_prior_wr, 1) OVER (
                                        PARTITION BY horse_name
                                        ORDER BY race_date ASC, norm_race_id ASC
                                    ),
                                    jockey_prior_wr
                                ),
                                -1.0
                            ),
                            1.0
                        ),
                        4
                    ) AS jockey_win_rate_delta,
                    ROUND(
                        LEAST(
                            GREATEST(
                                dist_m
                                - COALESCE(
                                    LAG(dist_m, 1) OVER (
                                        PARTITION BY horse_name
                                        ORDER BY race_date ASC, norm_race_id ASC
                                    ),
                                    dist_m
                                ),
                                -2400.0
                            ),
                            2400.0
                        ),
                        1
                    ) AS distance_change_m,
                    ROUND(
                        CAST(
                            COALESCE(
                                LAG(class_code, 1) OVER (
                                    PARTITION BY horse_name
                                    ORDER BY race_date ASC, norm_race_id ASC
                                ),
                                class_code
                            ) - class_code AS DOUBLE
                        ),
                        2
                    ) AS prev_class_diff,
                    ROUND(
                        COALESCE(
                            LAG(this_last3f_rank_pct, 1) OVER (
                                PARTITION BY horse_name
                                ORDER BY race_date ASC, norm_race_id ASC
                            ),
                            0.5
                        ),
                        4
                    ) AS prev_last3f_rank_pct,
                    ROUND(
                        (
                            COALESCE(
                                SUM(this_top2_last3f_flag) OVER (
                                    PARTITION BY horse_name
                                    ORDER BY race_date ASC, norm_race_id ASC
                                    ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING
                                ),
                                0.0
                            ) + 0.15
                        ) / (
                            CAST(
                                COUNT(this_top2_last3f_flag) OVER (
                                    PARTITION BY horse_name
                                    ORDER BY race_date ASC, norm_race_id ASC
                                    ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING
                                ) AS DOUBLE
                            ) + 1.0
                        ),
                        4
                    ) AS recent3_top2_last3f_rate,
                    sex_age,
                    finish_position
                FROM per_race_perf
            )
            SELECT * FROM causal_window
            """,  # noqa: S608
            [str(raw_csv_path), lookback_date],
        )

        conn.execute(
            """
            CREATE TEMP TABLE selected_race_bridge AS
            SELECT DISTINCT c.race_id, c.raw_race_id
            FROM causal_all c
            INNER JOIN (
                SELECT DISTINCT race_id
                FROM causal_all
                WHERE race_date >= ?
                  AND head_count >= 6
                ORDER BY race_id DESC
                LIMIT ?
            ) s ON c.race_id = s.race_id
            """,
            [target_since_date, max_races],
        )

        conn.execute(
            """
            CREATE TEMP TABLE prepared_jra AS
            SELECT
                c.race_id,
                c.race_name,
                c.course,
                c.track_condition,
                c.horse_number,
                c.horse_name,
                c.jockey_name,
                c.weight_carried,
                c.odds,
                c.last_3f_avg,
                c.speed_index,
                CASE
                    WHEN c.avg_prior_pos_ratio <= 0.18 THEN 'escape'
                    WHEN c.avg_prior_pos_ratio <= 0.42 THEN 'lead'
                    WHEN c.avg_prior_pos_ratio <= 0.72 THEN 'stalk'
                    ELSE 'closer'
                END AS running_style,
                c.sex_age || ' / 直近' || CAST(c.prior_starts AS VARCHAR) || '戦'
                    || CASE
                        WHEN c.prev_finish IS NOT NULL
                        THEN ' / 前走' || CAST(c.prev_finish AS VARCHAR) || '着'
                        ELSE ' / 初出走'
                       END AS qualitative_note,
                c.finish_position,
                c.bracket_number,
                c.horse_weight,
                c.horse_weight_diff,
                LEAST(
                    GREATEST(
                        CASE
                            WHEN c.prev_race_dt IS NOT NULL AND c.race_dt IS NOT NULL
                            THEN DATE_DIFF('day', c.prev_race_dt, c.race_dt)
                            ELSE 45
                        END,
                        0
                    ),
                    1500
                ) AS days_since_last_race,
                c.surface_aptitude_index,
                c.distance_aptitude_index,
                c.jockey_win_rate,
                c.trainer_win_rate,
                c.closing_kick_index,
                c.high_pace_aptitude,
                c.slow_pace_aptitude,
                c.corner_gain_index,
                c.prev_outside_loss,
                c.jockey_win_rate_delta,
                c.distance_change_m,
                c.prev_class_diff,
                c.prev_last3f_rank_pct,
                c.recent3_top2_last3f_rate
            FROM causal_all c
            INNER JOIN (
                SELECT DISTINCT race_id FROM selected_race_bridge
            ) s ON c.race_id = s.race_id
            ORDER BY c.race_id ASC, c.horse_number ASC
            """
        )

        stats_row = conn.execute(
            "SELECT COUNT(DISTINCT race_id), COUNT(*) FROM prepared_jra"
        ).fetchone()
        race_count = int(stats_row[0]) if stats_row else 0
        runner_count = int(stats_row[1]) if stats_row else 0

        lap_cnt_row = conn.execute(
            """
            SELECT COUNT(DISTINCT sb.race_id)
            FROM selected_race_bridge sb
            INNER JOIN laptime_ref lp ON sb.raw_race_id = lp.raw_race_id
            """
        ).fetchone()
        laptime_matched = int(lap_cnt_row[0]) if lap_cnt_row else 0

        cor_cnt_row = conn.execute(
            """
            SELECT COUNT(DISTINCT sb.race_id)
            FROM selected_race_bridge sb
            INNER JOIN corner_race_ids_ref cr ON sb.raw_race_id = cr.raw_race_id
            """
        ).fetchone()
        corner_matched = int(cor_cnt_row[0]) if cor_cnt_row else 0

        escaped_out = str(output_csv_path).replace("'", "''")
        conn.execute(f"COPY prepared_jra TO '{escaped_out}' (HEADER, DELIMITER ',')")
        selected_race_ids = {
            str(r[0]) for r in conn.execute("SELECT DISTINCT race_id FROM prepared_jra").fetchall()
        }
    finally:
        conn.close()

    payout_races = 0
    payout_rows = 0
    resolved_odds = (
        odds_csv_path if odds_csv_path is not None else find_kaggle_jra_odds_csv(raw_csv_path)
    )
    if (
        resolved_odds is not None
        and resolved_odds.exists()
        and output_payout_csv_path is not None
        and selected_race_ids
    ):
        payout_races, payout_rows = extract_kaggle_jra_payouts(
            raw_race_csv_path=raw_csv_path,
            raw_odds_csv_path=resolved_odds,
            output_payout_csv_path=output_payout_csv_path,
            target_race_ids=selected_race_ids,
            since_date=target_since_date,
        )

    return KaggleImportSummary(
        raw_csv_path=str(raw_csv_path),
        output_csv_path=str(output_csv_path),
        since_date=target_since_date,
        imported_races=race_count,
        imported_runners=runner_count,
        imported_payout_races=payout_races,
        imported_payout_rows=payout_rows,
        laptime_matched_races=laptime_matched,
        corner_matched_races=corner_matched,
    )


def backfill_kaggle_last3f_ranks_in_db(
    repository: RaceDataRepository,
    raw_csv_path: Path,
    lookback_date: str = "2017-01-01",
) -> int:
    """生 Kaggle CSV の『上り』カラムから既登録レースの上がり順位2特徴量を補完する。"""
    if not raw_csv_path.exists():
        return 0
    conn = duckdb.connect(":memory:")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            patch_csv = Path(tmpdir) / "kaggle_last3f_patch.csv"
            escaped_patch = str(patch_csv).replace("'", "''")
            conn.execute(
                """
                CREATE TEMP TABLE tmp_kag_3f AS
                WITH raw_filtered AS (
                    SELECT
                        TRIM(COALESCE("レース日付", '')) AS race_date,
                        REPLACE(TRIM("レース日付"), '-', '')
                            || LPAD(TRIM("競馬場コード"), 2, '0')
                            || LPAD(TRIM("レース番号"), 2, '0') AS race_id,
                        TRY_CAST(TRIM("馬番") AS INTEGER) AS horse_number,
                        TRIM("馬名") AS horse_name,
                        TRY_CAST(TRIM("着順") AS INTEGER) AS finish_position,
                        CASE
                            WHEN TRY_CAST(TRIM("上り") AS DOUBLE) BETWEEN 31.0 AND 44.5
                            THEN TRY_CAST(TRIM("上り") AS DOUBLE)
                            ELSE NULL
                        END AS this_last3f
                    FROM read_csv_auto(?, header=true, all_varchar=true)
                    WHERE TRIM(COALESCE("障害区分", '')) = ''
                      AND TRIM(COALESCE("芝・ダート区分", '')) IN ('芝', 'ダート')
                      AND TRIM(COALESCE("レース日付", '')) >= ?
                      AND TRIM(COALESCE("馬名", '')) != ''
                      AND TRY_CAST(TRIM("着順") AS INTEGER) BETWEEN 1 AND 18
                      AND TRY_CAST(TRIM("馬番") AS INTEGER) BETWEEN 1 AND 18
                ),
                deduped AS (
                    SELECT
                        *,
                        COUNT(*) OVER (PARTITION BY race_id) AS head_count
                    FROM raw_filtered
                    QUALIFY ROW_NUMBER() OVER (
                        PARTITION BY race_id, horse_number ORDER BY finish_position ASC
                    ) = 1
                ),
                per_race AS (
                    SELECT
                        race_id,
                        race_date,
                        horse_number,
                        horse_name,
                        CASE
                            WHEN this_last3f IS NOT NULL AND head_count >= 2
                            THEN ROUND(
                                LEAST(
                                    GREATEST(
                                        CAST(head_count - RANK() OVER (
                                            PARTITION BY race_id
                                            ORDER BY COALESCE(this_last3f, 999.0) ASC
                                        ) AS DOUBLE) / CAST(GREATEST(head_count - 1, 1) AS DOUBLE),
                                        0.0
                                    ),
                                    1.0
                                ),
                                4
                            )
                            ELSE NULL
                        END AS this_last3f_rank_pct,
                        CASE
                            WHEN this_last3f IS NOT NULL
                            THEN CASE
                                WHEN RANK() OVER (
                                    PARTITION BY race_id
                                    ORDER BY COALESCE(this_last3f, 999.0) ASC
                                ) <= 2 THEN 1.0 ELSE 0.0
                            END
                            ELSE NULL
                        END AS this_top2_last3f_flag
                    FROM deduped
                )
                SELECT
                    race_id,
                    horse_number,
                    ROUND(
                        COALESCE(
                            LAG(this_last3f_rank_pct, 1) OVER (
                                PARTITION BY horse_name
                                ORDER BY race_date ASC, race_id ASC
                            ),
                            0.5
                        ),
                        4
                    ) AS prev_last3f_rank_pct,
                    ROUND(
                        (
                            COALESCE(
                                SUM(this_top2_last3f_flag) OVER (
                                    PARTITION BY horse_name
                                    ORDER BY race_date ASC, race_id ASC
                                    ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING
                                ),
                                0.0
                            ) + 0.15
                        ) / (
                            CAST(
                                COUNT(this_top2_last3f_flag) OVER (
                                    PARTITION BY horse_name
                                    ORDER BY race_date ASC, race_id ASC
                                    ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING
                                ) AS DOUBLE
                            ) + 1.0
                        ),
                        4
                    ) AS recent3_top2_last3f_rate
                FROM per_race
                """,
                [str(raw_csv_path), lookback_date],
            )
            conn.execute(f"COPY tmp_kag_3f TO '{escaped_patch}' (HEADER, DELIMITER ',')")
            return repository.update_last3f_ranks_from_csv(patch_csv)
    finally:
        conn.close()
