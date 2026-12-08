"""Kaggle JRA 過去レースデータセットの自動取得およびリーク防止ドメイン特徴量変換パイプライン。

当該レースの走破タイム・上がり3F・通過順・着順を説明変数に一切混入させないよう、
DuckDB のウィンドウ関数 (PRECEDING) を用いて厳密に当該レースより前の履歴のみから
スピード指数・平均上がり3F・脚質・休養日数・芝ダ適性・距離適性・騎手/調教師勝率を算出する。
"""

from __future__ import annotations

import csv
from pathlib import Path

import duckdb

from keiba_ai.ml.exotic import format_combination_key
from keiba_ai.schemas import KaggleImportSummary, RacePayoutRecord

DEFAULT_KAGGLE_DATASET = "takamotoki/jra-horse-racing-dataset"
DEFAULT_RAW_FILENAME = "19860105-20210731_race_result.csv"
DEFAULT_ODDS_FILENAME = "19860105-20210731_odds.csv"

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
) -> KaggleImportSummary:
    """生 JRA CSV からリークなしの19次元相当ドメイン特徴量（および任意の確定払戻CSV）を生成する。"""
    if max_races < 2:
        raise ValueError("max_races は 2 以上で指定してください。")

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(":memory:")
    try:
        desc = conn.execute(
            "DESCRIBE SELECT * FROM read_csv_auto(?, header=true, all_varchar=true)",
            [str(raw_csv_path)],
        ).fetchall()
        raw_cols = {str(r[0]) for r in desc}

        def _col_or_null(col_ja: str) -> str:
            return f'"{col_ja}"' if col_ja in raw_cols else "NULL"

        raw_id_col = _col_or_null("レースID")
        bracket_col = _col_or_null("枠番")
        trainer_col = _col_or_null("調教師")
        hw_col = _col_or_null("馬体重")
        hwd_col = _col_or_null("場体重増減")

        conn.execute(
            f"""
            CREATE TEMP TABLE prepared_jra AS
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
                        NULLIF(TRIM("競争条件"), ''),
                        'JRAレース'
                    ) AS race_name,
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
                    ) AS corner_pos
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
                    *,
                    COUNT(*) OVER (PARTITION BY norm_race_id) AS head_count,
                    ROUND(AVG(finish_sec) OVER (PARTITION BY norm_race_id), 6) AS race_mean_sec
                FROM raw_filtered
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY norm_race_id, horse_number ORDER BY finish_position ASC
                ) = 1
            ),
            per_race_perf AS (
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
                                ) * 12.0,
                                50.0
                            ),
                            130.0
                        )
                        ELSE NULL
                    END AS this_speed_fig,
                    CASE
                        WHEN corner_pos IS NOT NULL AND head_count > 0
                        THEN corner_pos / CAST(head_count AS DOUBLE)
                        ELSE NULL
                    END AS this_pos_ratio
                FROM deduped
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
                    sex_age,
                    finish_position
                FROM per_race_perf
            ),
            selected_races AS (
                SELECT DISTINCT race_id
                FROM causal_window
                WHERE race_date >= ?
                  AND head_count >= 6
                ORDER BY race_id DESC
                LIMIT ?
            )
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
                c.trainer_win_rate
            FROM causal_window c
            INNER JOIN selected_races s ON c.race_id = s.race_id
            ORDER BY c.race_id ASC, c.horse_number ASC
            """,
            [str(raw_csv_path), lookback_date, target_since_date, max_races],
        )

        stats_row = conn.execute(
            "SELECT COUNT(DISTINCT race_id), COUNT(*) FROM prepared_jra"
        ).fetchone()
        race_count = int(stats_row[0]) if stats_row else 0
        runner_count = int(stats_row[1]) if stats_row else 0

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
    )
