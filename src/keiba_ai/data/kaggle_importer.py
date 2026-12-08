"""Kaggle JRA 過去レースデータセットの自動取得およびリーク防止特徴量変換パイプライン。

当該レースの走破タイム・上がり3F・通過順を説明変数に混入させないよう、
DuckDB のウィンドウ関数 (ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) を用いて
厳密に当該レースより前（t-5 〜 t-1 走）の履歴のみからスピード指数・平均上がり3F・脚質を算出する。
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from keiba_ai.schemas import KaggleImportSummary

DEFAULT_KAGGLE_DATASET = "takamotoki/jra-horse-racing-dataset"
DEFAULT_RAW_FILENAME = "19860105-20210731_race_result.csv"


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
    lookback_date: str = "2018-01-01",
    target_since_date: str = "2020-01-01",
    max_races: int = 2000,
) -> KaggleImportSummary:
    """生 JRA CSV からリークなしの過去5走集約特徴量を生成し、標準スキーマ CSV へ出力する。"""
    if max_races < 2:
        raise ValueError("max_races は 2 以上で指定してください。")

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(":memory:")
    try:
        conn.execute(
            """
            CREATE TEMP TABLE prepared_jra AS
            WITH raw_filtered AS (
                SELECT
                    TRIM(COALESCE("レース日付", '')) AS race_date,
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
                    COALESCE(NULLIF(TRIM("馬場状態1"), ''), '良') AS track_condition,
                    TRY_CAST(TRIM("馬番") AS INTEGER) AS horse_number,
                    TRIM("馬名") AS horse_name,
                    COALESCE(NULLIF(TRIM("騎手"), ''), '不明') AS jockey_name,
                    TRY_CAST(TRIM("斤量") AS DOUBLE) AS weight_carried,
                    TRY_CAST(TRIM("単勝") AS DOUBLE) AS odds,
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
                    ) AS jockey_prior_win_rate,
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
                    norm_race_id AS race_id,
                    race_date,
                    head_count,
                    race_name,
                    course,
                    track_condition,
                    horse_number,
                    horse_name,
                    jockey_name,
                    weight_carried,
                    odds,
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
                                ) + (jockey_prior_win_rate - 0.07) * 25.0,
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
                c.sex_age || ' / 過去5走内' || CAST(c.prior_starts AS VARCHAR) || '戦'
                    || CASE
                        WHEN c.prev_finish IS NOT NULL
                        THEN ' / 前走' || CAST(c.prev_finish AS VARCHAR) || '着'
                        ELSE ' / 初出走'
                       END AS qualitative_note,
                c.finish_position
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
    finally:
        conn.close()

    return KaggleImportSummary(
        raw_csv_path=str(raw_csv_path),
        output_csv_path=str(output_csv_path),
        since_date=target_since_date,
        imported_races=race_count,
        imported_runners=runner_count,
    )
