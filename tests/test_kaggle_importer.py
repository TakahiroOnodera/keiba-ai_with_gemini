"""Kaggle JRA データセット変換パイプラインのリーク防止不変性および一括学習テスト。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from keiba_ai.__main__ import run_cli
from keiba_ai.data.kaggle_importer import (
    parse_corner_outside_depths,
    prepare_kaggle_jra_dataset,
)

_RAW_HEADERS = [
    "レース日付",
    "競馬場コード",
    "競馬場名",
    "レース番号",
    "競争条件",
    "レース名",
    "障害区分",
    "芝・ダート区分",
    "距離(m)",
    "馬場状態1",
    "着順",
    "枠番",
    "馬番",
    "馬名",
    "性別",
    "馬齢",
    "斤量",
    "騎手",
    "調教師",
    "馬体重",
    "場体重増減",
    "タイム",
    "2コーナー",
    "3コーナー",
    "4コーナー",
    "上り",
    "単勝",
]


def _write_synthetic_kaggle_raw_csv(
    csv_path: Path,
    final_race_hero_time: str = "1:58.0",
    final_race_hero_last3f: str = "33.1",
) -> None:
    """同一馬が複数レースに出走する擬似 Kaggle 生 CSV を生成する。"""
    dates = ["2020-01-05", "2020-03-01", "2020-05-01", "2020-07-01"]
    rows: list[list[str]] = []

    for r_idx, r_date in enumerate(dates):
        for h_num in range(1, 7):
            h_name = f"テストホース{h_num}"
            is_last_hero = r_idx == 3 and h_num == 1
            f_time = final_race_hero_time if is_last_hero else f"2:00.{h_num}"
            last3f = final_race_hero_last3f if is_last_hero else f"34.{h_num}"
            pos = 1 if h_num == 1 else h_num
            odds = "3.5" if h_num == 1 else f"{h_num * 3.0:.1f}"
            rows.append(
                [
                    r_date,
                    "06",
                    "中山",
                    "11",
                    "オープン",
                    f"検証レース{r_idx + 1}",
                    "",
                    "芝",
                    "2000",
                    "良",
                    str(pos),
                    str(h_num),
                    str(h_num),
                    h_name,
                    "牡",
                    "4",
                    "57",
                    f"騎手{h_num}",
                    f"調教師{h_num}",
                    str(470 + h_num * 4),
                    str(-2 if h_num % 2 == 0 else 4),
                    f_time,
                    str(h_num),
                    str(h_num),
                    str(h_num),
                    last3f,
                    odds,
                ]
            )

    with csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(_RAW_HEADERS)
        writer.writerows(rows)


def test_kaggle_etl_strictly_prevents_target_leakage(tmp_path: Path) -> None:
    """当該レースのタイム・上がり3Fを改変しても当該レースの特徴量が一切変化しない（ゼロリーク）ことを検証する。"""
    raw_a = tmp_path / "raw_a.csv"
    raw_b = tmp_path / "raw_b.csv"
    out_a = tmp_path / "out_a.csv"
    out_b = tmp_path / "out_b.csv"

    # 最終レース (2020-07-01) の1番の走破タイム・上がりだけを極端に変化させる
    _write_synthetic_kaggle_raw_csv(
        raw_a, final_race_hero_time="1:55.0", final_race_hero_last3f="32.0"
    )
    _write_synthetic_kaggle_raw_csv(
        raw_b, final_race_hero_time="2:09.9", final_race_hero_last3f="42.5"
    )

    summary_a = prepare_kaggle_jra_dataset(
        raw_a, out_a, lookback_date="2020-01-01", target_since_date="2020-03-01", max_races=10
    )
    prepare_kaggle_jra_dataset(
        raw_b, out_b, lookback_date="2020-01-01", target_since_date="2020-03-01", max_races=10
    )
    assert summary_a.imported_races == 3
    assert summary_a.imported_runners == 18

    with out_a.open("r", encoding="utf-8") as fa, out_b.open("r", encoding="utf-8") as fb:
        rows_a = list(csv.DictReader(fa))
        rows_b = list(csv.DictReader(fb))

    # 最終レースにおける全特徴量が完全に一致（当該レースのタイム・上がりが一切リークしていない）
    hero_a = [r for r in rows_a if r["race_id"] == "202007010611" and r["horse_number"] == "1"][0]
    hero_b = [r for r in rows_b if r["race_id"] == "202007010611" and r["horse_number"] == "1"][0]
    assert hero_a["speed_index"] == hero_b["speed_index"]
    assert hero_a["last_3f_avg"] == hero_b["last_3f_avg"]
    assert hero_a["running_style"] == hero_b["running_style"]
    assert hero_a["surface_aptitude_index"] == hero_b["surface_aptitude_index"]
    assert hero_a["distance_aptitude_index"] == hero_b["distance_aptitude_index"]
    assert hero_a["jockey_win_rate"] == hero_b["jockey_win_rate"]
    assert hero_a["trainer_win_rate"] == hero_b["trainer_win_rate"]
    # 2020-05-01 から 2020-07-01 までの正確な休養日数 (61日) が算出されていること
    assert hero_a["days_since_last_race"] == "61"


def test_cli_import_kaggle_train_and_out_of_sample_backtest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """import-kaggle -> train (--skip-ingest) -> backtest (--split val) の一貫フローを検証する。"""
    raw_csv = tmp_path / "raw_jra.csv"
    out_csv = tmp_path / "prepared_jra.csv"
    db_path = tmp_path / "kaggle_test.duckdb"
    model_path = tmp_path / "kaggle_lgbm.txt"

    _write_synthetic_kaggle_raw_csv(raw_csv)
    monkeypatch.setenv("KEIBA_DUCKDB_PATH", str(db_path))

    imp_res = json.loads(
        run_cli(
            [
                "import-kaggle",
                "--raw-csv",
                str(raw_csv),
                "--out-csv",
                str(out_csv),
                "--lookback-date",
                "2020-01-01",
                "--since-date",
                "2020-01-01",
                "--max-races",
                "10",
            ]
        )
    )
    assert imp_res["imported_races"] == 4

    tr_res = json.loads(
        run_cli(
            [
                "train",
                "--skip-ingest",
                "--model-out",
                str(model_path),
                "--rounds",
                "15",
            ]
        )
    )
    assert tr_res["num_train_races"] == 3
    assert tr_res["num_val_races"] == 1

    bt_res = json.loads(
        run_cli(
            [
                "backtest",
                "--skip-ingest",
                "--model-file",
                str(model_path),
                "--split",
                "val",
                "--strategy",
                "flat",
            ]
        )
    )
    assert bt_res["total_races"] == 1

    fi_res = json.loads(run_cli(["feature-importance", "--model-file", str(model_path)]))
    assert fi_res["is_trained"] is True
    assert len(fi_res["features"]) == 34


def test_kaggle_import_with_odds_payout_extraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """レースID付きの Kaggle 生 CSV と odds CSV の自動突合・確定払戻正規化取込を検証する。"""
    raw_csv = tmp_path / "19860105-20210731_race_result.csv"
    odds_csv = tmp_path / "19860105-20210731_odds.csv"
    out_csv = tmp_path / "prepared.csv"
    out_payouts = tmp_path / "payouts.csv"
    db_path = tmp_path / "payout_join.duckdb"

    dates = [("202101010611", "2021-01-05"), ("202102010611", "2021-02-01")]
    headers = ["レースID", *_RAW_HEADERS]
    race_rows: list[list[str]] = []
    odds_rows: list[list[str]] = []

    for raw_rid, r_date in dates:
        for h_num in range(1, 7):
            race_rows.append(
                [
                    raw_rid,
                    r_date,
                    "06",
                    "中山",
                    "11",
                    "オープン",
                    "払戻検証S",
                    "",
                    "芝",
                    "2000",
                    "良",
                    str(h_num),
                    str(h_num),
                    str(h_num),
                    f"ホース{h_num}",
                    "牡",
                    "4",
                    "57",
                    f"騎手{h_num}",
                    f"調教師{h_num}",
                    "480",
                    "0",
                    f"2:00.{h_num}",
                    str(h_num),
                    str(h_num),
                    str(h_num),
                    f"34.{h_num}",
                    f"{h_num * 2.5:.1f}",
                ]
            )
        # 馬連は逆順 (2, 1) で格納し、正規化後に "1-2" になることを検証
        odds_rows.append([raw_rid, "1", "250", "1", "1", "130", "2", "180", "2", "1", "620"])

    with raw_csv.open("w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(headers)
        w.writerows(race_rows)

    with odds_csv.open("w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "レースID",
                "単勝1_馬番",
                "単勝1_オッズ",
                "単勝1_人気",
                "複勝1_馬番",
                "複勝1_オッズ",
                "複勝2_馬番",
                "複勝2_オッズ",
                "馬連1_組合せ1",
                "馬連1_組合せ2",
                "馬連1_オッズ",
            ]
        )
        w.writerows(odds_rows)

    monkeypatch.setenv("KEIBA_DUCKDB_PATH", str(db_path))
    imp_res = json.loads(
        run_cli(
            [
                "import-kaggle",
                "--raw-csv",
                str(raw_csv),
                "--out-csv",
                str(out_csv),
                "--out-payouts-csv",
                str(out_payouts),
                "--lookback-date",
                "2021-01-01",
                "--since-date",
                "2021-01-01",
                "--max-races",
                "10",
            ]
        )
    )
    assert imp_res["imported_races"] == 2
    assert imp_res["imported_payout_races"] == 2
    assert imp_res["imported_payout_rows"] == 8  # 各R: 単勝1 + 複勝2 + 馬連1 = 4件 × 2R

    bte_res = json.loads(
        run_cli(["backtest-exotic", "--skip-ingest", "--split", "all", "--min-ev", "0.5"])
    )
    assert bte_res["payout_matched_races"] == 2


def test_laptime_and_corner_formation_zero_leakage_and_odd_distance_norm(
    tmp_path: Path,
) -> None:
    """ラップ・通過順隊列特徴量の抽出、奇数100m距離正規化、およびゼロリーク不変性を検証する。"""
    # JRA 公式コーナー隊列の並走外回し深度パース検証
    depths = parse_corner_outside_depths("(*1,2)4(3,7)-8-(6,11,10,5)9")
    assert depths[1] == 0
    assert depths[2] == 1
    assert depths[6] == 0
    assert depths[11] == 1
    assert depths[10] == 2
    assert depths[5] == 3

    headers = ["レースID", *_RAW_HEADERS]
    races = [
        ("202101010611", "2021-01-05"),
        ("202102010611", "2021-03-01"),
        ("202103010611", "2021-05-01"),
    ]

    def _build_fixture(dir_path: Path, final_lap_last3f: str, final_c4: str) -> Path:
        dir_path.mkdir(parents=True, exist_ok=True)
        rr_path = dir_path / "19860105-20210731_race_result.csv"
        lp_path = dir_path / "19860105-20210731_laptime.csv"
        cp_path = dir_path / "20020615-20210731_corner_passing_order.csv"

        rr_rows: list[list[str]] = []
        lp_rows: list[list[str]] = []
        cp_rows: list[list[str]] = []

        for idx, (raw_rid, r_date) in enumerate(races):
            for h_num in range(1, 7):
                # 1番は4角5番手から1着へ差し切る設定
                c34 = "5" if h_num == 1 else str(h_num)
                last3f = "33.8" if h_num == 1 else f"35.{h_num}"
                rr_rows.append(
                    [
                        raw_rid,
                        r_date,
                        "06",
                        "中山",
                        "11",
                        "オープン",
                        "展開検証S",
                        "",
                        "芝",
                        "1700" if idx == 0 else "2000",
                        "良",
                        str(h_num),
                        str(h_num),
                        str(h_num),
                        f"展開馬{h_num}",
                        "牡",
                        "4",
                        "57",
                        f"騎手{h_num}",
                        f"調教師{h_num}",
                        "480",
                        "0",
                        f"1:59.{h_num}",
                        c34,
                        c34,
                        c34,
                        last3f,
                        f"{h_num * 3.0:.1f}",
                    ]
                )
            if idx == 0:
                # 奇数100m距離(1700m): ラップ1=7.0秒, 前半29.5(600m換算35.4) - 上がり38.0 = -2.6
                lp_rows.append([raw_rid, "7.0", "29.5", "38.0"])
                cp_rows.append([raw_rid, "(2,3,4)(5,6,1)", "(2,3,4)(5,6,1)"])
            elif idx == 1:
                # スロー瞬発戦: 前半36.8秒 - 上がり34.8秒 = +2.0 (後傾スロー), 1番は4頭目大外回し
                lp_rows.append([raw_rid, "12.5", "36.8", "34.8"])
                cp_rows.append([raw_rid, "(2,3)(4,5,6,1)", "(2,3)(4,5,6,1)"])
            else:
                lp_rows.append([raw_rid, "12.0", "35.0", final_lap_last3f])
                cp_rows.append([raw_rid, final_c4, final_c4])

        with rr_path.open("w", encoding="utf-8", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(headers)
            w.writerows(rr_rows)
        with lp_path.open("w", encoding="utf-8", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["レースID", "ラップタイム1", "前半3ハロン", "上がり3ハロン"])
            w.writerows(lp_rows)
        with cp_path.open("w", encoding="utf-8", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["レースID", "3コーナー", "4コーナー"])
            w.writerows(cp_rows)

        out_path = dir_path / "out.csv"
        summary = prepare_kaggle_jra_dataset(
            rr_path,
            out_path,
            lookback_date="2021-01-01",
            target_since_date="2021-01-01",
            max_races=10,
        )
        assert summary.laptime_matched_races == 3
        assert summary.corner_matched_races == 3
        return out_path

    out_a = _build_fixture(tmp_path / "case_a", "33.5", "1,2,3,4,5,6")
    out_b = _build_fixture(tmp_path / "case_b", "41.0", "(6,5,4,3,2,1)")

    with out_a.open("r", encoding="utf-8") as fa, out_b.open("r", encoding="utf-8") as fb:
        rows_a = list(csv.DictReader(fa))
        rows_b = list(csv.DictReader(fb))

    hero_a = [r for r in rows_a if r["race_id"] == "202105010611" and r["horse_number"] == "1"][0]
    hero_b = [r for r in rows_b if r["race_id"] == "202105010611" and r["horse_number"] == "1"][0]

    # 第1戦・第2戦の履歴から正の展開特徴量・前走外回しロス (3.0) が正しく生成されていること
    assert float(hero_a["closing_kick_index"]) > 0.0
    assert float(hero_a["high_pace_aptitude"]) > 0.0
    assert float(hero_a["slow_pace_aptitude"]) > 0.0
    assert float(hero_a["corner_gain_index"]) > 0.0
    assert float(hero_a["prev_outside_loss"]) == pytest.approx(3.0, abs=1e-2)

    # 当該最終レースのラップ・通過順隊列を極端に改変しても当該レースの特徴量は一切変化しないこと
    for col in (
        "closing_kick_index",
        "high_pace_aptitude",
        "slow_pace_aptitude",
        "corner_gain_index",
        "prev_outside_loss",
    ):
        assert hero_a[col] == hero_b[col]
