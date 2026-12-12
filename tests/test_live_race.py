"""当日ワンクリック予想パイプライン・JRA実オッズJSON・略称騎手解決の統合テスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from keiba_ai.config import Settings
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import (
    extract_kaisai_date_from_shutuba_html,
    extract_site_race_id,
    parse_live_day_race_items,
    parse_netkeiba_jra_odds_json,
)
from keiba_ai.schemas import HorseEntry, RunningStyle
from keiba_ai.web.server import DashboardApp


class _FakeLiveFetcher:
    """外部通信を行わずに当日一覧・出馬表HTML・各券種オッズAPIを返すモックフェッチャー。"""

    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses

    def fetch_html_text(self, url: str) -> str:
        for pattern, body in self._responses.items():
            if pattern in url:
                return body
        raise AssertionError(f"Unexpected mock URL requested: {url}")


def test_extract_site_race_id_and_day_race_items() -> None:
    """12桁ID/URL抽出・地方除外・開催日レース一覧抽出を検証する。"""
    assert extract_site_race_id("202609050311") == "202609050311"
    assert (
        extract_site_race_id(
            "https://race.netkeiba.com/race/shutuba.html?race_id=202606050311&rf=race_list"
        )
        == "202606050311"
    )
    with pytest.raises(ValueError, match="JRA"):
        extract_site_race_id("202644121211")  # 大井 (44) は除外

    list_html = (
        "<html><body>"
        '<a href="../race/shutuba.html?race_id=202609050311">'
        "<span>11R</span> <span>リゲルS</span> 15:45 芝1600m</a>"
        '<a href="../race/shutuba.html?race_id=202606050311">'
        "<span>11R</span> <span>カペラS</span></a>"
        '<a href="../race/shutuba.html?race_id=202644121201">1R 地方ダ1200m</a>'
        "</body></html>"
    )
    items = parse_live_day_race_items(list_html, kaisai_date="2026-12-12")
    assert len(items) == 2
    by_sid = {it.site_race_id: it for it in items}
    assert by_sid["202606050311"].norm_race_id == "202612120611"
    assert by_sid["202609050311"].norm_race_id == "202612120911"
    assert "阪神11R" in by_sid["202609050311"].label
    assert "リゲルS" in by_sid["202609050311"].label


def test_parse_netkeiba_jra_odds_json_multi_pool_and_lower_bound() -> None:
    """JRAオッズJSONの下限値採用・桁区切りカンマ・発売前プレースホルダ耐性を検証する。"""
    sample_json = json.dumps(
        {
            "status": "middle",
            "data": {
                "official_datetime": "2026-12-12 14:35:00",
                "odds": {
                    "1": {
                        "01": ["3.2", "0", "1"],
                        "02": ["12.5", "0", "4"],
                        "03": ["---.-", "0", "99"],
                    },
                    "2": {
                        "01": ["1.0", "1.8", "1"],
                        "02": ["2.9", "4.4", "4"],
                    },
                    "4": {"0201": ["18.6", "0", "5"]},
                    "5": {"0102": ["5.4", "6.2", "4"]},
                    "6": {"0201": ["42.1", "0", "11"]},
                    "7": {"010203": ["1,318.0", "0", "120"]},
                },
            },
        }
    )
    win_map, recs, dt_str = parse_netkeiba_jra_odds_json(
        json_text=sample_json,
        norm_race_id="202612120911",
    )
    assert dt_str == "2026-12-12 14:35:00"
    assert win_map == {1: 3.2, 2: 12.5}
    by_key = {(r.bet_type, r.combination): r.odds for r in recs}
    assert by_key[("単勝", "1")] == 3.2
    assert by_key[("複勝", "1")] == 1.0  # JRA元返し 1.0倍下限許容
    assert by_key[("複勝", "2")] == 2.9  # 範囲オッズ [2.9, 4.4] の下限値
    assert by_key[("馬連", "1-2")] == 18.6  # 順不同ソート正規化
    assert by_key[("ワイド", "1-2")] == 5.4  # 範囲オッズ [5.4, 6.2] の下限値
    assert by_key[("馬単", "2-1")] == 42.1  # 着順固定
    assert by_key[("三連複", "1-2-3")] == 1318.0


def test_abbreviated_shutuba_jockey_resolution(tmp_path: Path) -> None:
    """出馬表特有の略称騎手名・減量記号（▲吉村/北村友/ルメール）が解決されること。"""
    repo = RaceDataRepository(db_path=tmp_path / "jockey_abbr.duckdb")
    try:
        hist_entries = [
            HorseEntry(
                race_id=f"20261101090{idx}",
                race_name="3歳以上1勝クラス",
                course="阪神芝1600m",
                track_condition="良",
                horse_number=1,
                horse_name=f"テスト馬A{idx}",
                jockey_name="Ｃ．ルメール",
                weight_carried=57.0,
                odds=2.2,
                last_3f_avg=34.0,
                speed_index=96.0,
                running_style=RunningStyle.LEAD,
                finish_position=1 if idx <= 2 else 3,
            )
            for idx in range(1, 5)
        ] + [
            HorseEntry(
                race_id="202611080901",
                race_name="2歳未勝利",
                course="阪神ダ1400m",
                track_condition="良",
                horse_number=2,
                horse_name="テスト馬B",
                jockey_name="吉村誠之助",
                weight_carried=53.0,
                odds=4.5,
                last_3f_avg=36.8,
                speed_index=90.0,
                running_style=RunningStyle.LEAD,
                finish_position=1,
            ),
            HorseEntry(
                race_id="202611080902",
                race_name="3歳以上2勝クラス",
                course="阪神芝1800m",
                track_condition="良",
                horse_number=3,
                horse_name="テスト馬C",
                jockey_name="北村友一",
                weight_carried=57.0,
                odds=6.0,
                last_3f_avg=34.5,
                speed_index=94.0,
                running_style=RunningStyle.STALK,
                finish_position=2,
            ),
        ]
        repo.ingest_entries(hist_entries)

        stats = repo.fetch_prior_jockey_stats(
            jockey_names=["ルメール", "▲吉村", "北村友"],
            before_race_id="202612120911",
        )
        assert stats["ルメール"] == (4, 2)
        assert stats["▲吉村"] == (1, 1)
        assert stats["北村友"] == (1, 0)
    finally:
        repo.close()


def test_live_race_one_click_api_e2e(tmp_path: Path) -> None:
    """GET /api/live-races -> POST /api/live-race のワンクリック当日予想フローを検証する。"""
    shutuba_html = """
    <html>
      <head>
        <title>リゲルS(L) 出馬表 | 2026年12月12日 阪神11R (JRA) - netkeiba</title>
      </head>
      <body>
        <div class="RaceList_Item02">
          <h1 class="RaceName">リゲルS(L)</h1>
          <div class="RaceData01">15:45発走 / 芝右 外1600m (A) / 天候:晴 / 馬場:良</div>
        </div>
        <table>
          <tr>
            <th>枠</th><th>馬番</th><th>馬名</th><th>斤量</th>
            <th>騎手</th><th>馬体重(増減)</th><th>単勝オッズ</th>
          </tr>
          <tr>
            <td>1</td><td>1</td><td>チェレスタ</td><td>55.0</td>
            <td>ルメール</td><td>476(+4)</td><td>---.-</td>
          </tr>
          <tr>
            <td>2</td><td>2</td><td>ヤマニンアルリフラ</td><td>58.0</td>
            <td>▲吉村</td><td>498(-2)</td><td>---.-</td>
          </tr>
          <tr>
            <td>3</td><td>3</td><td>ランスオブカオス</td><td>57.0</td>
            <td>北村友</td><td>484(0)</td><td>---.-</td>
          </tr>
          <tr>
            <td>4</td><td>4</td><td>ワールズエンド</td><td>57.0</td>
            <td>川田</td><td>502(+6)</td><td>---.-</td>
          </tr>
        </table>
      </body>
    </html>
    """
    assert extract_kaisai_date_from_shutuba_html(shutuba_html) == "20261212"

    fetcher = _FakeLiveFetcher(
        {
            "race_list_sub.html?kaisai_date=20261212": (
                '<a href="shutuba.html?race_id=202609050311">11R リゲルS</a>'
            ),
            "shutuba.html?race_id=202609050311": shutuba_html,
            "type=1&": json.dumps(
                {
                    "status": "middle",
                    "data": {
                        "official_datetime": "2026-12-12 15:10:00",
                        "odds": {
                            "1": {
                                "01": ["2.4", "0", "1"],
                                "02": ["5.8", "0", "3"],
                                "03": ["4.2", "0", "2"],
                                "04": ["9.5", "0", "4"],
                            },
                            "2": {
                                "01": ["1.3", "1.6", "1"],
                                "02": ["1.9", "2.6", "3"],
                                "03": ["1.6", "2.1", "2"],
                                "04": ["2.5", "3.4", "4"],
                            },
                        },
                    },
                }
            ),
            "type=4&": json.dumps(
                {
                    "status": "middle",
                    "data": {
                        "odds": {
                            "4": {
                                "0102": ["9.8", "0", "3"],
                                "0103": ["6.2", "0", "1"],
                                "0104": ["24.5", "0", "6"],
                            }
                        }
                    },
                }
            ),
            "type=5&": json.dumps(
                {
                    "status": "middle",
                    "data": {
                        "odds": {
                            "5": {
                                "0102": ["3.8", "4.3", "3"],
                                "0103": ["2.5", "2.9", "1"],
                                "0104": ["7.8", "8.9", "5"],
                            }
                        }
                    },
                }
            ),
            "type=6&": json.dumps(
                {"status": "middle", "data": {"odds": {"6": {"0103": ["11.4", "0", "1"]}}}}
            ),
            "type=7&": json.dumps(
                {"status": "middle", "data": {"odds": {"7": {"010203": ["14.2", "0", "1"]}}}}
            ),
        }
    )

    db_file = tmp_path / "live_e2e.duckdb"
    repo = RaceDataRepository(db_path=db_file)
    # 過去走データを1戦登録し、馬履歴 + 略称騎手履歴の双方が自動補完されることを検証
    repo.ingest_entries(
        [
            HorseEntry(
                race_id="202610250811",
                race_name="カシオペアS(L)",
                course="京都芝1800m",
                track_condition="良",
                horse_number=1,
                horse_name="チェレスタ",
                jockey_name="Ｃ．ルメール",
                weight_carried=55.0,
                odds=3.1,
                last_3f_avg=33.8,
                speed_index=99.5,
                running_style=RunningStyle.STALK,
                finish_position=1,
            )
        ]
    )

    app = DashboardApp(
        settings=Settings(duckdb_path=db_file),
        repository=repo,
        html_fetcher=fetcher,
        auto_seed_samples=False,
    )
    try:
        lr_code, _, lr_body = app.handle_get("/api/live-races?date=2026-12-12")
        assert lr_code == 200
        lr_data = json.loads(lr_body)
        assert len(lr_data["races"]) == 1
        assert lr_data["races"][0]["site_race_id"] == "202609050311"

        post_code, _, post_body = app.handle_post(
            "/api/live-race",
            {
                "race": "202609050311",
                "score_mode": "benter",
                "dry_run": True,
                "total_budget": 5_000,
                "portfolio_mode": "formation",
            },
        )
        assert post_code == 200
        out = json.loads(post_body)
        assert out["site_race_id"] == "202609050311"
        assert out["norm_race_id"] == "202612120911"
        assert out["course"] == "阪神芝1600m"
        assert out["official_odds_datetime"] == "2026-12-12 15:10:00"
        assert out["ingested_horses"] == 4
        assert out["matched_horses"] == 1
        assert out["matched_jockeys"] == 1
        assert out["ingested_market_odds"] == 16
        assert out["portfolio"]["allocated_total"] <= 5_000

        # 単勝実オッズ (2.4倍等) が ---.- を上書きして格納されていること
        saved_entries = repo.get_race_entries("202612120911")
        odds_by_num = {e.horse_number: e.odds for e in saved_entries}
        assert odds_by_num == {1: 2.4, 2: 5.8, 3: 4.2, 4: 9.5}

        # POST /api/scan-day 一括スクリーニングの動作確認
        sc_code, _, sc_body = app.handle_post(
            "/api/scan-day",
            {"date": "2026-12-12", "min_race_no": 9, "max_race_no": 12, "score_mode": "benter"},
        )
        assert sc_code == 200
        sc_data = json.loads(sc_body)
        assert sc_data["scanned_races"] == 1
        assert sc_data["rankings"][0]["site_race_id"] == "202609050311"
        assert sc_data["rankings"][0]["playable_max_ev"] > 0.0
    finally:
        app.close()


def test_trainer_pit_enrichment_sex_age_features_and_conditional_benter(tmp_path: Path) -> None:
    """厩舎名・性齢のHTML抽出、調教師勝率PIT解決、36特徴量、および成熟度連動Benter補間を検証する。"""
    from keiba_ai.data.feature_store import DuckDBFeatureStore
    from keiba_ai.data.scraper import parse_shutuba_html
    from keiba_ai.ml.predictor import (
        FEATURE_NAMES,
        QuantitativePredictor,
        build_feature_matrix,
        compute_race_history_maturity,
    )

    html = """
    <html>
      <head><title>阪神JF 出馬表 | 2026年12月13日 阪神11R</title></head>
      <body>
        <h1 class="RaceName">阪神JF(G1)</h1>
        <div class="RaceData01">芝右 外1600m / 馬場:良</div>
        <table>
          <tr>
            <th>枠</th><th>馬番</th><th>馬名</th><th>性齢</th>
            <th>斤量</th><th>騎手</th><th>厩舎</th>
          </tr>
          <tr>
            <td>1</td><td>1</td><td>スターフィリー</td><td>牝2</td>
            <td>55.0</td><td>川田</td><td>栗東 中内田</td>
          </tr>
          <tr>
            <td>2</td><td>2</td><td>ダートコルト</td><td>牡3</td>
            <td>56.0</td><td>坂井</td><td>[西]矢作芳人</td>
          </tr>
        </table>
      </body>
    </html>
    """
    entries = parse_shutuba_html(html, race_id="202612130911")
    assert entries[0].sex_age == "牝2"
    assert entries[0].trainer_name == "中内田"
    assert entries[1].sex_age == "牡3"
    assert entries[1].trainer_name == "矢作芳人"

    mat = build_feature_matrix(entries)
    idx_age = FEATURE_NAMES.index("horse_age")
    idx_fem = FEATURE_NAMES.index("is_female")
    assert float(mat[0, idx_age]) == 2.0
    assert float(mat[0, idx_fem]) == 1.0
    assert float(mat[1, idx_age]) == 3.0
    assert float(mat[1, idx_fem]) == 0.0

    repo = RaceDataRepository(db_path=tmp_path / "trainer_pit.duckdb")
    try:
        repo.ingest_entries(
            [
                HorseEntry(
                    race_id=f"2026100{i}0911",
                    race_name="2歳新馬",
                    course="阪神芝1600m",
                    track_condition="良",
                    horse_number=1,
                    horse_name=f"過去管理馬{i}",
                    jockey_name="川田将雅",
                    trainer_name="中内田充正",
                    sex_age="牝2",
                    weight_carried=55.0,
                    odds=1.8,
                    last_3f_avg=33.7,
                    speed_index=97.0,
                    running_style=RunningStyle.LEAD,
                    finish_position=1,
                )
                for i in range(1, 6)
            ]
        )
        store = DuckDBFeatureStore(repo)
        enriched, _ = store.enrich_entries(entries, overwrite_core_stats=True)
        # 5戦5勝 + 事前平均0.07 (強度20) -> (5 + 1.4)/25 = 0.256 > 0.07
        assert enriched[0].trainer_win_rate > 0.20

        # 全員初出走 (maturity=0.0) と全員経験馬 (maturity=1.0) での条件付き Benter 識別検証
        assert compute_race_history_maturity(entries) == 0.0
        exp_entries = [e.model_copy(update={"speed_index": 95.0}) for e in entries]
        assert compute_race_history_maturity(exp_entries) == 1.0

        pred = QuantitativePredictor(
            fund_alpha=0.60,
            market_beta=0.70,
            fund_alpha_cold=0.10,
            market_beta_cold=1.00,
        )
        assert pred.calibration_params["fund_alpha_cold"] == 0.10
    finally:
        repo.close()
