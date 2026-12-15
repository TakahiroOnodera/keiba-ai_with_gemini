"""当日先行レース自動同期 (--sync-intraday) および WIN5 逆張り最適化・土日比較のテスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from keiba_ai.__main__ import run_cli
from keiba_ai.config import PROJECT_ROOT, Settings
from keiba_ai.data.feature_store import DuckDBFeatureStore
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import parse_live_day_race_items
from keiba_ai.gemini.analyzer import GeminiRaceAnalyzer
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.pipeline import HybridKeibaPipeline
from keiba_ai.schemas import (
    HorseEntry,
    PortfolioTicketItem,
    RunningStyle,
    TicketPortfolioSheet,
)
from keiba_ai.web.server import DashboardApp
from keiba_ai.win5 import discover_win5_target_races, run_win5_simulation


class _CountingMockFetcher:
    """URLパターン別のレスポンス返却と呼び出し回数を記録するモックフェッチャー。"""

    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses
        self.requested_urls: list[str] = []

    def fetch_html_text(self, url: str) -> str:
        self.requested_urls.append(url)
        for pattern, body in self._responses.items():
            if pattern in url:
                return body
        raise AssertionError(f"Unexpected mock URL requested: {url}")


def _build_prior_result_html(race_name: str, winner_num: int = 1) -> str:
    return f"""
    <html><body>
      <div class="RaceName">{race_name}</div>
      <div class="RaceData01">芝右1600m / 馬場:良</div>
      <table>
        <tr>
          <th>着順</th><th>枠番</th><th>馬番</th><th>馬名</th>
          <th>性齢</th><th>斤量</th><th>騎手</th><th>タイム</th>
          <th>通過</th><th>上り</th><th>単勝</th><th>馬体重</th><th>備考</th>
        </tr>
        <tr>
          <td>1</td><td>1</td><td>{winner_num}</td><td>インサイド逃げ馬{race_name}</td>
          <td>牡3</td><td>56.0</td><td>坂井</td><td>1:33.1</td>
          <td>1-1</td><td>34.0</td><td>3.0</td><td>484(+2)</td><td></td>
        </tr>
        <tr>
          <td>2</td><td>2</td><td>2</td><td>ウチラチ先行馬{race_name}</td>
          <td>牡3</td><td>56.0</td><td>松山</td><td>1:33.2</td>
          <td>2-2</td><td>34.1</td><td>4.5</td><td>490(0)</td><td></td>
        </tr>
        <tr>
          <td>3</td><td>3</td><td>3</td><td>イン好位馬{race_name}</td>
          <td>牡3</td><td>56.0</td><td>川田</td><td>1:33.4</td>
          <td>3-3</td><td>34.2</td><td>5.2</td><td>488(0)</td><td></td>
        </tr>
        <tr>
          <td>4</td><td>6</td><td>6</td><td>ナカ差し馬{race_name}</td>
          <td>牡3</td><td>56.0</td><td>北村友</td><td>1:33.8</td>
          <td>6-6</td><td>34.3</td><td>9.0</td><td>476(-2)</td><td></td>
        </tr>
        <tr>
          <td>5</td><td>7</td><td>7</td><td>ソト差し馬{race_name}</td>
          <td>牝3</td><td>54.0</td><td>吉村</td><td>1:34.0</td>
          <td>8-8</td><td>34.3</td><td>12.0</td><td>462(0)</td><td></td>
        </tr>
        <tr>
          <td>6</td><td>8</td><td>8</td><td>アウト追込馬{race_name}</td>
          <td>牝3</td><td>54.0</td><td>団野</td><td>1:34.3</td>
          <td>10-10</td><td>34.5</td><td>15.0</td><td>458(-2)</td><td>出遅れ</td>
        </tr>
      </table>
      <table>
        <tr><th>ラップ</th><td>12.5 - 11.2 - 11.6 - 11.8 - 11.5 - 11.2 - 11.1 - 11.2</td></tr>
      </table>
      <table>
        <tr><th>単勝</th><td>{winner_num}</td><td>300円</td><td>1人気</td></tr>
      </table>
    </body></html>
    """


def test_parse_day_items_and_discover_win5_3venue_schedule() -> None:
    """3場開催の発走時刻・確定フラグ・WIN5バッジ抽出およびWIN5対象5鞍の自動特定を検証する。"""
    # 中山(06)・阪神(09)・中京(07) の 10R〜12R を模擬
    html = """
    <html><body>
      <ul>
        <li><a href="../race/result.html?race_id=202609050601">
          1R 2歳未勝利 09:55 芝1600m</a></li>
        <li><a href="../race/shutuba.html?race_id=202607040610">
          10R 尾張特別 14:50 芝1200m</a></li>
        <li><a href="../race/shutuba.html?race_id=202606050610">
          10R クリスマスカップ 15:00 芝1800m</a></li>
        <li><a href="../race/shutuba.html?race_id=202609050610">
          10R ベテルギウスS 15:10 ダ1800m</a></li>
        <li><a href="../race/shutuba.html?race_id=202607040611">
          11R コールドムーンS 15:25 ダ1400m</a></li>
        <li><a href="../race/shutuba.html?race_id=202606050611">
          11R ディセンバーS 15:35 芝1800m</a></li>
        <li><a href="../race/shutuba.html?race_id=202609050611">
          11R 朝日杯FS 15:45 芝1600m</a></li>
        <li><a href="../race/shutuba.html?race_id=202609050612">
          12R 3歳上2勝クラス 16:25 芝1400m</a></li>
      </ul>
    </body></html>
    """
    items = parse_live_day_race_items(html, kaisai_date="2026-12-20")
    by_sid = {it.site_race_id: it for it in items}
    assert by_sid["202609050601"].is_result_available is True
    assert by_sid["202609050601"].post_time == "09:55"
    assert by_sid["202609050611"].is_result_available is False
    assert by_sid["202609050611"].post_time == "15:45"

    # WIN5対象は 12R と最も早い中京10R(14:50) を除いた 15:00〜15:45 の5レースが発走順に並ぶこと
    win5_legs = discover_win5_target_races(items)
    assert [it.site_race_id for it in win5_legs] == [
        "202606050610",  # 中山10R 15:00
        "202609050610",  # 阪神10R 15:10
        "202607040611",  # 中京11R 15:25
        "202606050611",  # 中山11R 15:35
        "202609050611",  # 阪神11R 15:45
    ]


def test_sync_intraday_prior_results_updates_bias_ledger_and_skips_uncompleted(
    tmp_path: Path,
) -> None:
    """sync_intraday=True で先行確定Rのみ同期され馬場バイアス・台帳精算が即効くこと。"""
    list_html = """
    <html><body>
      <a href="../race/result.html?race_id=202609050601">1R 未勝利1 09:55</a>
      <a href="../race/result.html?race_id=202609050602">2R 未勝利2 10:25</a>
      <a href="../race/result.html?race_id=202609050603">3R 未勝利3 10:55</a>
      <a href="../race/shutuba.html?race_id=202609050604">4R 新馬(未発走) 11:25</a>
      <a href="../race/shutuba.html?race_id=202609050611">11R メインS 15:45</a>
    </body></html>
    """
    shutuba_11r = """
    <html>
      <head><title>メインS 出馬表 | 2026年12月20日 阪神11R</title></head>
      <body>
        <h1 class="RaceName">メインS</h1>
        <div class="RaceData01">15:45発走 / 芝右1600m / 馬場:良</div>
        <table>
          <tr><th>枠</th><th>馬番</th><th>馬名</th><th>斤量</th><th>騎手</th></tr>
          <tr><td>1</td><td>1</td><td>インラチセンコウ</td><td>57.0</td><td>坂井</td></tr>
          <tr><td>8</td><td>8</td><td>ソトマワシオイコミ</td><td>57.0</td><td>団野</td></tr>
        </table>
      </body>
    </html>
    """
    odds_11r = json.dumps(
        {
            "status": "middle",
            "data": {
                "official_datetime": "2026-12-20 15:20:00",
                "odds": {"1": {"01": ["4.0", "0", "1"], "08": ["4.0", "0", "2"]}},
            },
        }
    )

    fetcher = _CountingMockFetcher(
        {
            "race_list_sub.html?kaisai_date=20261220": list_html,
            "result.html?race_id=202609050601": _build_prior_result_html("1R", 1),
            "result.html?race_id=202609050602": _build_prior_result_html("2R", 1),
            "result.html?race_id=202609050603": _build_prior_result_html("3R", 1),
            "shutuba.html?race_id=202609050611": shutuba_11r,
            "api_get_jra_odds.html?race_id=202609050611": odds_11r,
        }
    )

    db_file = tmp_path / "intraday_sync.duckdb"
    repo = RaceDataRepository(db_path=db_file)
    # 11R の両馬に同一基礎能力で過去走を登録 (1番=逃げ、8番=追込)
    repo.ingest_entries(
        [
            HorseEntry(
                race_id="202611150911",
                race_name="前走特別",
                course="阪神芝1600m",
                track_condition="良",
                bracket_number=1,
                horse_number=1,
                horse_name="インラチセンコウ",
                jockey_name="坂井",
                weight_carried=57.0,
                odds=4.0,
                last_3f_avg=34.5,
                speed_index=94.0,
                running_style=RunningStyle.ESCAPE,
                finish_position=2,
            ),
            HorseEntry(
                race_id="202611150911",
                race_name="前走特別",
                course="阪神芝1600m",
                track_condition="良",
                bracket_number=8,
                horse_number=8,
                horse_name="ソトマワシオイコミ",
                jockey_name="団野",
                weight_carried=57.0,
                odds=4.0,
                last_3f_avg=34.5,
                speed_index=94.0,
                running_style=RunningStyle.CLOSER,
                finish_position=2,
            ),
        ]
    )
    # 1R に未精算ベット台帳を登録しておき、11R予想前の自動同期で的中精算されることも検証
    repo.record_portfolio_to_ledger(
        sheet=TicketPortfolioSheet(
            race_id="202612200901",
            race_name="1R",
            mode="kelly",
            ev_gate_passed=True,
            total_budget=1_000,
            allocated_total=1_000,
            synthetic_odds=3.0,
            expected_return_yen=1_200,
            expected_roi_pct=120.0,
            items=[
                PortfolioTicketItem(
                    bet_type="単勝",
                    combination="1",
                    horse_numbers=[1],
                    hit_prob=0.4,
                    estimated_odds=3.0,
                    estimated_ev=1.2,
                    stake_yen=1_000,
                    expected_payout_yen=3_000,
                )
            ],
        ),
        score_mode="benter",
    )

    app = DashboardApp(
        settings=Settings(duckdb_path=db_file),
        repository=repo,
        html_fetcher=fetcher,
        auto_seed_samples=False,
    )
    try:
        code, _, body = app.handle_post(
            "/api/live-race",
            {
                "race": "202609050611",
                "dry_run": True,
                "include_exotic_odds": False,
                "sync_intraday": True,
            },
        )
        assert code == 200
        out = json.loads(body)
        sync_info = out["intraday_sync"]
        assert sync_info["newly_synced_races"] == 3
        assert sync_info["skipped_uncompleted_races"] == 1
        assert sync_info["settled_ledger_tickets"] == 1
        # 未確定の 4R result.html には一切リクエストが飛んでいないこと
        assert not any("202609050604" in u for u in fetcher.requested_urls)

        # 同期された 1R〜3R (全て1枠逃げ1着) により 11R の当日馬場バイアスが即発動していること
        alpha_b = out["prediction"]["applied_alpha"]
        assert alpha_b["intraday_bias"] is not None
        assert alpha_b["intraday_bias"]["prior_race_count"] == 3
        assert alpha_b["intraday_bias"]["rail_bias_index"] < 0.0
        assert alpha_b["intraday_bias"]["style_bias_index"] < 0.0

        # 2回目の実行では 1R〜3R が DB 取込済みのため result.html 通信が 0 回でスキップされること
        before_req_cnt = len(fetcher.requested_urls)
        code2, _, body2 = app.handle_post(
            "/api/live-race",
            {
                "race": "202609050611",
                "dry_run": True,
                "include_exotic_odds": False,
                "sync_intraday": True,
            },
        )
        assert code2 == 200
        out2 = json.loads(body2)
        assert out2["intraday_sync"]["already_ingested_races"] == 3
        assert out2["intraday_sync"]["newly_synced_races"] == 0
        new_urls = fetcher.requested_urls[before_req_cnt:]
        assert not any("result.html" in u for u in new_urls)
    finally:
        app.close()


def _seed_day_win5_races(
    repo: RaceDataRepository,
    kaisai_date: str,
    is_chaotic_handicap_day: bool,
) -> list[str]:
    """テスト用に1開催日分のWIN5対象5レースを DuckDB に登録する。"""
    rids: list[str] = []
    specs = [("06", 10), ("09", 10), ("07", 11), ("06", 11), ("09", 11)]
    for idx, (v_code, r_no) in enumerate(specs, start=1):
        rid = f"{kaisai_date}{v_code}{r_no:02d}"
        rids.append(rid)
        if is_chaotic_handicap_day:
            # 土曜想定: ハンデ多頭数で全馬ほぼ横並びの大混戦 (30%控除負けしやすい日)
            entries = [
                HorseEntry(
                    race_id=rid,
                    race_name=f"混戦ハンデ特別{idx}",
                    course="中山芝1600m",
                    track_condition="良",
                    bracket_number=min(8, h),
                    horse_number=h,
                    horse_name=f"土曜馬{idx}_{h}",
                    jockey_name=f"騎手{h}",
                    sex_age="牡4",
                    weight_carried=52.0 + (h % 6),
                    odds=5.5 + h * 0.4,
                    last_3f_avg=34.8,
                    speed_index=91.0,
                    running_style=RunningStyle.STALK,
                )
                for h in range(1, 11)
            ]
        else:
            # 日曜想定:
            # Leg 1〜2 は深層指標も優秀な堅実シングル突破軸、
            # Leg 3〜5 は表層時計だけ派手な大衆AI過剰人気1番人気 (1.7倍) + 深層指標優秀な中穴馬群
            if idx <= 2:
                entries = [
                    HorseEntry(
                        race_id=rid,
                        race_name=f"日曜定量S{idx}",
                        course="阪神芝1600m",
                        track_condition="良",
                        bracket_number=1,
                        horse_number=1,
                        horse_name=f"日曜鉄板軸{idx}",
                        jockey_name="ルメール",
                        sex_age="牡3",
                        weight_carried=56.0,
                        odds=2.2,
                        last_3f_avg=33.4,
                        speed_index=101.0,
                        jockey_win_rate=0.24,
                        trainer_win_rate=0.20,
                        closing_kick_index=1.1,
                        prev_outside_loss=2.0,
                        running_style=RunningStyle.LEAD,
                    ),
                    *[
                        HorseEntry(
                            race_id=rid,
                            race_name=f"日曜定量S{idx}",
                            course="阪神芝1600m",
                            track_condition="良",
                            bracket_number=min(8, h),
                            horse_number=h,
                            horse_name=f"日曜相手{idx}_{h}",
                            jockey_name=f"騎手{h}",
                            sex_age="牡4",
                            weight_carried=57.0,
                            odds=12.0 + h * 3.0,
                            last_3f_avg=35.1,
                            speed_index=87.0,
                            running_style=RunningStyle.STALK,
                        )
                        for h in range(2, 7)
                    ],
                ]
            else:
                entries = [
                    # 表層時計と騎手だけ派手で 1.6倍に過剰人気している大衆AIトラップ馬
                    HorseEntry(
                        race_id=rid,
                        race_name=f"日曜G1級特別{idx}",
                        course="阪神芝1600m",
                        track_condition="良",
                        bracket_number=8,
                        horse_number=1,
                        horse_name=f"AI過剰人気馬{idx}",
                        jockey_name="人気騎手",
                        sex_age="牡5",
                        weight_carried=58.5,
                        odds=1.3,
                        last_3f_avg=36.2,
                        speed_index=83.0,
                        jockey_win_rate=0.06,
                        trainer_win_rate=0.06,
                        closing_kick_index=-1.2,
                        surface_aptitude_index=-1.5,
                        distance_aptitude_index=-1.5,
                        qualitative_note="気性難",
                        running_style=RunningStyle.CLOSER,
                    ),
                    # 実力・適性・不利巻き返し触媒が揃った中穴妙味馬 2〜5番
                    *[
                        HorseEntry(
                            race_id=rid,
                            race_name=f"日曜G1級特別{idx}",
                            course="阪神芝1600m",
                            track_condition="良",
                            bracket_number=h,
                            horse_number=h,
                            horse_name=f"非混雑妙味馬{idx}_{h}",
                            jockey_name=f"実力騎手{h}",
                            sex_age="牡3",
                            weight_carried=55.0,
                            odds=6.5 + h * 1.5,
                            last_3f_avg=33.5,
                            speed_index=101.0,
                            jockey_win_rate=0.18,
                            trainer_win_rate=0.16,
                            closing_kick_index=1.2,
                            prev_outside_loss=3.5,
                            surface_aptitude_index=1.5,
                            distance_aptitude_index=1.4,
                            qualitative_note="前走進路狭不利・初ブリンカー",
                            running_style=RunningStyle.LEAD,
                        )
                        for h in range(2, 6)
                    ],
                ]
        repo.ingest_entries(entries)
    return rids


def test_win5_anti_crowd_formation_and_weekend_comparison_cli_and_web(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WIN5 の予算内厳密フォーメーション最適化・AI人気トラップ逆張り・土日期待値比較を検証する。"""
    db_file = tmp_path / "win5_weekend.duckdb"
    monkeypatch.setenv("KEIBA_DUCKDB_PATH", str(db_file))
    monkeypatch.setenv("KEIBA_MODEL_PATH", str(tmp_path / "isolated_no_model.txt"))
    repo = RaceDataRepository(db_path=db_file)
    try:
        _seed_day_win5_races(repo, "20261219", is_chaotic_handicap_day=True)
        _seed_day_win5_races(repo, "20261220", is_chaotic_handicap_day=False)
    finally:
        repo.close()

    # 1. CLI 単日 WIN5 シミュレーション (日曜: 予算 2,400円 = 最大 24点)
    sun_json = run_cli(
        [
            "win5",
            "--date",
            "2026-12-20",
            "--budget",
            "2400",
            "--offline",
            "--strategy-mode",
            "ev_anti_crowd",
        ]
    )
    sun_rep = json.loads(sun_json)
    assert sun_rep["kaisai_date"] == "20261220"
    assert len(sun_rep["legs"]) == 5
    assert 1 <= sun_rep["total_tickets"] <= 24
    assert sun_rep["total_cost_yen"] == sun_rep["total_tickets"] * 100
    assert sun_rep["total_cost_yen"] <= 2_400
    # 堅実軸の Leg 1 は少ない頭数に絞られ、AIトラップのある後半 Leg で複数頭ケアされること
    assert sun_rep["leg_counts"][0] <= max(sun_rep["leg_counts"][2:])
    assert sun_rep["ai_trap_favorite_count"] >= 1
    assert all(100 <= c["estimated_payout_yen"] <= 600_000_000 for c in sun_rep["top_combinations"])

    # 2. CLI 土曜 vs 日曜 WIN5 定量期待値比較
    cmp_json = run_cli(
        [
            "win5",
            "--date",
            "2026-12-19",
            "--compare-date",
            "2026-12-20",
            "--budget",
            "3600",
            "--offline",
        ]
    )
    cmp_rep = json.loads(cmp_json)
    assert cmp_rep["primary_date"] == "20261219"
    assert cmp_rep["compare_date"] == "20261220"
    assert cmp_rep["recommended_date"] == "20261220"
    assert cmp_rep["compare_report"]["formation_ev"] > cmp_rep["primary_report"]["formation_ev"]

    # 3. Web API (POST /api/win5) の単日 & 2日比較エンドポイント検証
    app = DashboardApp(
        settings=Settings(duckdb_path=db_file),
        auto_seed_samples=False,
    )
    try:
        st_w5, _, body_w5 = app.handle_post(
            "/api/win5",
            {
                "date": "2026-12-19",
                "compare_date": "2026-12-20",
                "budget_yen": 3_600,
                "offline": True,
            },
        )
        assert st_w5 == 200
        web_cmp = json.loads(body_w5)
        assert web_cmp["recommended_date"] == "20261220"
    finally:
        app.close()


def test_win5_detects_ai_trap_under_high_market_beta_calibration(
    tmp_path: Path,
) -> None:
    """単レース較正で市場重みが強い状態 (0.12/0.97) でもWIN5過剰人気トラップを検知できる。"""
    db_file = tmp_path / "win5_high_beta.duckdb"
    repo = RaceDataRepository(db_path=db_file)
    try:
        _seed_day_win5_races(repo, "20261220", is_chaotic_handicap_day=False)
        settings = Settings(duckdb_path=db_file, model_path=tmp_path / "no_model.txt")
        predictors = [
            QuantitativePredictor(
                model_path=None,
                fund_alpha=0.12,
                market_beta=0.97,
            )
        ]
        real_model = PROJECT_ROOT / "models" / "lgbm_win.txt"
        if real_model.exists():
            predictors.append(QuantitativePredictor(model_path=real_model))

        for pred in predictors:
            pipeline = HybridKeibaPipeline(
                repository=repo,
                predictor=pred,
                analyzer=GeminiRaceAnalyzer(settings=settings),
                settings=settings,
            )
            report = run_win5_simulation(
                repository=repo,
                feature_store=DuckDBFeatureStore(repo),
                pipeline=pipeline,
                predictor=pred,
                settings=settings,
                fetcher=None,
                kaisai_date="20261220",
                budget_yen=2_400,
                strategy_mode="ev_anti_crowd",
                score_mode="benter",
                offline=True,
            )
            assert report.ai_trap_favorite_count >= 1
            assert report.leg_counts[0] <= max(report.leg_counts[2:])
    finally:
        repo.close()
