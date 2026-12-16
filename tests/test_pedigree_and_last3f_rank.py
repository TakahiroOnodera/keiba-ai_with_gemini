"""41次元（血統3特徴量＋上がり3F順位2特徴量）・1R血統パーサー・貪欲被覆・ゼロリークPIT検証テスト。"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pytest

from keiba_ai.__main__ import run_cli
from keiba_ai.config import Settings
from keiba_ai.data.crawler import crawl_pedigrees_greedy
from keiba_ai.data.feature_store import DuckDBFeatureStore
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import CrawlCircuitBreakerError, parse_shutuba_past_pedigrees
from keiba_ai.gemini.analyzer import GeminiRaceAnalyzer
from keiba_ai.ml.predictor import (
    FEATURE_NAMES,
    QuantitativePredictor,
    build_feature_matrix,
)
from keiba_ai.ml.trainer import train_and_evaluate_from_races
from keiba_ai.pipeline import HybridKeibaPipeline, execute_live_race_pipeline
from keiba_ai.schemas import (
    HorseEntry,
    HorsePedigreeRecord,
    RaceTelemetryRecord,
    RunningStyle,
)


def test_parse_shutuba_past_pedigrees() -> None:
    """shutuba_past.html からヘッダー行を除外しつつ父・馬名・母・母父・馬IDを抽出する。"""
    sample_html = """
    <html><body>
      <table>
        <tr>
          <td>
            <div class="Horse01">父</div>
            <div class="Horse02">馬名</div>
            <div class="Horse03">母</div>
            <div class="Horse04">(母父)</div>
          </td>
        </tr>
        <tr>
          <td class="Horse_Info">
            <div class="Horse01">エピファネイア</div>
            <div class="Horse02">
              <a href="https://db.netkeiba.com/horse/2024101234">サンプルマイラー</a>
              <a class="movie_1" href="../race/movie.html?race_id=202605040811">
                <span>映像</span>
              </a>
            </div>
            <div class="Horse03">クルミナル</div>
            <div class="Horse04">(ディープインパクト)</div>
          </td>
        </tr>
        <tr>
          <td class="Horse_Info">
            <div class="Horse01">ロードカナロア</div>
            <div class="Horse02">
              <a href="https://db.netkeiba.com/horse/2024105678">スピードスター</a>
            </div>
            <div class="Horse03">スターアイル</div>
            <div class="Horse04">（キングカメハメハ）</div>
          </td>
        </tr>
      </table>
    </body></html>
    """
    records = parse_shutuba_past_pedigrees(sample_html)
    assert len(records) == 2
    assert records[0].horse_name == "サンプルマイラー"
    assert records[0].sire_name == "エピファネイア"
    assert records[0].dam_name == "クルミナル"
    assert records[0].bms_name == "ディープインパクト"
    assert records[0].horse_id == "2024101234"
    assert records[1].horse_name == "スピードスター"
    assert records[1].bms_name == "キングカメハメハ"


class _FakePedigreeFetcher:
    def __init__(self, responses: dict[str, str], fail_on: str | None = None) -> None:
        self._responses = responses
        self._fail_on = fail_on
        self.called_urls: list[str] = []

    def fetch_html_text(self, url: str) -> str:
        self.called_urls.append(url)
        if self._fail_on and self._fail_on in url:
            raise CrawlCircuitBreakerError("429 Too Many Requests")
        for key, body in self._responses.items():
            if key in url:
                return body
        raise ValueError(f"unexpected url: {url}")


def _make_past_html(horses: list[tuple[str, str, str, str]]) -> str:
    rows = []
    for i, (hname, sire, dam, bms) in enumerate(horses):
        rows.append(
            f"""
            <tr><td class="Horse_Info">
              <div class="Horse01">{sire}</div>
              <div class="Horse02"><a href="https://db.netkeiba.com/horse/202410000{i}">{hname}</a></div>
              <div class="Horse03">{dam}</div>
              <div class="Horse04">({bms})</div>
            </td></tr>
            """
        )
    return f"<html><body><table>{''.join(rows)}</table></body></html>"


def test_crawl_pedigrees_greedy_set_cover_and_resume(tmp_path: Path) -> None:
    """貪欲集合被覆で未登録馬最大のレースを優先取得し、閾値停止・再開できることを検証する。"""
    db_path = tmp_path / "ped_crawl.duckdb"
    repo = RaceDataRepository(db_path)

    def _entry(rid: str, num: int, name: str) -> HorseEntry:
        return HorseEntry(
            race_id=rid,
            race_name="条件戦",
            course="東京芝1600m",
            track_condition="良",
            horse_number=num,
            horse_name=name,
            jockey_name="テスト騎手",
            weight_carried=56.0,
            odds=4.0,
            last_3f_avg=34.5,
            speed_index=90.0,
            running_style=RunningStyle.STALK,
            finish_position=num,
        )

    # レースA: 4頭(最大被覆), レースB: 3頭(うち2頭がAと重複), レースC: 3頭(すべて別馬)
    repo.ingest_entries(
        [_entry("202601010511", i + 1, n) for i, n in enumerate(["A", "B", "C", "D"])]
    )
    repo.ingest_entries([_entry("202601020511", i + 1, n) for i, n in enumerate(["A", "B", "E"])])
    repo.ingest_entries([_entry("202601030511", i + 1, n) for i, n in enumerate(["F", "G", "H"])])

    repo.record_crawl_checkpoint("202605010111", "202601010511", "20260101", "done")
    repo.record_crawl_checkpoint("202605010211", "202601020511", "20260102", "done")
    repo.record_crawl_checkpoint("202605010311", "202601030511", "20260103", "done")

    fetcher = _FakePedigreeFetcher(
        {
            "202605010111": _make_past_html(
                [
                    ("A", "キズナ", "M1", "ディープインパクト"),
                    ("B", "ロードカナロア", "M2", "キングカメハメハ"),
                    ("C", "エピファネイア", "M3", "ハーツクライ"),
                    ("D", "ドゥラメンテ", "M4", "マンハッタンカフェ"),
                ]
            ),
            "202605010211": _make_past_html(
                [
                    ("A", "キズナ", "M1", "ディープインパクト"),
                    ("B", "ロードカナロア", "M2", "キングカメハメハ"),
                    ("E", "モーリス", "M5", "クロフネ"),
                ]
            ),
            "202605010311": _make_past_html(
                [
                    ("F", "キズナ", "M6", "シンボリクリスエス"),
                    ("G", "コントレイル", "M7", "ダイワメジャー"),
                    ("H", "キタサンブラック", "M8", "ステイゴールド"),
                ]
            ),
        }
    )

    # min_uncovered=2 のため A(4頭) -> C(3頭) を選び、Bは残り1頭(Eのみ)なのでスキップ停止する
    summary = crawl_pedigrees_greedy(
        repository=repo,
        fetcher=fetcher,
        since_date="2024-01-01",
        max_races=10,
        min_uncovered=2,
    )
    assert summary.scanned_races == 2
    assert summary.newly_upserted_horses == 7
    assert "202605010111" in fetcher.called_urls[0]
    assert "202605010311" in fetcher.called_urls[1]
    assert summary.covered_target_horses == 7
    assert summary.total_target_horses == 8

    # 再開時は min_uncovered=1 で残りBのみ取得（A・CはPEDチェックポイントでスキップ）
    fetcher2 = _FakePedigreeFetcher(
        {
            "202605010211": _make_past_html([("E", "モーリス", "M5", "クロフネ")]),
        }
    )
    summary2 = crawl_pedigrees_greedy(
        repository=repo,
        fetcher=fetcher2,
        since_date="2024-01-01",
        max_races=10,
        min_uncovered=1,
    )
    assert summary2.scanned_races == 1
    assert len(fetcher2.called_urls) == 1
    assert "202605010211" in fetcher2.called_urls[0]
    assert summary2.horse_coverage_pct == 100.0
    repo.close()


def test_zero_leak_pit_pedigree_and_last3f_rank_parity(tmp_path: Path) -> None:
    """同一レース内産駒結果の非リークと上がり3F順位2特徴量の単発/一括再構築一致を検証する。"""
    db_path = tmp_path / "pit_zero_leak.duckdb"
    repo = RaceDataRepository(db_path)
    store = DuckDBFeatureStore(repo)

    repo.upsert_horse_pedigrees(
        [
            HorsePedigreeRecord(
                horse_name="仔馬1", sire_name="キズナ", bms_name="ディープインパクト"
            ),
            HorsePedigreeRecord(
                horse_name="仔馬2", sire_name="キズナ", bms_name="キングカメハメハ"
            ),
            HorsePedigreeRecord(
                horse_name="他産馬", sire_name="モーリス", bms_name="ステイゴールド"
            ),
        ]
    )

    def _runner(rid: str, num: int, name: str, pos: int | None) -> HorseEntry:
        return HorseEntry(
            race_id=rid,
            race_name="マイル戦",
            course="東京芝1600m",
            track_condition="良",
            horse_number=num,
            horse_name=name,
            jockey_name=f"騎手{num}",
            weight_carried=56.0,
            odds=3.5 + num,
            last_3f_avg=35.5,
            speed_index=88.0,
            running_style=RunningStyle.STALK,
            finish_position=pos,
        )

    # レース1: 同じキズナ産駒の 仔馬1(1着・上がり1位) と 仔馬2(3着・上がり3位) が同走
    r1 = [
        _runner("202601010511", 1, "仔馬1", 1),
        _runner("202601010511", 2, "仔馬2", 3),
        _runner("202601010511", 3, "他産馬", 2),
    ]
    repo.ingest_entries(r1)
    repo.ingest_telemetry(
        [
            RaceTelemetryRecord(
                race_id="202601010511",
                horse_number=1,
                horse_name="仔馬1",
                realized_speed_fig=96.0,
                realized_last3f=33.1,
                realized_closing_kick=1.4,
                realized_style=RunningStyle.STALK,
            ),
            RaceTelemetryRecord(
                race_id="202601010511",
                horse_number=2,
                horse_name="仔馬2",
                realized_speed_fig=90.0,
                realized_last3f=34.2,
                realized_closing_kick=0.6,
                realized_style=RunningStyle.STALK,
            ),
            RaceTelemetryRecord(
                race_id="202601010511",
                horse_number=3,
                horse_name="他産馬",
                realized_speed_fig=92.0,
                realized_last3f=33.6,
                realized_closing_kick=0.9,
                realized_style=RunningStyle.LEAD,
            ),
        ]
    )

    # レース2: 次走（同コース芝mile）
    r2 = [
        _runner("202602010511", 1, "仔馬1", 2),
        _runner("202602010511", 2, "仔馬2", 1),
        _runner("202602010511", 3, "他産馬", 3),
    ]
    repo.ingest_entries(r2)

    # 単発 enrich_entries での期待値を取得
    r1_single, _ = store.enrich_entries(r1, overwrite_core_stats=True)
    r2_single, _ = store.enrich_entries(r2, overwrite_core_stats=True)

    # レース1: 事前履歴ゼロのため同レース内の他産駒結果に一切影響されず事前平均 0.07 のみ
    assert r1_single[0].sire_cond_win_rate == pytest.approx(0.07)
    assert r1_single[1].sire_cond_win_rate == pytest.approx(0.07)
    assert r1_single[0].prev_last3f_rank_pct == pytest.approx(0.5)
    assert r1_single[0].recent3_top2_last3f_rate == pytest.approx(0.15)

    # レース2: キズナは過去2走1勝 -> (1 + 0.07*25) / (2 + 25) = 2.75 / 27
    expected_kizuna_wr = round((1.0 + 0.07 * 25.0) / (2.0 + 25.0), 4)
    # 仔馬1は前走上がり1位/3頭 -> rank_pct=1.0, top2率=(1+0.15)/2=0.575
    # 仔馬2は前走上がり3位/3頭 -> rank_pct=0.0, top2率=(0+0.15)/2=0.075
    assert r2_single[0].sire_cond_win_rate == pytest.approx(expected_kizuna_wr)
    assert r2_single[0].sire_closing_kick_avg == pytest.approx(round((1.4 + 0.6) / 22.0, 4))
    assert r2_single[0].prev_last3f_rank_pct == pytest.approx(1.0)
    assert r2_single[0].recent3_top2_last3f_rate == pytest.approx(0.575)
    assert r2_single[1].prev_last3f_rank_pct == pytest.approx(0.0)
    assert r2_single[1].recent3_top2_last3f_rate == pytest.approx(0.075)

    # インメモリ高速一括再構築と100%一致することを検証
    rb_stats = store.rebuild_chronological_features(since_race_id="")
    assert rb_stats["rebuilt_races"] == 2
    r1_rebuilt = repo.get_race_entries("202601010511")
    r2_rebuilt = repo.get_race_entries("202602010511")

    for s_ent, b_ent in zip([*r1_single, *r2_single], [*r1_rebuilt, *r2_rebuilt], strict=True):
        assert b_ent.sire_name == s_ent.sire_name
        assert b_ent.bms_name == s_ent.bms_name
        assert b_ent.sire_cond_win_rate == pytest.approx(s_ent.sire_cond_win_rate)
        assert b_ent.bms_cond_win_rate == pytest.approx(s_ent.bms_cond_win_rate)
        assert b_ent.sire_closing_kick_avg == pytest.approx(s_ent.sire_closing_kick_avg)
        assert b_ent.prev_last3f_rank_pct == pytest.approx(s_ent.prev_last3f_rank_pct)
        assert b_ent.recent3_top2_last3f_rate == pytest.approx(s_ent.recent3_top2_last3f_rate)

    repo.close()


def test_41d_training_and_legacy_36d_booster_compatibility(tmp_path: Path) -> None:
    """41次元モデル学習および旧36次元ブースターのスライス後方互換推論を検証する。"""
    completed: dict[str, list[HorseEntry]] = {}
    for r_idx in range(1, 9):
        rid = f"2026010{r_idx}0511"
        runners: list[HorseEntry] = []
        for h_num in range(1, 7):
            is_win = h_num == 1
            runners.append(
                HorseEntry(
                    race_id=rid,
                    race_name="テストレース",
                    course="東京芝1600m",
                    track_condition="良",
                    horse_number=h_num,
                    horse_name=f"Horse_{r_idx}_{h_num}",
                    jockey_name=f"J{h_num}",
                    weight_carried=56.0,
                    odds=2.5 + h_num * 1.5,
                    last_3f_avg=34.0 + h_num * 0.4,
                    speed_index=100.0 - h_num * 2.5,
                    running_style=RunningStyle.STALK,
                    finish_position=h_num,
                    prev_last3f_rank_pct=1.0 if is_win else 0.3,
                    recent3_top2_last3f_rate=0.78 if is_win else 0.10,
                    sire_cond_win_rate=0.14 if is_win else 0.05,
                    bms_cond_win_rate=0.12 if is_win else 0.06,
                    sire_closing_kick_avg=0.9 if is_win else -0.2,
                )
            )
        completed[rid] = runners

    model_41 = tmp_path / "lgbm_41.txt"
    _, metrics = train_and_evaluate_from_races(
        completed_races=completed,
        val_ratio=0.25,
        num_boost_round=15,
        model_out_path=model_41,
    )
    assert len(FEATURE_NAMES) == 41
    assert len(metrics.feature_importances) == 41
    p41 = QuantitativePredictor(model_path=model_41)
    assert p41.is_trained is True

    # 旧36次元のみのダミー LightGBM ブースターを生成してロード互換を検証
    sample_race = list(completed.values())[0]
    mat_41 = build_feature_matrix(sample_race)
    assert mat_41.shape == (6, 41)
    mat_36 = np.vstack([mat_41[:, :36], mat_41[:, :36], mat_41[:, :36]])
    labels_36 = np.array([1, 0, 0, 0, 0, 0] * 3, dtype=np.int32)
    ds_36 = lgb.Dataset(mat_36, label=labels_36, feature_name=list(FEATURE_NAMES[:36]))
    booster_36 = lgb.train(
        {"objective": "binary", "num_leaves": 4, "min_data_in_leaf": 1, "verbosity": -1},
        ds_36,
        num_boost_round=5,
    )
    model_36 = tmp_path / "lgbm_36.txt"
    booster_36.save_model(str(model_36))

    p36 = QuantitativePredictor(model_path=model_36)
    assert p36.is_trained is True
    probs_36, _ = p36.score_pure_probs(sample_race)
    assert float(probs_36.sum()) == pytest.approx(1.0, abs=1e-5)


def test_live_pipeline_auto_fetches_missing_pedigrees_and_cli(tmp_path: Path) -> None:
    """live-race 実行時に未登録馬がいれば shutuba_past.html を自動取得し格納する。"""
    db_path = tmp_path / "live_ped.duckdb"
    repo = RaceDataRepository(db_path)
    store = DuckDBFeatureStore(repo)
    settings = Settings(duckdb_path=db_path)
    predictor = QuantitativePredictor()
    analyzer = GeminiRaceAnalyzer(settings=settings)
    pipeline = HybridKeibaPipeline(
        repository=repo, predictor=predictor, analyzer=analyzer, settings=settings
    )

    shutuba_html = """
    <html><body>
      <div class="RaceList_Item02">
        <h1 class="RaceName">ライブ血統テスト</h1>
        <div class="RaceData01">15:30発走 / 芝右 1600m / 天候:晴 / 馬場:良</div>
      </div>
      <table>
        <tr><th>枠</th><th>馬番</th><th>馬名</th><th>斤量</th><th>騎手</th><th>単勝オッズ</th></tr>
        <tr><td>1</td><td>1</td><td>ライブホースA</td><td>56.0</td><td>騎手A</td><td>---.-</td></tr>
        <tr><td>2</td><td>2</td><td>ライブホースB</td><td>56.0</td><td>騎手B</td><td>---.-</td></tr>
      </table>
    </body></html>
    """
    shutuba_past_html = _make_past_html(
        [
            ("ライブホースA", "キタサンブラック", "母A", "キングヘイロー"),
            ("ライブホースB", "イクイノックス", "母B", "ブラックタイド"),
        ]
    )
    odds_win = json.dumps(
        {
            "data": {
                "official_datetime": "2026-12-19 10:00:00",
                "odds": {"1": {"01": ["2.5", "0", "1"], "02": ["3.8", "0", "2"]}},
            }
        }
    )

    class _LiveAndPastFetcher:
        def fetch_html_text(self, url: str) -> str:
            if "shutuba_past.html" in url:
                return shutuba_past_html
            if "shutuba.html" in url:
                return shutuba_html
            if "type=1&" in url:
                return odds_win
            raise ValueError(f"unexpected {url}")

    resp = execute_live_race_pipeline(
        repository=repo,
        feature_store=store,
        pipeline=pipeline,
        predictor=predictor,
        settings=settings,
        fetcher=_LiveAndPastFetcher(),
        race_or_url="202609050511",
        norm_race_id_override="202612190911",
        dry_run=True,
        include_exotic_odds=False,
    )
    assert resp.ingested_horses == 2
    peds = repo.get_pedigree_map(["ライブホースA", "ライブホースB"])
    assert peds["ライブホースA"].sire_name == "キタサンブラック"
    assert peds["ライブホースA"].bms_name == "キングヘイロー"
    assert peds["ライブホースB"].sire_name == "イクイノックス"
    entries_db = repo.get_race_entries("202612190911")
    assert entries_db[0].sire_name == "キタサンブラック"
    assert entries_db[0].bms_name == "キングヘイロー"
    repo.close()

    # rebuild-features CLI の正常終了確認
    rb_out = json.loads(run_cli(["--db", str(db_path), "rebuild-features"]))
    assert rb_out["rebuilt_races"] == 1
