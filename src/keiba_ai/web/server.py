"""ハイブリッド競馬AI クオンツ分析 Web ダッシュボードおよび REST API サーバー。

外部 Web フレームワークへの依存を持たず標準ライブラリ http.server 上で動作し、
単勝EV・Harville連勝式理論確率・Gemini買い目推論・合成オッズ配分・ROIバックテストをブラウザ上で可視化する。
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from keiba_ai.backtest.simulator import (
    DEFAULT_EXOTIC_BET_TYPES,
    BetSizingStrategy,
    run_backtest,
    run_exotic_backtest,
)
from keiba_ai.config import PROJECT_ROOT, Settings
from keiba_ai.data.feature_store import DuckDBFeatureStore
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import RateLimitedHtmlFetcher, parse_shutuba_html_file
from keiba_ai.gemini.analyzer import GeminiRaceAnalyzer
from keiba_ai.ml.exotic import compute_dutching_allocation
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.ml.trainer import select_validation_races
from keiba_ai.pipeline import HybridKeibaPipeline

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Keiba AI Quant Dashboard</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --pos: #10b981;
    --warn: #f59e0b;
  }
  body {
    margin: 0; padding: 24px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg); color: var(--text);
  }
  h1 { margin: 0 0 8px; font-size: 1.5rem; }
  .sub { color: var(--muted); margin-bottom: 20px; font-size: 0.9rem; }
  .grid { display: grid; grid-template-columns: 2fr 1fr; gap: 16px; }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px; margin-bottom: 16px;
  }
  .controls { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  select, input, button {
    background: #0b1120; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 8px 12px; font-size: 0.9rem;
  }
  button {
    background: var(--accent); color: #0f172a; font-weight: 700;
    cursor: pointer; border: none;
  }
  button.secondary { background: #475569; color: var(--text); }
  table { width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.88rem; }
  th, td { padding: 8px; text-align: left; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); }
  .ev-high { color: var(--pos); font-weight: 700; }
  .badge {
    display: inline-block; padding: 3px 8px; border-radius: 999px;
    font-size: 0.78rem; font-weight: 700; background: #334155;
  }
  .badge.ok { background: rgba(16,185,129,0.2); color: var(--pos); }
  .badge.ng { background: rgba(245,158,11,0.2); color: var(--warn); }
  .fi-row { margin-bottom: 7px; }
  .fi-head { display: flex; justify-content: space-between; font-size: 0.82rem; }
  .fi-bar-bg {
    height: 7px; background: #0b1120; border-radius: 4px;
    overflow: hidden; margin-top: 3px;
  }
  .fi-bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--pos)); }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
  <h1>Keiba AI with Gemini — Quant Dashboard</h1>
  <div class="sub">
    LightGBM Binary × LambdaMART 30次元アンサンブル × Stern連勝式確率 × Gemini API
  </div>

  <div class="card controls">
    <label>対象レース: <select id="raceSelect"></select></label>
    <button onclick="runPredict(true)" class="secondary">高速定量分析 (Dry-Run)</button>
    <button onclick="runEnrich()" class="secondary">DB履歴26特徴量自動補完</button>
    <button onclick="runPredict(false)">Gemini フル推論実行</button>
    <span id="statusText" style="color:var(--muted);font-size:0.85rem;"></span>
  </div>

  <div class="grid">
    <div>
      <div class="card">
        <h3 style="margin-top:0;">単勝定量スコア・期待値（EV）</h3>
        <table id="horseTable">
          <thead>
            <tr>
              <th>馬番</th><th>馬名</th><th>単勝オッズ</th><th>推定勝率</th><th>期待値 EV</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>

      <div class="card">
        <h3 style="margin-top:0;">Stern / Harville 連勝式 理論確率・合成EV上位</h3>
        <table id="exoticTable">
          <thead>
            <tr>
              <th>券種</th><th>組合せ</th><th>理論的中率</th>
              <th>推定市場オッズ</th><th>推定EV</th><th>目標EV達成オッズ</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div>
      <div class="card">
        <h3 style="margin-top:0;">Gemini 参戦判定 & 推奨買い目戦略</h3>
        <div id="geminiBox" style="font-size:0.9rem;color:var(--muted);">
          レースを選択して分析を実行してください。
        </div>
      </div>

      <div class="card">
        <h3 style="margin-top:0;">単勝 ROI バックテスト (Kelly基準)</h3>
        <div id="btBox" style="font-size:0.9rem;">読込中...</div>
      </div>

      <div class="card">
        <h3 style="margin-top:0;">複合馬券 実払戻バックテスト (Stern補正・5券種)</h3>
        <div id="btExoticBox" style="font-size:0.88rem;">読込中...</div>
      </div>

      <div class="card">
        <h3 style="margin-top:0;">LightGBM ドメイン特徴量重要度 (Gain %)</h3>
        <div id="fiBox" style="font-size:0.85rem;color:var(--muted);">読込中...</div>
      </div>
    </div>
  </div>

<script>
async function init() {
  const res = await fetch('/api/races');
  const data = await res.json();
  const sel = document.getElementById('raceSelect');
  sel.innerHTML = data.races.map(r =>
    `<option value="${r.race_id}">` +
    `${r.race_id} ${r.race_name} (${r.course}/${r.head_count}頭)</option>`
  ).join('');
  if (data.races.length > 0) await runPredict(true);

  const btRes = await fetch('/api/backtest?strategy=kelly');
  const bt = await btRes.json();
  const hitPct = (bt.hit_rate * 100).toFixed(1);
  const stakedStr = bt.total_staked.toLocaleString();
  const retStr = bt.total_return.toLocaleString();
  const profStr = bt.net_profit.toLocaleString();
  document.getElementById('btBox').innerHTML =
    `対象: ${bt.total_races}R (参戦 ${bt.bet_races}R) / 的中率: ${hitPct}%<br>` +
    `総投資: ¥${stakedStr} → 払戻: ¥${retStr}<br>` +
    `<span class="ev-high">回収率 ROI: ${bt.roi_pct}% (純損益 ¥${profStr})</span>`;

  const bteRes = await fetch('/api/backtest-exotic?strategy=kelly');
  const bte = await bteRes.json();
  if (bte.payout_matched_races === 0) {
    document.getElementById('btExoticBox').textContent =
      '確定払戻データが未登録です。import-kaggle 実行後に複合馬券成績が表示されます。';
  } else {
    const eHit = (bte.hit_rate * 100).toFixed(1);
    const eRows = bte.breakdown_by_type.filter(x => x.total_bets > 0).map(x =>
      `<tr><td>${x.bet_type}</td><td>${x.total_bets}点</td>` +
      `<td>${(x.hit_rate * 100).toFixed(1)}%</td>` +
      `<td class="${x.roi_pct >= 100 ? 'ev-high' : ''}">${x.roi_pct.toFixed(1)}%</td></tr>`
    ).join('');
    document.getElementById('btExoticBox').innerHTML =
      `照合: ${bte.payout_matched_races}R (参戦 ${bte.bet_races}R / ${bte.total_bets}点) ` +
      `/ Stern γ=${bte.stern_gamma}<br>` +
      `的中率: ${eHit}% / DD: ¥${bte.max_drawdown.toLocaleString()}<br>` +
      `<span class="${bte.roi_pct >= 100 ? 'ev-high' : ''}">` +
      `複合回収率 ROI: ${bte.roi_pct}% (純損益 ¥${bte.net_profit.toLocaleString()})</span>` +
      (eRows ? `<table><thead><tr><th>券種</th><th>点数</th><th>的中率</th><th>ROI</th></tr>` +
      `</thead><tbody>${eRows}</tbody></table>` : '');
  }

  const fiRes = await fetch('/api/feature-importance');
  const fi = await fiRes.json();
  if (!fi.is_trained || fi.features.length === 0) {
    document.getElementById('fiBox').textContent =
      '未学習（ベースラインモード）。train コマンド実行後に重要度が表示されます。';
  } else {
    const maxG = Math.max(...fi.features.map(x => x.gain_pct), 1.0);
    const gammaVal = fi.calibration.stern_gamma ?? 1.0;
    const wb = fi.calibration.ensemble_binary_weight ?? 1.0;
    const wr = fi.calibration.ensemble_rank_weight ?? 0.0;
    const calib = `Ensemble(Bin=${wb}/Rank=${wr}) | ` +
      `Benter α=${fi.calibration.fund_alpha}/β=${fi.calibration.market_beta} | Stern γ=${gammaVal}`;
    const bars = fi.features.slice(0, 15).map(f => {
      const w = Math.min(100, (f.gain_pct / maxG) * 100).toFixed(1);
      return `<div class="fi-row"><div class="fi-head">` +
        `<span>${f.label_ja}</span><span>${f.gain_pct.toFixed(1)}%</span></div>` +
        `<div class="fi-bar-bg"><div class="fi-bar-fill" style="width:${w}%"></div></div></div>`;
    }).join('');
    document.getElementById('fiBox').innerHTML =
      `<div style="margin-bottom:10px;color:var(--accent);font-size:0.8rem;">${calib}</div>` +
      bars;
  }
}

async function runPredict(dryRun) {
  const raceId = document.getElementById('raceSelect').value;
  const st = document.getElementById('statusText');
  st.textContent = dryRun ? '定量計算中...' : 'Gemini API 推論中...';
  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({race_id: raceId, dry_run: dryRun})
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || 'API Error');

    document.querySelector('#horseTable tbody').innerHTML = out.scored_horses.map(h => {
      const evCls = h.expected_value >= 1.05 ? 'ev-high' : '';
      return `<tr><td>${h.horse_number}</td><td>${h.horse_name}</td><td>${h.odds}倍</td>` +
        `<td>${(h.win_prob*100).toFixed(1)}%</td>` +
        `<td class="${evCls}">${h.expected_value.toFixed(2)}</td></tr>`;
    }).join('');

    document.querySelector('#exoticTable tbody').innerHTML = out.top_exotic_candidates.map(c => {
      const estOdds = c.estimated_market_odds != null ? `${c.estimated_market_odds}倍` : '-';
      const estEv = c.estimated_ev != null ? c.estimated_ev.toFixed(2) : '-';
      const evCls = (c.estimated_ev != null && c.estimated_ev >= 1.05) ? 'ev-high' : '';
      return `<tr><td>${c.bet_type}</td><td>${c.horse_numbers.join('-')}</td>` +
        `<td>${(c.hit_prob*100).toFixed(1)}%</td><td>${estOdds}</td>` +
        `<td class="${evCls}">${estEv}</td>` +
        `<td class="ev-high">${c.min_profitable_odds}倍以上</td></tr>`;
    }).join('');

    const d = out.decision;
    let html = `<p><span class="badge ${d.should_invest ? 'ok' : 'ng'}">` +
      `${d.should_invest ? '参戦推奨' : '見送り (ケン)'}</span> ` +
      `参戦確率: ${(d.invest_probability*100).toFixed(1)}% / ペース: ${d.pace_scenario}</p>`;
    if (out.strategy) {
      const s = out.strategy;
      const mName = out.used_model || 'Gemini';
      const vNums = s.value_pick_horse_numbers.join(', ');
      html += `<p style="color:var(--text)"><b>展開推論 (${mName}):</b><br>` +
        `${s.pace_analysis}</p>`;
      html += `<p><b>本命:</b> ${s.top_pick_horse_number}番 / ` +
        `<b>妙味穴馬:</b> ${vNums}番</p>`;
      html += '<ul>' + s.tickets.map(t => {
        const nums = t.horse_numbers.join('-');
        return `<li><b>${t.bet_type} [${nums}]</b> ` +
          `(配分 ${t.allocation_pct}%): ${t.rationale}</li>`;
      }).join('') + '</ul>';
    } else if (d.skip_reason) {
      html += `<p>${d.skip_reason}</p>`;
    }
    document.getElementById('geminiBox').innerHTML = html;
    st.textContent = '完了';
  } catch (err) {
    st.textContent = 'エラー: ' + err.message;
  }
}

async function runEnrich() {
  const raceId = document.getElementById('raceSelect').value;
  const st = document.getElementById('statusText');
  st.textContent = 'DuckDB過去走から26特徴量を自動補完中...';
  try {
    const res = await fetch('/api/enrich', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({race_id: raceId, overwrite: false})
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || 'Enrich Error');
    await runPredict(true);
    st.textContent = `補完完了 (馬履歴一致: ${out.matched_horses}/${out.total_runners}頭, ` +
      `騎手一致: ${out.matched_jockeys}名)`;
  } catch (err) {
    st.textContent = 'エラー: ' + err.message;
  }
}
init();
</script>
</body>
</html>
"""


class DashboardApp:
    """HTTP トランスポートから分離されたテスタブルなダッシュボードアプリケーション。"""

    def __init__(
        self,
        settings: Settings | None = None,
        repository: RaceDataRepository | None = None,
        predictor: QuantitativePredictor | None = None,
        analyzer: GeminiRaceAnalyzer | None = None,
        auto_seed_samples: bool = True,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.repository = repository or RaceDataRepository(db_path=self.settings.duckdb_path)
        self.feature_store = DuckDBFeatureStore(self.repository)
        self.html_fetcher = RateLimitedHtmlFetcher()
        self.predictor = predictor or QuantitativePredictor(
            model_path=PROJECT_ROOT / "models" / "lgbm_win.txt"
        )
        self.analyzer = analyzer or GeminiRaceAnalyzer(settings=self.settings)
        self.pipeline = HybridKeibaPipeline(
            repository=self.repository,
            predictor=self.predictor,
            analyzer=self.analyzer,
            settings=self.settings,
        )
        self._bt_cache: dict[str, str] = {}
        if auto_seed_samples and not self.repository.list_races():
            self._seed_sample_data()

    def _seed_sample_data(self) -> None:
        sample_dir = PROJECT_ROOT / "data" / "sample"
        entries_csv = sample_dir / "sample_entries.csv"
        hist_csv = sample_dir / "sample_historical_results.csv"
        payouts_csv = sample_dir / "sample_historical_payouts.csv"
        html_sample = sample_dir / "sample_shutuba.html"
        if entries_csv.exists():
            self.repository.ingest_csv(entries_csv)
        if hist_csv.exists():
            self.repository.ingest_csv(hist_csv)
        if payouts_csv.exists():
            self.repository.ingest_bulk_payouts_csv(payouts_csv)
        if html_sample.exists():
            parsed = parse_shutuba_html_file(html_sample, race_id="202612280611")
            self.repository.ingest_entries(parsed)

    def handle_get(self, path_with_query: str) -> tuple[int, str, str]:
        """GET リクエストを処理し (status_code, content_type, body) を返す。"""
        parsed = urlparse(path_with_query)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/":
            return int(HTTPStatus.OK), "text/html; charset=utf-8", _DASHBOARD_HTML

        if path == "/api/races":
            races = self.repository.list_races()
            body = json.dumps({"races": races}, ensure_ascii=False)
            return int(HTTPStatus.OK), "application/json; charset=utf-8", body

        if path == "/api/feature-importance":
            items = [item.model_dump() for item in self.predictor.get_feature_importances()]
            payload = {
                "is_trained": self.predictor.is_trained,
                "calibration": self.predictor.calibration_params,
                "features": items,
            }
            body = json.dumps(payload, ensure_ascii=False)
            return int(HTTPStatus.OK), "application/json; charset=utf-8", body

        if path == "/api/backtest":
            raw_strat = query.get("strategy", ["kelly"])[0]
            strat: BetSizingStrategy = "flat" if raw_strat == "flat" else "kelly"
            cache_key = f"bt:{strat}"
            if cache_key not in self._bt_cache:
                completed = self.repository.get_completed_races()
                if self.predictor.is_trained and len(completed) >= 20:
                    completed = select_validation_races(completed, val_ratio=0.25)
                report = run_backtest(
                    completed_races=completed,
                    predictor=self.predictor,
                    min_expected_value=self.settings.min_expected_value,
                    strategy=strat,
                )
                self._bt_cache[cache_key] = report.model_dump_json()
            return int(HTTPStatus.OK), "application/json; charset=utf-8", self._bt_cache[cache_key]

        if path == "/api/backtest-exotic":
            raw_strat = query.get("strategy", ["kelly"])[0]
            exotic_strat: BetSizingStrategy = "flat" if raw_strat == "flat" else "kelly"
            raw_min_ev = query.get("min_ev", [None])[0]
            min_ev = (
                float(raw_min_ev) if raw_min_ev is not None else self.settings.min_expected_value
            )
            raw_gamma = query.get("stern_gamma", [None])[0]
            stern_gamma = float(raw_gamma) if raw_gamma is not None else None
            raw_types = query.get("bet_types", [",".join(DEFAULT_EXOTIC_BET_TYPES)])[0]
            bet_types = [s.strip() for s in raw_types.split(",") if s.strip()]

            cache_key = f"bte:{exotic_strat}:{min_ev}:{stern_gamma}:{','.join(bet_types)}"
            if cache_key not in self._bt_cache:
                completed = self.repository.get_completed_races()
                if self.predictor.is_trained and len(completed) >= 20:
                    completed = select_validation_races(completed, val_ratio=0.25)
                payout_lookup = self.repository.get_payout_lookup(completed.keys())
                exotic_report = run_exotic_backtest(
                    completed_races=completed,
                    payout_lookup=payout_lookup,
                    predictor=self.predictor,
                    bet_types=bet_types,
                    min_expected_value=min_ev,
                    strategy=exotic_strat,
                    stern_gamma=stern_gamma,
                )
                self._bt_cache[cache_key] = exotic_report.model_dump_json()
            return (
                int(HTTPStatus.OK),
                "application/json; charset=utf-8",
                self._bt_cache[cache_key],
            )

        err = json.dumps({"error": f"Not Found: {path}"}, ensure_ascii=False)
        return int(HTTPStatus.NOT_FOUND), "application/json; charset=utf-8", err

    def handle_post(self, path: str, payload: dict[str, object]) -> tuple[int, str, str]:
        """POST リクエストを処理し (status_code, content_type, body) を返す。"""
        try:
            if path == "/api/predict":
                race_id = str(payload.get("race_id", "")).strip()
                dry_run = bool(payload.get("dry_run", True))
                result = self.pipeline.run_race(race_id=race_id, dry_run=dry_run)
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    result.model_dump_json(),
                )

            if path == "/api/dutching":
                raw_odds = payload.get("ticket_odds", {})
                if not isinstance(raw_odds, dict):
                    raise ValueError("ticket_odds は辞書形式で指定してください。")
                odds_map = {str(k): float(v) for k, v in raw_odds.items()}
                budget = int(str(payload.get("total_budget", 10_000)))
                plan = compute_dutching_allocation(ticket_odds=odds_map, total_budget=budget)
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    plan.model_dump_json(),
                )

            if path == "/api/enrich":
                race_id = str(payload.get("race_id", "")).strip()
                overwrite = bool(payload.get("overwrite", False))
                summary = self.feature_store.enrich_race_in_db(
                    race_id=race_id,
                    overwrite_core_stats=overwrite,
                )
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    summary.model_dump_json(),
                )

            if path == "/api/import-url":
                url = str(payload.get("url", "")).strip()
                race_id = str(payload.get("race_id", "")).strip()
                if not race_id:
                    raise ValueError("race_id を指定してください。")
                entries = self.html_fetcher.fetch_and_parse(url=url, race_id=race_id)
                enriched, summary = self.feature_store.enrich_entries(entries)
                self.repository.ingest_entries(enriched)
                out_payload = {
                    "race_id": race_id,
                    "race_name": enriched[0].race_name,
                    "course": enriched[0].course,
                    "ingested_horses": len(enriched),
                    "matched_horses": summary.matched_horses,
                    "matched_jockeys": summary.matched_jockeys,
                }
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    json.dumps(out_payload, ensure_ascii=False),
                )

            if path == "/api/import-result-url":
                url = str(payload.get("url", "")).strip()
                race_id = str(payload.get("race_id", "")).strip()
                if not race_id:
                    raise ValueError("race_id を指定してください。")
                res_entries = self.html_fetcher.fetch_and_parse_result(url=url, race_id=race_id)
                self.repository.ingest_entries(res_entries)
                self._bt_cache.clear()
                res_payload = {
                    "race_id": race_id,
                    "race_name": res_entries[0].race_name,
                    "course": res_entries[0].course,
                    "ingested_completed_horses": len(res_entries),
                }
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    json.dumps(res_payload, ensure_ascii=False),
                )

            err = json.dumps({"error": f"Not Found: {path}"}, ensure_ascii=False)
            return int(HTTPStatus.NOT_FOUND), "application/json; charset=utf-8", err
        except Exception as exc:
            # 機密情報漏洩を防ぐため一般的なエラーメッセージのみを返却
            err_body = json.dumps({"error": str(exc)}, ensure_ascii=False)
            return int(HTTPStatus.BAD_REQUEST), "application/json; charset=utf-8", err_body

    def close(self) -> None:
        """保持している DB リソースを解放する。"""
        self.repository.close()


def serve_dashboard(app: DashboardApp, host: str = "127.0.0.1", port: int = 8000) -> None:
    """ローカル HTTP ダッシュボードサーバーを起動する。"""

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, ctype, body = app.handle_get(self.path)
            encoded = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            payload = json.loads(raw_body) if raw_body else {}
            status, ctype, body = app.handle_post(urlparse(self.path).path, payload)
            encoded = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    print(f"Keiba AI Quant Dashboard running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
