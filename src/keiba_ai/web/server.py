"""ハイブリッド競馬AI クオンツ分析 Web ダッシュボードおよび REST API サーバー。

外部 Web フレームワークへの依存を持たず標準ライブラリ http.server 上で動作し、
単勝EV・Harville連勝式理論確率・Gemini買い目推論・合成オッズ配分・ROIバックテストをブラウザ上で可視化する。
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from keiba_ai.alpha import parse_alpha_overrides, run_ablation_study
from keiba_ai.backtest.simulator import (
    DEFAULT_EXOTIC_BET_TYPES,
    BetSizingStrategy,
    run_backtest,
    run_exotic_backtest,
)
from keiba_ai.backtest.walk_forward import run_walk_forward_backtest
from keiba_ai.config import PROJECT_ROOT, Settings
from keiba_ai.data.crawler import HistoricalJraCrawler, ingest_single_result_html
from keiba_ai.data.feature_store import DuckDBFeatureStore
from keiba_ai.data.repository import RaceDataRepository
from keiba_ai.data.scraper import (
    LiveHtmlFetcherProtocol,
    RateLimitedHtmlFetcher,
    parse_exotic_odds_spec,
    parse_live_day_race_items,
    parse_shutuba_html,
    parse_shutuba_html_file,
)
from keiba_ai.gemini.analyzer import GeminiRaceAnalyzer
from keiba_ai.ml.exotic import build_ticket_portfolio_sheet, compute_dutching_allocation
from keiba_ai.ml.predictor import QuantitativePredictor
from keiba_ai.ml.trainer import select_validation_races
from keiba_ai.pipeline import (
    HybridKeibaPipeline,
    execute_live_race_pipeline,
    execute_place_ev_pipeline,
    run_place_ev_for_stored_race,
    scan_live_day_races,
    sync_intraday_prior_results,
)
from keiba_ai.review.engine import run_race_review
from keiba_ai.schemas import (
    HorseEntry,
    HybridPipelineResult,
    ScoreMode,
    WalkForwardReport,
    Win5StrategyMode,
)
from keiba_ai.win5 import compare_win5_days, run_win5_simulation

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
  <h1>Keiba AI with Gemini — Quant Dashboard <span class="badge ok">v1.12.0</span></h1>
  <div class="sub">
    41次元Benter較正（Pureアンカー×コース傾向ベイズ馬券内EV）× 市場ハック × 先行R同期
    × WIN5最適化 × AI回顧ループ
  </div>

  <div class="card controls" style="border-color:rgba(56,189,248,0.45);">
    <b style="color:var(--accent);">当日JRA直結:</b>
    <input id="liveDateInput" type="date" style="width:132px;" title="JRA開催日">
    <button onclick="loadLiveDayRaces()" class="secondary">開催レース一覧読込</button>
    <select id="liveRaceSelect" onchange="onLiveRacePick()" style="min-width:190px;">
      <option value="">(一覧読込または右欄へID直接入力)</option>
    </select>
    <input id="liveRaceInput" type="text"
      placeholder="12桁 race_id (例: 202609050311) または出馬表URL"
      style="width:210px;">
    <label style="font-size:0.8rem;color:var(--pos);"
      title="予想前に同日の確定済み先行R結果を自動同期して当日馬場バイアス・台帳精算を更新">
      <input id="syncIntradayToggle" type="checkbox" checked> 先行R自動同期
    </label>
    <button onclick="runLiveRace(true)" class="secondary">出馬表+実オッズ取得 & 定量予想</button>
    <button onclick="runPlaceEv(true)" class="secondary"
      title="Pureアンカー×コース過去傾向で馬券内EVランキングを算出（木曜HTML対応）">
      馬券内EVランキング (Live)
    </button>
    <button onclick="runLiveRace(false)">一括取得 & Geminiフル予想</button>
    <button onclick="runScanDay()" class="secondary"
      title="選択日の後半特別・メイン戦(9R〜12R)を自動巡回し高EV歪みレースを選別">後半戦(9-12R)高EVスキャン</button>
    <button onclick="toggleWin5Panel()" class="secondary"
      title="WIN5期待値シミュレーション・大衆AI逆張りフォーメーション・土日比較">WIN5逆張り&土日比較</button>
    <button onclick="runSettleDay()" class="secondary"
      title="選択日の確定済み結果・払戻を一括取得し台帳精算と自動回顧を実行">当日結果回収&自動回顧</button>
  </div>

  <div id="win5Card" class="card" style="display:none;border-color:rgba(56,189,248,0.55);">
    <h3 style="margin-top:0;">
      WIN5 専用期待値シミュレーター & 大衆AI逆張りフォーメーション / 土日比較
    </h3>
    <div class="controls" style="margin-bottom:10px;">
      <label>対象日A:
        <input id="win5DateInput" type="date" style="width:132px;">
      </label>
      <label>比較日B(任意・土日比較):
        <input id="win5CompareDateInput" type="date" style="width:132px;">
      </label>
      <label>WIN5予算(円):
        <input id="win5BudgetInput" type="number" value="6000" min="100" step="500"
          style="width:92px;">
      </label>
      <label>CO加算(万円):
        <input id="win5CarryoverManInput" type="number" value="0" min="0" step="1000"
          style="width:86px;">
      </label>
      <label>戦略:
        <select id="win5StrategySelect">
          <option value="ev_anti_crowd" selected>大衆AI逆張りEV最適</option>
          <option value="balanced">バランス (EV×突破率)</option>
          <option value="hit_prob">5R突破確率最大化</option>
        </select>
      </label>
      <button onclick="runWin5Sim(false)">単日WIN5フォーメーション算出</button>
      <button onclick="runWin5Sim(true)" class="secondary">2開催日(土 vs 日)期待値比較</button>
    </div>
    <div id="win5Summary" style="font-size:0.86rem;color:var(--muted);margin-bottom:8px;">
      開催日を指定してWIN5シミュレーションを実行してください。
    </div>
    <table id="win5Table">
      <thead>
        <tr>
          <th>Leg</th><th>開催R (発走)</th><th>レース名 (コース)</th>
          <th>役割 / 人気トラップ判定</th><th>推奨選定馬 (WIN5エッジ)</th><th>突破率</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
    <div id="win5TopCombos" style="font-size:0.8rem;color:var(--muted);margin-top:8px;"></div>
  </div>

  <div id="scanCard" class="card" style="display:none;border-color:rgba(16,185,129,0.45);">
    <h3 style="margin-top:0;">当日お宝・オッズ歪みレース自動スクリーニング結果 (クリックで切替)</h3>
    <div id="scanSummary" style="font-size:0.85rem;color:var(--muted);margin-bottom:6px;"></div>
    <table id="scanTable">
      <thead>
        <tr>
          <th>判定</th><th>開催R</th><th>レース名 (コース)</th>
          <th>最大実EV</th><th>最大歪み</th><th>構造</th>
          <th>純粋ML1位</th><th>最有力買い目</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="card controls">
    <label>対象レース: <select id="raceSelect" onchange="runPredict(true)"></select></label>
    <label>推論モデル:
      <select id="scoreModeSelect" onchange="onScoreModeChange()">
        <option value="benter">Benter 市場統合 (確定オッズ×ML)</option>
        <option value="pure">Pure ML 完全オッズ非参照 (純粋実力・穴馬発掘)</option>
      </select>
    </label>
    <label style="font-size:0.84rem;" title="過去回顧シグナルによる上限付き微小勝率・EV補正">
      <input id="fbEvToggle" type="checkbox" checked onchange="runPredict(true)"> 回顧FB微小EV補正
    </label>
    <button onclick="runPredict(true)" class="secondary">高速定量分析 (Dry-Run)</button>
    <button onclick="runEnrich()" class="secondary">DB履歴特徴量自動補完</button>
    <button onclick="runPredict(false)">Gemini フル推論実行</button>
    <button onclick="runRaceReview(true)" class="secondary"
      title="選択中の確定レースをAPIコスト0で定量回顧・次走タグ抽出">定量自動回顧</button>
    <button onclick="runRaceReview(false)"
      title="Gemini Interactions APIで敗因と反省ルールを深掘り生成">Gemini深掘り回顧</button>
    <span id="statusText" style="color:var(--muted);font-size:0.85rem;"></span>
    <div style="width:100%;display:flex;gap:12px;flex-wrap:wrap;font-size:0.8rem;
      color:var(--muted);padding-top:4px;border-top:1px solid var(--border);">
      <b style="color:var(--accent);">市場ハック個別ON/OFF:</b>
      <label><input class="alpha-toggle" data-mod="intraday_bias"
        type="checkbox" checked onchange="runPredict(true)"> ①当日馬場バイアス</label>
      <label><input class="alpha-toggle" data-mod="crowd_shield"
        type="checkbox" onchange="runPredict(true)"> ②大衆AI逆張り</label>
      <label><input class="alpha-toggle" data-mod="trouble_notes"
        type="checkbox" checked onchange="runPredict(true)"> ③不利・条件触媒</label>
      <label><input class="alpha-toggle" data-mod="odds_momentum"
        type="checkbox" checked onchange="runPredict(true)"> ④時系列オッズ防衛</label>
      <label><input class="alpha-toggle" data-mod="pace_exotics"
        type="checkbox" checked onchange="runPredict(true)"> ⑤展開相関MC連勝式</label>
      <label><input class="alpha-toggle" data-mod="selectivity_gate"
        type="checkbox" checked onchange="runPredict(true)"> ⑥超効率市場ケン</label>
    </div>
  </div>

  <div class="grid">
    <div>
      <div class="card">
        <h3 style="margin-top:0;">予算別・推奨馬券購入シート (JRA 100円単位自動配分)</h3>
        <div class="controls" style="margin-bottom:8px;">
          <label>予算(円):
            <input id="budgetInput" type="number" value="5000" min="100" step="500"
              style="width:95px;">
          </label>
          <label>配分方式:
            <select id="allocModeSelect" onchange="updatePortfolio()">
              <option value="formation" selected>自動フォーメーション (混戦度連動)</option>
              <option value="kelly">Kelly 期待値最適配分</option>
              <option value="dutching">均等払戻ダッチング</option>
              <option value="gemini">Gemini 推奨比率優先</option>
            </select>
          </label>
          <label>最大点数:
            <select id="maxTicketsSelect" onchange="updatePortfolio()">
              <option value="3">3点</option>
              <option value="5" selected>5点</option>
              <option value="6">6点</option>
            </select>
          </label>
          <button onclick="updatePortfolio()" class="secondary">100円単位シート再計算</button>
          <button onclick="recordLedger()">台帳へ記録</button>
        </div>
        <div class="controls" style="margin-bottom:8px;">
          <input id="realOddsInput" type="text"
            placeholder="連勝式実オッズ入力 (例: 馬連1-4=9.8, ワイド1-4=3.9-4.5)"
            style="flex:1;min-width:240px;">
          <button onclick="submitRealOdds()" class="secondary">実オッズ登録・歪み再評価</button>
        </div>
        <div id="portfolioSummary" style="font-size:0.86rem;color:var(--muted);">算出待機中...</div>
        <table id="portfolioTable">
          <thead>
            <tr>
              <th>券種</th><th>買い目</th><th>的中率</th><th>推定オッズ</th>
              <th>推定EV</th><th>推奨購入額</th><th>的中時想定払戻</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>

      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;
          flex-wrap:wrap;gap:8px;margin-bottom:8px;">
          <h3 style="margin:0;">Pureアンカー × コース傾向ベイズ補正・馬券内EV & 単勝定量スコア</h3>
          <div style="display:flex;gap:8px;align-items:center;font-size:0.82rem;">
            <label>並び順:
              <select id="horseSortSelect" onchange="renderHorseTable()">
                <option value="place_ev" selected>馬券内EV順 (複勝期待値)</option>
                <option value="win_ev">単勝EV順</option>
                <option value="horse_number">馬番順</option>
              </select>
            </label>
            <button onclick="runPlaceEv(false)" class="secondary" style="padding:5px 10px;">
              選択Rで馬券内EV再算出
            </button>
          </div>
        </div>
        <div id="courseProfileBar"
          style="display:none;margin-bottom:8px;padding:8px 10px;border-radius:6px;
          background:rgba(56,189,248,0.08);border:1px solid rgba(56,189,248,0.3);
          font-size:0.82rem;">
        </div>
        <table id="horseTable">
          <thead>
            <tr>
              <th>馬番</th><th>馬名</th><th>単勝(人気)</th>
              <th>純粋ML勝率(順位)</th><th>コース傾向合致</th>
              <th>真の馬券内率 (複想定)</th><th>馬券内EV (#順位)</th>
              <th>市場乖離 / 回顧FB</th><th>適用単勝(EV)</th>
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
        <h3 style="margin-top:0;">実戦ベット台帳 & 自動精算スコアボード</h3>
        <div id="ledgerBox" style="font-size:0.85rem;">読込中...</div>
      </div>

      <div class="card" style="border-color:rgba(16,185,129,0.45);">
        <h3 style="margin-top:0;">AI自動回顧 & 次走反省ループ (敗因診断・次走特注馬)</h3>
        <div id="reviewBox" style="font-size:0.84rem;">読込中...</div>
      </div>

      <div class="card">
        <h3 style="margin-top:0;">ウォークフォワード時系列検証 (Expanding-Window)</h3>
        <div id="wfBox" style="font-size:0.86rem;">読込中...</div>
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
        <h3 style="margin-top:0;">JRA 過去レースDB蓄積状況 & 再開対応クローラー</h3>
        <div id="crawlStatusBox" style="font-size:0.84rem;margin-bottom:8px;">読込中...</div>
        <div class="controls">
          <input id="crawlStartInput" type="text" value="2026-10-01" style="width:96px;"
            title="開始日 YYYY-MM-DD (最新シーズン: 2026-10-01 / 全期間: 2021-08-01)">
          <input id="crawlMaxInput" type="number" value="36" min="1" max="500" style="width:66px;"
            title="1バッチ取得上限レース数">
          <button onclick="runCrawlBatch()" class="secondary">差分バッチ取得</button>
          <button onclick="runRebuildFeatures()" class="secondary"
            title="逆順バックフィル後に時系列昇順でゼロリーク特徴量を一括再計算">PIT再構築</button>
        </div>
      </div>

      <div class="card">
        <h3 style="margin-top:0;">LightGBM ドメイン特徴量重要度 (Gain %)</h3>
        <div id="fiBox" style="font-size:0.85rem;color:var(--muted);">読込中...</div>
      </div>
    </div>
  </div>

<script>
window._lastPredictResult = null;
window._lastPortfolioSheet = null;

function renderEquitySvg(curve) {
  if (!curve || curve.length < 2) return '';
  const w = 340, h = 76, pad = 10;
  const vals = [0, ...curve];
  const minV = Math.min(0, ...vals), maxV = Math.max(100, ...vals);
  const span = Math.max(maxV - minV, 100);
  const xOf = i => pad + (i / (vals.length - 1)) * (w - pad * 2);
  const yOf = v => pad + (1 - (v - minV) / span) * (h - pad * 2);
  const pts = vals.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(' ');
  const y0 = yOf(0).toFixed(1);
  const col = vals[vals.length - 1] >= 0 ? '#10b981' : '#f59e0b';
  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;max-height:80px;margin:6px 0;">` +
    `<line x1="${pad}" y1="${y0}" x2="${w - pad}" y2="${y0}" ` +
    `stroke="#475569" stroke-dasharray="3,3" stroke-width="1"/>` +
    `<polyline fill="none" stroke="${col}" stroke-width="2" points="${pts}"/></svg>`;
}

async function loadLedger() {
  try {
    const res = await fetch('/api/ledger');
    const lg = await res.json();
    if (lg.total_entries === 0) {
      document.getElementById('ledgerBox').innerHTML =
        '<span style="color:var(--muted);">' +
        '購入シートの「台帳へ記録」を押すと実戦収支と自動精算が記録されます。</span>';
      return;
    }
    const netCls = lg.net_profit_yen >= 0 ? 'ev-high' : '';
    const hitPct = (lg.hit_rate * 100).toFixed(1);
    const modeStr = (lg.by_mode || []).map(m =>
      `${m.mode_key}: ROI ${m.roi_pct}% (${m.net_profit_yen >= 0 ? '+' : ''}¥${m.net_profit_yen})`
    ).join(' / ');
    const rows = (lg.recent_entries || []).slice(0, 6).map(r => {
      let badge = '<span class="badge">未確定</span>';
      if (r.status === 'hit') {
        badge = `<span class="badge ok">的中 ¥${r.payout_yen.toLocaleString()}</span>`;
      } else if (r.status === 'miss') {
        badge = '<span class="badge ng">不的中</span>';
      }
      return `<tr><td>${r.race_id.slice(4)}</td><td>${r.bet_type} ${r.combination}</td>` +
        `<td>¥${r.stake_yen.toLocaleString()}</td><td>${badge}</td></tr>`;
    }).join('');
    const modeHtml = modeStr
      ? `<div style="font-size:0.78rem;color:var(--accent);margin-top:3px;">${modeStr}</div>`
      : '';
    document.getElementById('ledgerBox').innerHTML =
      `精算済: <b>${lg.settled_bets}点</b> (的中率 ${hitPct}%) / 未確定: ${lg.pending_bets}点 ` +
      `(¥${lg.pending_stake_yen.toLocaleString()})<br>` +
      `<span class="${netCls}">実戦通算ROI: <b>${lg.roi_pct}%</b> ` +
      `(純損益 ${lg.net_profit_yen >= 0 ? '+' : ''}¥${lg.net_profit_yen.toLocaleString()})</span>` +
      modeHtml +
      renderEquitySvg(lg.equity_curve) +
      `<table><thead><tr><th>R</th><th>買い目</th><th>投資</th><th>状態</th></tr></thead>` +
      `<tbody>${rows}</tbody></table>`;
  } catch (e) {
    document.getElementById('ledgerBox').textContent = '台帳読込エラー: ' + e.message;
  }
}

async function recordLedger() {
  if (!window._lastPortfolioSheet) await updatePortfolio();
  if (!window._lastPortfolioSheet) return;
  const sm = document.getElementById('scoreModeSelect').value;
  const st = document.getElementById('statusText');
  const res = await fetch('/api/ledger/record', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({sheet: window._lastPortfolioSheet, score_mode: sm})
  });
  const out = await res.json();
  if (res.ok) {
    await loadLedger();
    st.textContent = `台帳記録完了 (${out.recorded_tickets}点・確定結果があれば自動精算済)`;
  }
}

async function submitRealOdds() {
  const raceId = document.getElementById('raceSelect').value;
  const spec = document.getElementById('realOddsInput').value.trim();
  if (!raceId || !spec) return;
  const st = document.getElementById('statusText');
  const res = await fetch('/api/market-odds', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({race_id: raceId, odds_spec: spec})
  });
  const out = await res.json();
  if (!res.ok) {
    st.textContent = '実オッズ入力エラー: ' + (out.error || '');
    return;
  }
  await runPredict(true);
  st.textContent = `連勝式実オッズ ${out.ingested_market_odds}件を反映し再評価しました`;
}

function renderWalkForwardSvg(folds) {
  if (!folds || folds.length === 0) return '';
  const w = 360, h = 130, padL = 34, padB = 22, padT = 14;
  const plotW = w - padL - 10, plotH = h - padB - padT;
  const maxRoi = Math.max(200, ...folds.flatMap(f => [f.single_roi_pct, f.exotic_roi_pct]));
  const yOf = v => padT + plotH - Math.min(1, Math.max(0, v / maxRoi)) * plotH;
  const y100 = yOf(100).toFixed(1);
  const step = plotW / folds.length;
  let bars = '';
  folds.forEach((f, idx) => {
    const cx = padL + idx * step + step * 0.16;
    const bw = Math.max(10, step * 0.30);
    const ys = yOf(f.single_roi_pct), ye = yOf(f.exotic_roi_pct);
    const hs = (padT + plotH - ys).toFixed(1), he = (padT + plotH - ye).toFixed(1);
    bars += `<rect x="${cx.toFixed(1)}" y="${ys.toFixed(1)}" width="${bw.toFixed(1)}" ` +
      `height="${hs}" fill="#38bdf8" rx="2"/>`;
    bars += `<rect x="${(cx + bw + 3).toFixed(1)}" y="${ye.toFixed(1)}" width="${bw.toFixed(1)}" ` +
      `height="${he}" fill="#10b981" rx="2"/>`;
    bars += `<text x="${(cx + bw).toFixed(1)}" y="${h - 6}" fill="#94a3b8" ` +
      `font-size="10" text-anchor="middle">F${f.fold_index}</text>`;
  });
  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;max-height:135px;margin:8px 0;">` +
    `<line x1="${padL}" y1="${y100}" x2="${w - 8}" y2="${y100}" ` +
    `stroke="#f59e0b" stroke-dasharray="3,3" stroke-width="1"/>` +
    `<text x="2" y="${Number(y100) + 3}" fill="#f59e0b" font-size="9">100%</text>` +
    bars + `</svg>`;
}

async function loadWalkForward() {
  try {
    const wfRes = await fetch('/api/walk-forward?strategy=kelly');
    const wf = await wfRes.json();
    if (!wf.folds || wf.folds.length === 0) {
      document.getElementById('wfBox').textContent =
        'ウォークフォワード検証対象の確定レースが不足しています。';
      return;
    }
    const rows = wf.folds.map(f => {
      const pStart = f.period_start_race_id.slice(0, 6);
      const pEnd = f.period_end_race_id.slice(0, 6);
      const sCls = f.single_roi_pct >= 100 ? 'ev-high' : '';
      const eCls = f.exotic_roi_pct >= 100 ? 'ev-high' : '';
      return `<tr><td>F${f.fold_index} (${pStart}〜${pEnd})</td><td>${f.test_races}R</td>` +
        `<td class="${sCls}">${f.single_roi_pct.toFixed(1)}%</td>` +
        `<td class="${eCls}">${f.exotic_roi_pct.toFixed(1)}%</td></tr>`;
    }).join('');
    document.getElementById('wfBox').innerHTML =
      `未知評価計: <b>${wf.total_evaluated_races.toLocaleString()}R</b> (${wf.num_folds}期間) / ` +
      `平均1位勝率: ${(wf.mean_top1_accuracy * 100).toFixed(1)}%<br>` +
      `<span style="color:#38bdf8;font-weight:700;">` +
      `■ 単勝通算ROI: ${wf.single_overall_roi_pct}%</span> ` +
      `(${wf.single_profitable_folds}/${wf.num_folds}期黒字) / ` +
      `<span class="ev-high">■ 5券種複合ROI: ${wf.exotic_overall_roi_pct}%</span> ` +
      `(${wf.exotic_profitable_folds}/${wf.num_folds}期黒字)` +
      renderWalkForwardSvg(wf.folds) +
      `<table><thead><tr><th>期間</th><th>検証R</th><th>単勝ROI</th><th>複合ROI</th></tr></thead>` +
      `<tbody>${rows}</tbody></table>`;
  } catch (e) {
    document.getElementById('wfBox').textContent = 'ウォークフォワード読込エラー: ' + e.message;
  }
}

async function updatePortfolio() {
  const raceId = document.getElementById('raceSelect').value;
  if (!raceId) return;
  const rawBudget = document.getElementById('budgetInput').value || '5000';
  const budget = Math.max(100, parseInt(rawBudget, 10));
  const mode = document.getElementById('allocModeSelect').value;
  const maxTickets = parseInt(document.getElementById('maxTicketsSelect').value || '5', 10);
  const scoreMode = document.getElementById('scoreModeSelect').value;
  const bodyPayload = {
    race_id: raceId,
    total_budget: budget,
    mode: mode,
    max_tickets: maxTickets,
    score_mode: scoreMode
  };
  if (
    window._lastPredictResult &&
    window._lastPredictResult.race_id === raceId &&
    window._lastPredictResult.score_mode === scoreMode
  ) {
    bodyPayload.pipeline_result = window._lastPredictResult;
  }
  const res = await fetch('/api/portfolio', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(bodyPayload)
  });
  const pf = await res.json();
  if (!res.ok) return;
  window._lastPortfolioSheet = pf;
  const gateBadge = pf.ev_gate_passed
    ? '<span class="badge ok">EV基準クリア</span>'
    : '<span class="badge ng">EV閾値未満 (参考上位配分)</span>';
  const roiCls = pf.expected_roi_pct >= 100 ? 'ev-high' : '';
  const entPct = ((pf.race_entropy ?? 0) * 100).toFixed(0);
  const fLabel = pf.formation_label || '標準ポートフォリオ';
  const fBadge = `<span class="badge" style="color:var(--accent);">` +
    `${fLabel} (混戦度${entPct}%)</span>`;
  document.getElementById('portfolioSummary').innerHTML =
    `${gateBadge} ${fBadge}<br>` +
    `配分合計: <b>¥${pf.allocated_total.toLocaleString()}</b> ` +
    `(方式: ${pf.mode} / 合成オッズ ${pf.synthetic_odds}倍) → ` +
    `期待回収: <b>¥${pf.expected_return_yen.toLocaleString()}</b> ` +
    `(<span class="${roiCls}">期待ROI ${pf.expected_roi_pct}%</span>)`;
  document.querySelector('#portfolioTable tbody').innerHTML = pf.items.map(it => {
    const evCls = it.estimated_ev >= 1.05 ? 'ev-high' : '';
    const srcTag = it.odds_source === 'real'
      ? ' <span class="badge ok">実</span>'
      : (it.odds_source === 'win_real' ? ' <span class="badge">単実</span>' : '');
    return `<tr><td><b>${it.bet_type}</b></td><td>${it.combination}</td>` +
      `<td>${(it.hit_prob * 100).toFixed(1)}%</td><td>${it.estimated_odds}倍${srcTag}</td>` +
      `<td class="${evCls}">${it.estimated_ev.toFixed(2)}</td>` +
      `<td style="font-weight:700;color:var(--accent);">¥${it.stake_yen.toLocaleString()}</td>` +
      `<td>¥${it.expected_payout_yen.toLocaleString()}</td></tr>`;
  }).join('');
}

async function loadBacktests() {
  const sm = document.getElementById('scoreModeSelect').value;
  const modeBadge = sm === 'pure' ? ' [Pure ML オッズ非参照]' : ' [Benter 市場統合]';
  const btRes = await fetch(`/api/backtest?strategy=kelly&score_mode=${sm}`);
  const bt = await btRes.json();
  const hitPct = (bt.hit_rate * 100).toFixed(1);
  const stakedStr = bt.total_staked.toLocaleString();
  const retStr = bt.total_return.toLocaleString();
  const profStr = bt.net_profit.toLocaleString();
  const btCls = bt.roi_pct >= 100 ? 'ev-high' : '';
  document.getElementById('btBox').innerHTML =
    `対象: ${bt.total_races}R (参戦 ${bt.bet_races}R)${modeBadge}<br>` +
    `的中率: ${hitPct}% / 総投資: ¥${stakedStr} → 払戻: ¥${retStr}<br>` +
    `<span class="${btCls}">回収率 ROI: ${bt.roi_pct}% (純損益 ¥${profStr})</span>`;

  const bteRes = await fetch(`/api/backtest-exotic?strategy=kelly&score_mode=${sm}`);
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
      `照合: ${bte.payout_matched_races}R (参戦 ${bte.bet_races}R / ${bte.total_bets}点)` +
      `${modeBadge} / Stern γ=${bte.stern_gamma}<br>` +
      `的中率: ${eHit}% / DD: ¥${bte.max_drawdown.toLocaleString()}<br>` +
      `<span class="${bte.roi_pct >= 100 ? 'ev-high' : ''}">` +
      `複合回収率 ROI: ${bte.roi_pct}% (純損益 ¥${bte.net_profit.toLocaleString()})</span>` +
      (eRows ? `<table><thead><tr><th>券種</th><th>点数</th><th>的中率</th><th>ROI</th></tr>` +
      `</thead><tbody>${eRows}</tbody></table>` : '');
  }
}

async function onScoreModeChange() {
  await runPredict(true);
  await loadBacktests();
}

async function init() {
  const nowLocal = new Date(Date.now() - new Date().getTimezoneOffset() * 60000);
  document.getElementById('liveDateInput').value = nowLocal.toISOString().slice(0, 10);
  const res = await fetch('/api/races');
  const data = await res.json();
  const sel = document.getElementById('raceSelect');
  sel.innerHTML = data.races.map(r =>
    `<option value="${r.race_id}">` +
    `${r.race_id} ${r.race_name} (${r.course}/${r.head_count}頭)</option>`
  ).join('');
  if (data.races.length > 0) await runPredict(true);
  await loadBacktests();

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
    const ps = fi.calibration.pure_logit_scale ?? 1.0;
    const calib = `Ensemble(Bin=${wb}/Rank=${wr}) | PureScale=${ps} | ` +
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

  await loadWalkForward();
  await loadCrawlStatus();
  await loadLedger();
  await loadReviews();
}

async function loadReviews() {
  try {
    const res = await fetch('/api/reviews?limit=6');
    const rv = await res.json();
    if (!rv.total_reviewed_races) {
      document.getElementById('reviewBox').innerHTML =
        '<span style="color:var(--muted);">確定レース取込時に自動回顧が実行され、' +
        '敗因診断・コース教訓・次走特注馬が蓄積されます。</span>';
      return;
    }
    const cats = Object.entries(rv.failure_breakdown || {})
      .map(([k, v]) => `${k}:${v}`).join(' / ');
    const sigRows = (rv.recent_value_signals || []).slice(0, 5).map(s => {
      const tags = (s.tags || []).join('・');
      return `<tr><td><b>${s.horse_name}</b></td>` +
        `<td>${s.source_race_id.slice(4)} (${s.finish_position}着)</td>` +
        `<td><span class="badge ok">${tags || '次走妙味'}</span></td></tr>`;
    }).join('');
    const revItems = (rv.recent_reviews || []).slice(0, 3).map(r => {
      const mTag = r.review_mode === 'gemini'
        ? '<span class="badge ok">Gemini</span>'
        : '<span class="badge">定量</span>';
      const lessonHtml = r.course_lesson
        ? `<div style="color:var(--accent);font-size:0.78rem;">教訓: ${r.course_lesson}</div>`
        : '';
      return `<div style="margin-top:6px;padding-top:6px;border-top:1px solid var(--border);">` +
        `${mTag} <b>${r.race_name}</b> (${r.course}) [${r.failure_category}]<br>` +
        `<span style="color:var(--muted);font-size:0.8rem;">${r.executive_summary}</span>` +
        lessonHtml + `</div>`;
    }).join('');
    const sigTable = sigRows
      ? `<table><thead><tr><th>次走特注馬</th><th>抽出R</th><th>要因</th></tr></thead>` +
        `<tbody>${sigRows}</tbody></table>`
      : '';
    const catHtml = cats
      ? `<div style="font-size:0.77rem;color:var(--muted);margin-top:3px;">${cats}</div>`
      : '';
    document.getElementById('reviewBox').innerHTML =
      `回顧済: <b>${rv.total_reviewed_races}R</b> (Gemini深掘り: ${rv.gemini_reviewed_races}R) / ` +
      `次走妙味: <b class="ev-high">${rv.active_value_horse_signals}頭</b> ` +
      `(警戒: ${rv.active_trap_horse_signals}頭)` +
      catHtml +
      sigTable + revItems;
  } catch (e) {
    document.getElementById('reviewBox').textContent = '回顧読込エラー: ' + e.message;
  }
}

async function runRaceReview(dryRun) {
  const raceId = document.getElementById('raceSelect').value;
  if (!raceId) return;
  const st = document.getElementById('statusText');
  st.textContent = dryRun ? '定量自動回顧を実行中...' : 'Gemini 深掘り回顧を実行中...';
  try {
    const res = await fetch('/api/review-race', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({race_id: raceId, dry_run: dryRun})
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || '回顧エラー');
    await loadReviews();
    st.textContent = `回顧完了 (${out.review_mode}): ${out.failure_category} / ` +
      `次走シグナル ${out.horse_signals.length}頭抽出`;
  } catch (e) {
    st.textContent = '回顧エラー: ' + e.message;
  }
}

async function loadCrawlStatus() {
  try {
    const res = await fetch('/api/crawl-status');
    const cs = await res.json();
    const yrs = Object.entries(cs.by_year || {})
      .map(([y, c]) => `${y}:${c}R`).join(' / ');
    const minD = cs.db_min_race_id ? cs.db_min_race_id.slice(0, 8) : '-';
    const maxD = cs.db_max_race_id ? cs.db_max_race_id.slice(0, 8) : '-';
    document.getElementById('crawlStatusBox').innerHTML =
      `確定平地計: <b>${cs.db_total_completed_races.toLocaleString()}R</b> ` +
      `(${minD} 〜 ${maxD}) / クローラー済: <b>${cs.crawled_done_count.toLocaleString()}R</b>` +
      (yrs ? `<div style="color:var(--muted);margin-top:4px;font-size:0.78rem;">${yrs}</div>` : '');
  } catch (e) {
    document.getElementById('crawlStatusBox').textContent = '状態取得エラー: ' + e.message;
  }
}

async function runCrawlBatch() {
  const startDt = document.getElementById('crawlStartInput').value || '2021-08-01';
  const maxR = parseInt(document.getElementById('crawlMaxInput').value || '24', 10);
  const st = document.getElementById('statusText');
  st.textContent = `過去レース差分取得中 (上限${maxR}R・レート制限遵守)...`;
  try {
    const res = await fetch('/api/crawl-batch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({start_date: startDt, max_races: maxR})
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || 'Crawl Error');
    await loadCrawlStatus();
    await loadLedger();
    await loadReviews();
    st.textContent = `取得完了: 新規+${out.newly_ingested_races}R ` +
      `(払戻+${out.ingested_payouts}件 / 済スキップ${out.skipped_already_done}R)`;
  } catch (e) {
    st.textContent = 'クローラーエラー: ' + e.message;
  }
}

async function runRebuildFeatures() {
  const rawDt = (document.getElementById('crawlStartInput').value || '').replace(/-/g, '');
  const st = document.getElementById('statusText');
  st.textContent = 'ゼロリーク PIT 特徴量を時系列昇順で一括再構築中...';
  try {
    const res = await fetch('/api/rebuild-features', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({since: rawDt})
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || 'Rebuild Error');
    await runPredict(true);
    st.textContent = `PIT再構築完了: ${out.rebuilt_races}R ` +
      `(馬履歴一致 ${out.matched_horses}/${out.total_runners}頭)`;
  } catch (e) {
    st.textContent = 'PIT再構築エラー: ' + e.message;
  }
}

function getSelectedOnlyAlphaCsv() {
  const boxes = Array.from(document.querySelectorAll('.alpha-toggle'));
  if (boxes.length === 0) return '';
  const enabled = boxes.filter(b => b.checked).map(b => b.getAttribute('data-mod'));
  return enabled.length > 0 ? enabled.join(',') : 'none';
}

function renderCourseProfileBar(cp, extraReport) {
  const bar = document.getElementById('courseProfileBar');
  if (!cp) {
    bar.style.display = 'none';
    bar.innerHTML = '';
    return;
  }
  const insights = (cp.key_insights || []).map(
    t => `<span class="badge ok" style="margin-right:4px;">${t}</span>`
  ).join(' ');
  let extraHtml = '';
  if (extraReport) {
    const chips = [];
    if (extraReport.is_predraw_unnumbered) {
      chips.push('<span class="badge ng">枠順未確定（仮馬番）</span>');
    }
    if (extraReport.is_dummy_uniform_odds) {
      chips.push('<span class="badge ok">均一オッズ検知: Pure 100%独立モード</span>');
    }
    if ((extraReport.top_axis_candidates || []).length > 0) {
      const ax = extraReport.top_axis_candidates.join(', ');
      chips.push(`<span class="badge ok">軸候補: ${ax}番</span>`);
    }
    if ((extraReport.value_hole_candidates || []).length > 0) {
      const vh = extraReport.value_hole_candidates.join(', ');
      chips.push(`<span class="badge ok">高EV穴: ${vh}番</span>`);
    }
    if ((extraReport.danger_favorites || []).length > 0) {
      const df = extraReport.danger_favorites.join(', ');
      chips.push(`<span class="badge ng">⚠️危険人気: ${df}番</span>`);
    }
    extraHtml = `<div style="margin-top:4px;">${chips.join(' ')}</div>`;
  }
  const basePct = (cp.baseline_top3_rate * 100).toFixed(1);
  const gBadge = cp.is_graded_blended
    ? ` <span class="badge ok">同名重賞 ${cp.graded_race_count}Rブレンド</span>` : '';
  bar.innerHTML =
    `<div><b style="color:var(--accent);">コース経験ベイズ傾向 (${cp.scope_label}):</b> ` +
    `過去 ${cp.total_races}R / ${cp.total_runners}頭 (基準複勝圏 ${basePct}%)` +
    `${gBadge}</div>` +
    (insights ? `<div style="margin-top:4px;">${insights}</div>` : '') +
    extraHtml;
  bar.style.display = 'block';
}

function renderHorseTable() {
  const sortMode = (document.getElementById('horseSortSelect') || {}).value || 'place_ev';
  const peRep = window._lastPlaceEvReport || null;
  const predOut = window._lastPredictResult || null;
  const tbody = document.querySelector('#horseTable tbody');

  let rows = [];
  if (peRep && Array.isArray(peRep.rankings) && peRep.rankings.length > 0) {
    renderCourseProfileBar(peRep.course_profile, peRep);
    rows = peRep.rankings.map(r => ({
      horse_number: r.horse_number,
      horse_name: r.horse_name,
      odds: r.win_odds,
      market_rank: null,
      pure_win_prob: r.pure_win_prob,
      pure_rank: r.true_prob_rank,
      course_fit_multiplier: r.course_fit_multiplier,
      course_trend_tags: r.course_trend_tags || [],
      true_top3_prob: r.true_top3_prob,
      estimated_place_odds: r.estimated_place_odds,
      real_place_odds_min: r.real_place_odds_min,
      place_expected_value: r.place_expected_value,
      place_ev_rank: r.place_ev_rank,
      place_recommendation_tier: r.tier,
      is_danger_favorite: r.is_danger_favorite,
      rank_divergence: 0,
      feedback_signal: 'none',
      feedback_note: '',
      alpha_tags: [],
      win_prob: r.true_win_prob,
      expected_value: r.win_expected_value
    }));
  } else if (predOut && Array.isArray(predOut.scored_horses)) {
    renderCourseProfileBar(predOut.course_profile, null);
    rows = predOut.scored_horses.map(h => ({
      ...h,
      is_danger_favorite: h.place_recommendation_tier === '危険人気'
    }));
  } else {
    tbody.innerHTML = '';
    return;
  }

  const sorted = [...rows].sort((a, b) => {
    if (sortMode === 'place_ev') {
      return (b.place_expected_value ?? b.expected_value ?? 0) -
        (a.place_expected_value ?? a.expected_value ?? 0);
    }
    if (sortMode === 'horse_number') {
      return a.horse_number - b.horse_number;
    }
    return (b.expected_value ?? 0) - (a.expected_value ?? 0);
  });

  tbody.innerHTML = sorted.map(h => {
    const evCls = (h.expected_value ?? 0) >= 1.05 ? 'ev-high' : '';
    const peEv = h.place_expected_value;
    const peCls = (peEv != null && peEv >= 1.05) ? 'ev-high' : '';
    const cMult = h.course_fit_multiplier ?? 1.0;
    const cColor = cMult >= 1.05 ? 'var(--pos)' : (cMult <= 0.94 ? 'var(--neg)' : 'var(--muted)');
    const cTags = (h.course_trend_tags || []).map(tag => {
      const isPos = tag.startsWith('+');
      const isNeg = tag.startsWith('-');
      const cls = isPos ? 'ok' : (isNeg ? 'ng' : 'secondary');
      return `<span class="badge ${cls}">${tag}</span>`;
    }).join(' ');
    const courseCell = `<b style="color:${cColor};">${cMult.toFixed(2)}x</b> ${cTags}`;

    const top3Pct = h.true_top3_prob != null ? `${(h.true_top3_prob * 100).toFixed(1)}%` : '-';
    const realBadge = h.real_place_odds_min != null
      ? ` <span class="badge ok">実${h.real_place_odds_min.toFixed(1)}</span>` : '';
    const estPOdds = h.estimated_place_odds != null
      ? `${h.estimated_place_odds.toFixed(2)}倍${realBadge}` : '-';

    const tier = h.place_recommendation_tier || '';
    let tierBadge = '';
    if (h.is_danger_favorite || tier === '危険人気') {
      tierBadge = '<span class="badge ng">⚠️危険人気</span>';
    } else if (tier === 'S' || tier === 'A' || tier === '穴') {
      tierBadge = `<span class="badge ok">Tier ${tier}</span>`;
    } else if (tier) {
      tierBadge = `<span style="color:var(--muted);font-size:0.78rem;">${tier}</span>`;
    }
    const peRankTxt = h.place_ev_rank ?? '-';
    const peValTxt = peEv != null
      ? `<b>${peEv.toFixed(2)}</b> <span style="color:var(--accent);">(#${peRankTxt})</span>` +
        ` ${tierBadge}`
      : '-';

    const div = h.rank_divergence ?? 0;
    let divHtml = `<span style="color:var(--muted);">適正 (${div >= 0 ? '+' : ''}${div})</span>`;
    if (div >= 2) {
      divHtml = `<span class="badge ok">穴妙味 +${div}</span>`;
    } else if (div <= -2) {
      divHtml = `<span class="badge ng">過剰人気 ${div}</span>`;
    }
    if (h.feedback_signal === 'next_out_value') {
      const tip = (h.feedback_note || '').replace(/"/g, '&quot;');
      divHtml += ` <span class="badge ok" title="${tip}">★次走特注</span>`;
    } else if (h.feedback_signal === 'overbet_trap') {
      const tip = (h.feedback_note || '').replace(/"/g, '&quot;');
      divHtml += ` <span class="badge ng" title="${tip}">⚠恵まれ警戒</span>`;
    }
    (h.alpha_tags || []).forEach(tag => {
      const isWarn = tag.includes('警戒') || tag.includes('逆行') || tag.includes('急騰');
      divHtml += ` <span class="badge ${isWarn ? 'ng' : 'ok'}">${tag}</span>`;
    });
    const pProb = ((h.pure_win_prob ?? h.win_prob) * 100).toFixed(1);
    const pRank = h.pure_rank ?? '-';
    const mRankTxt = h.market_rank != null
      ? ` <span style="color:var(--muted);">(${h.market_rank}人)</span>` : '';
    const wPct = (h.win_prob * 100).toFixed(1);
    const wEv = (h.expected_value ?? 0).toFixed(2);
    return `<tr><td>${h.horse_number}</td><td>${h.horse_name}</td>` +
      `<td>${h.odds}倍${mRankTxt}</td>` +
      `<td><b>${pProb}%</b> <span style="color:var(--accent);">(#${pRank})</span></td>` +
      `<td>${courseCell}</td>` +
      `<td><b>${top3Pct}</b> <span style="color:var(--muted);">(${estPOdds})</span></td>` +
      `<td class="${peCls}">${peValTxt}</td>` +
      `<td>${divHtml}</td>` +
      `<td class="${evCls}">${wPct}% (${wEv})</td></tr>`;
  }).join('');
}

async function runPlaceEv(fromLiveInput) {
  const st = document.getElementById('statusText');
  const body = {};
  if (fromLiveInput) {
    const target = (
      document.getElementById('liveRaceInput').value.trim() ||
      document.getElementById('liveRaceSelect').value
    );
    if (!target) {
      st.textContent = '12桁 race_id またはURLを指定してください。';
      return;
    }
    body.race = target;
  } else {
    const raceId = document.getElementById('raceSelect').value;
    if (!raceId) return;
    body.race_id = raceId;
  }
  st.textContent = 'Pureアンカー×コース過去実データ ベイズ馬券内EVランキングを算出中...';
  try {
    const res = await fetch('/api/place-ev', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body)
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || 'Place EV API Error');
    window._lastPlaceEvReport = out;
    const sortSel = document.getElementById('horseSortSelect');
    if (sortSel) sortSel.value = 'place_ev';
    renderHorseTable();
    st.textContent = out.summary_ja || '馬券内EVランキング算出完了';
  } catch (err) {
    st.textContent = '馬券内EVエラー: ' + err.message;
  }
}

async function runPredict(dryRun) {
  const raceId = document.getElementById('raceSelect').value;
  const scoreMode = document.getElementById('scoreModeSelect').value;
  const fbEv = document.getElementById('fbEvToggle').checked;
  const onlyAlpha = getSelectedOnlyAlphaCsv();
  const st = document.getElementById('statusText');
  st.textContent = dryRun ? '定量計算中...' : 'Gemini API 推論中...';
  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        race_id: raceId,
        dry_run: dryRun,
        score_mode: scoreMode,
        enable_feedback_ev: fbEv,
        only_alpha: onlyAlpha
      })
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || 'API Error');
    window._lastPredictResult = out;
    window._lastPlaceEvReport = null;
    if (!dryRun && out.strategy && out.strategy.tickets && out.strategy.tickets.length > 0) {
      document.getElementById('allocModeSelect').value = 'gemini';
    }

    renderHorseTable();

    document.querySelector('#exoticTable tbody').innerHTML = out.top_exotic_candidates.map(c => {
      const hasReal = c.market_odds != null;
      const dispOdds = hasReal
        ? `<b>${c.market_odds}倍</b> <span class="badge ok">実</span>`
        : (c.estimated_market_odds != null ? `${c.estimated_market_odds}倍` : '-');
      const rawEv = hasReal ? c.expected_value : c.estimated_ev;
      const skew = (c.mispricing_ratio != null && c.mispricing_ratio >= 1.12)
        ? ` <span class="badge ok">歪${c.mispricing_ratio.toFixed(2)}x</span>`
        : '';
      const estEv = rawEv != null ? `${rawEv.toFixed(2)}${skew}` : '-';
      const evCls = (rawEv != null && rawEv >= 1.05) ? 'ev-high' : '';
      return `<tr><td>${c.bet_type}</td><td>${c.horse_numbers.join('-')}</td>` +
        `<td>${(c.hit_prob * 100).toFixed(1)}%</td><td>${dispOdds}</td>` +
        `<td class="${evCls}">${estEv}</td>` +
        `<td class="ev-high">${c.min_profitable_odds}倍以上</td></tr>`;
    }).join('');

    const d = out.decision;
    let html = `<p><span class="badge ${d.should_invest ? 'ok' : 'ng'}">` +
      `${d.should_invest ? '参戦推奨' : '見送り (ケン)'}</span> ` +
      `参戦確率: ${(d.invest_probability*100).toFixed(1)}% / ペース: ${d.pace_scenario}</p>`;
    if (out.applied_alpha) {
      const al = out.applied_alpha;
      const intraTxt = al.intraday_bias ? ` | ${al.intraday_bias.summary_ja}` : '';
      html += `<div style="font-size:0.8rem;color:var(--pos);margin-bottom:6px;">` +
        `市場ハック稼働 (${(al.enabled_modules || []).length}施策): ` +
        `${al.selectivity_note}${intraTxt}</div>`;
    }
    if (out.applied_feedback) {
      const fb = out.applied_feedback;
      const sigCnt = (fb.matched_horse_signals || []).length;
      const lesCnt = (fb.course_lessons || []).length;
      html += `<div style="font-size:0.8rem;color:var(--accent);margin-bottom:8px;">` +
        `自動回顧FB注入済: 出走馬シグナル ${sigCnt}件 / 同コース反省教訓 ${lesCnt}件` +
        (fb.applied_ev_adjustment ? ' (微小EV補正ON)' : ' (プロンプト注入のみ)') +
        `</div>`;
    }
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
    await updatePortfolio();
    st.textContent = '完了';
  } catch (err) {
    st.textContent = 'エラー: ' + err.message;
  }
}

async function loadLiveDayRaces() {
  const dt = document.getElementById('liveDateInput').value;
  const st = document.getElementById('statusText');
  st.textContent = `開催日 (${dt}) の JRA レース一覧を取得中...`;
  try {
    const res = await fetch(`/api/live-races?date=${encodeURIComponent(dt)}`);
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || '一覧取得失敗');
    const sel = document.getElementById('liveRaceSelect');
    if (!out.races || out.races.length === 0) {
      sel.innerHTML = '<option value="">(該当開催なし)</option>';
      st.textContent = `${out.kaisai_date}: JRA 開催レースが見つかりませんでした`;
      return;
    }
    sel.innerHTML = out.races.map(r =>
      `<option value="${r.site_race_id}">${r.label}</option>`
    ).join('');
    document.getElementById('liveRaceInput').value = out.races[0].site_race_id;
    st.textContent = `${out.kaisai_date}: JRA ${out.races.length}レースを読込完了`;
  } catch (e) {
    st.textContent = '開催一覧エラー: ' + e.message;
  }
}

function onLiveRacePick() {
  const val = document.getElementById('liveRaceSelect').value;
  if (val) document.getElementById('liveRaceInput').value = val;
}

async function runLiveRace(dryRun) {
  const target = (
    document.getElementById('liveRaceInput').value.trim() ||
    document.getElementById('liveRaceSelect').value
  );
  if (!target) return;
  const scoreMode = document.getElementById('scoreModeSelect').value;
  const fbEv = document.getElementById('fbEvToggle').checked;
  const syncIntra = document.getElementById('syncIntradayToggle').checked;
  const onlyAlpha = getSelectedOnlyAlphaCsv();
  const budget = parseInt(document.getElementById('budgetInput').value || '5000', 10);
  const pMode = document.getElementById('allocModeSelect').value;
  const maxT = parseInt(document.getElementById('maxTicketsSelect').value || '5', 10);
  const st = document.getElementById('statusText');
  st.textContent = '先行確定R同期 + 出馬表 + JRA全券種実オッズ取得・市場ハック解析中...';
  try {
    const res = await fetch('/api/live-race', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        race: target,
        score_mode: scoreMode,
        dry_run: dryRun,
        total_budget: budget,
        portfolio_mode: pMode,
        max_tickets: maxT,
        enable_feedback_ev: fbEv,
        only_alpha: onlyAlpha,
        sync_intraday: syncIntra
      })
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || '当日取得エラー');
    const rRes = await fetch('/api/races');
    const rData = await rRes.json();
    const sel = document.getElementById('raceSelect');
    sel.innerHTML = rData.races.map(r =>
      `<option value="${r.race_id}">` +
      `${r.race_id} ${r.race_name} (${r.course}/${r.head_count}頭)</option>`
    ).join('');
    sel.value = out.norm_race_id;
    await runPredict(dryRun);
    if (out.intraday_sync && out.intraday_sync.newly_synced_races > 0) {
      await loadLedger();
      await loadReviews();
    }
    const dtNote = out.official_odds_datetime ? ` / オッズ時刻 ${out.official_odds_datetime}` : '';
    const syncNote = out.intraday_sync
      ? ` | 先行R新規同期 ${out.intraday_sync.newly_synced_races}件`
      : '';
    st.textContent =
      `取得完了: ${out.race_name} (${out.course}) | ` +
      `過去走 ${out.matched_horses}/${out.ingested_horses}頭・騎手 ${out.matched_jockeys}名 | ` +
      `実オッズ ${out.ingested_market_odds.toLocaleString()}通り反映${syncNote}${dtNote}`;
  } catch (e) {
    st.textContent = '当日自動取得エラー: ' + e.message;
  }
}

async function selectScannedRace(normRaceId, siteRaceId) {
  document.getElementById('liveRaceInput').value = siteRaceId;
  const sel = document.getElementById('raceSelect');
  sel.value = normRaceId;
  await runPredict(true);
}

async function runScanDay() {
  const dt = document.getElementById('liveDateInput').value;
  const scoreMode = document.getElementById('scoreModeSelect').value;
  const budget = parseInt(document.getElementById('budgetInput').value || '5000', 10);
  const syncIntra = document.getElementById('syncIntradayToggle').checked;
  const onlyAlpha = getSelectedOnlyAlphaCsv();
  const st = document.getElementById('statusText');
  st.textContent = `${dt} の先行確定R同期 & 後半戦 (9R〜12R) 高EVスキャン実行中...`;
  try {
    const res = await fetch('/api/scan-day', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        date: dt,
        min_race_no: 9,
        max_race_no: 12,
        score_mode: scoreMode,
        total_budget: budget,
        only_alpha: onlyAlpha,
        sync_intraday: syncIntra
      })
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || 'スキャン失敗');
    const rRes = await fetch('/api/races');
    const rData = await rRes.json();
    const sel = document.getElementById('raceSelect');
    sel.innerHTML = rData.races.map(r =>
      `<option value="${r.race_id}">` +
      `${r.race_id} ${r.race_name} (${r.course}/${r.head_count}頭)</option>`
    ).join('');
    if (out.intraday_sync && out.intraday_sync.newly_synced_races > 0) {
      await loadLedger();
      await loadReviews();
    }
    const syncInfo = out.intraday_sync
      ? ` | 先行R自動同期: <b>+${out.intraday_sync.newly_synced_races}R</b>`
      : '';
    document.getElementById('scanCard').style.display = 'block';
    document.getElementById('scanSummary').innerHTML =
      `対象日: <b>${out.kaisai_date}</b> | スキャン完了: <b>${out.scanned_races}R</b> | ` +
      `参戦推奨お宝レース: <b class="ev-high">${out.invest_recommended_count}R</b>${syncInfo}`;
    document.querySelector('#scanTable tbody').innerHTML = out.rankings.map(it => {
      const bCls = it.should_invest ? 'ok' : 'ng';
      const bTxt = it.should_invest ? '参戦推奨' : '見送り';
      const evCls = it.playable_max_ev >= 1.05 ? 'ev-high' : '';
      const wBadge = (it.feedback_watch_count || 0) > 0
        ? ` <span class="badge ok">★特注${it.feedback_watch_count}</span>`
        : '';
      return `<tr style="cursor:pointer;" ` +
        `onclick="selectScannedRace('${it.norm_race_id}','${it.site_race_id}')">` +
        `<td><span class="badge ${bCls}">${bTxt}</span>${wBadge}</td>` +
        `<td><b>${it.venue_name}${it.race_number}R</b></td>` +
        `<td>${it.race_name} (${it.course}/${it.head_count}頭)</td>` +
        `<td class="${evCls}">${it.playable_max_ev.toFixed(2)}</td>` +
        `<td>${it.max_mispricing_ratio.toFixed(2)}x</td>` +
        `<td>${it.formation_label}</td>` +
        `<td>#${it.top_pick_horse_number} ${it.top_pick_horse_name}</td>` +
        `<td>${it.best_ticket_summary}</td></tr>`;
    }).join('');
    if (out.rankings.length > 0) {
      sel.value = out.rankings[0].norm_race_id;
      await runPredict(true);
    }
    st.textContent =
      `一括スキャン完了: ${out.scanned_races}R中 参戦推奨 ${out.invest_recommended_count}R を抽出`;
  } catch (e) {
    st.textContent = '一括スキャンエラー: ' + e.message;
  }
}

function toggleWin5Panel() {
  const panel = document.getElementById('win5Card');
  const dtIn = document.getElementById('win5DateInput');
  if (!dtIn.value) {
    dtIn.value = document.getElementById('liveDateInput').value;
  }
  panel.style.display = panel.style.display === 'none' ? 'block' : 'none';
}

function renderWin5SingleTable(rep, headerNote) {
  const actMap = {
    invest_win5: ['ok', 'WIN5参戦好機'],
    small_formation: ['ok', '少額絞込み推奨'],
    skip_win5: ['ng', '見送り推奨']
  };
  const [bCls, bTxt] = actMap[rep.recommended_action] || ['ng', rep.recommended_action];
  const evCls = rep.formation_ev >= 1.0 ? 'ev-high' : '';
  const formStr = (rep.leg_counts || []).join(' × ');
  let html = headerNote
    ? `<div style="margin-bottom:6px;color:var(--accent);"><b>${headerNote}</b></div>`
    : '';
  html += `<span class="badge ${bCls}">${bTxt}</span> ` +
    `対象日: <b>${rep.kaisai_date}</b> | 魅力度: <b>${rep.win5_attractiveness_score}/100</b> | ` +
    `構成: <b>${formStr} = ${rep.total_tickets}点 ` +
    `(¥${rep.total_cost_yen.toLocaleString()})</b> | ` +
    `5R突破率: <b>${(rep.formation_hit_prob * 100).toFixed(2)}%</b> | ` +
    `期待値倍率: <b class="${evCls}">${rep.formation_ev.toFixed(2)}倍</b> ` +
    `(想定配当中央値 ¥${rep.median_estimated_payout_yen.toLocaleString()})` +
    `<div style="margin-top:4px;color:var(--text);">${rep.recommendation_reason_ja}</div>`;
  document.getElementById('win5Summary').innerHTML = html;

  document.querySelector('#win5Table tbody').innerHTML = (rep.legs || []).map(lg => {
    const selSet = new Set(lg.selected_horse_numbers || []);
    const selHtml = (lg.candidates || []).filter(c => selSet.has(c.horse_number)).map(c => {
      const eCls = c.win5_edge_ratio >= 1.1 ? 'ev-high' : '';
      const tStr = (c.alpha_tags || []).slice(0, 2).join(' ');
      const tBadge = tStr
        ? ` <span style="font-size:0.74rem;color:var(--accent);">[${tStr}]</span>`
        : '';
      return `<b>#${c.horse_number} ${c.horse_name}</b> ` +
        `(${c.odds}倍 / 勝率${(c.model_win_prob * 100).toFixed(1)}% / ` +
        `<span class="${eCls}">Edge ${c.win5_edge_ratio.toFixed(2)}x</span>)${tBadge}`;
    }).join('<br>');
    const trapBadge = lg.favorite_is_ai_trap
      ? ' <span class="badge ng">🤖人気トラップ</span>'
      : '';
    const chaosBadge = lg.is_handicap_or_chaos
      ? ' <span class="badge">波乱/ハンデ</span>'
      : '';
    const tPart = lg.post_time ? ` (${lg.post_time})` : '';
    return `<tr>` +
      `<td><b>Leg ${lg.leg_number}</b></td>` +
      `<td><b>${lg.venue_name}${lg.race_number}R</b>${tPart}</td>` +
      `<td>${lg.race_name}<br><span style="font-size:0.78rem;color:var(--muted);">` +
      `${lg.course} / ${lg.head_count}頭</span></td>` +
      `<td>${lg.leg_role_label}${trapBadge}${chaosBadge}</td>` +
      `<td>${selHtml}</td>` +
      `<td><b>${(lg.leg_hit_prob * 100).toFixed(1)}%</b></td></tr>`;
  }).join('');

  const topC = (rep.top_combinations || []).slice(0, 5).map(tc =>
    `<span class="badge">${tc.combination} (EV ${tc.expected_value.toFixed(2)} / ` +
    `想定¥${tc.estimated_payout_yen.toLocaleString()})</span>`
  ).join(' ');
  document.getElementById('win5TopCombos').innerHTML =
    topC ? `高EV上位目: ${topC}` : '';
}

async function runWin5Sim(isCompare) {
  const dtA = (
    document.getElementById('win5DateInput').value ||
    document.getElementById('liveDateInput').value
  );
  const dtB = isCompare ? document.getElementById('win5CompareDateInput').value : '';
  if (!dtA) return;
  if (isCompare && !dtB) {
    document.getElementById('win5Summary').textContent =
      '2開催日比較を行う場合は「比較日B (例: 日曜の日付)」を入力してください。';
    return;
  }
  const budget = parseInt(document.getElementById('win5BudgetInput').value || '6000', 10);
  const coMan = parseInt(document.getElementById('win5CarryoverManInput').value || '0', 10);
  const strat = document.getElementById('win5StrategySelect').value;
  const scoreMode = document.getElementById('scoreModeSelect').value;
  const syncIntra = document.getElementById('syncIntradayToggle').checked;
  const onlyAlpha = getSelectedOnlyAlphaCsv();
  const st = document.getElementById('statusText');
  st.textContent = isCompare
    ? `WIN5 2開催日比較 (${dtA} vs ${dtB}) の対象10レースを取得・最適化中...`
    : `WIN5 (${dtA}) の対象5レース取得 & 大衆AI逆張りフォーメーション最適化中...`;
  try {
    const res = await fetch('/api/win5', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        date: dtA,
        compare_date: dtB,
        budget_yen: budget,
        carryover_yen: coMan * 10000,
        compare_carryover_yen: coMan * 10000,
        strategy_mode: strat,
        score_mode: scoreMode,
        only_alpha: onlyAlpha,
        sync_intraday: syncIntra
      })
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || 'WIN5算出失敗');
    document.getElementById('win5Card').style.display = 'block';
    if (out.compare_report && out.primary_report) {
      const pickRep = out.recommended_date === out.primary_date
        ? out.primary_report
        : out.compare_report;
      renderWin5SingleTable(pickRep, out.comparison_summary_ja);
      st.textContent = `WIN5 2開催日比較完了: 推奨日 ${out.recommended_date}`;
    } else {
      renderWin5SingleTable(out, '');
      st.textContent = `WIN5最適化完了: ${out.kaisai_date} ` +
        `(${out.total_tickets}点 / EV ${out.formation_ev.toFixed(2)}倍)`;
    }
  } catch (e) {
    st.textContent = 'WIN5算出エラー: ' + e.message;
    document.getElementById('win5Summary').textContent = 'エラー: ' + e.message;
  }
}

async function runSettleDay() {
  const dt = document.getElementById('liveDateInput').value;
  const st = document.getElementById('statusText');
  st.textContent = `${dt} の確定レース結果・払戻を一括回収して台帳精算・自動回顧中...`;
  try {
    const res = await fetch('/api/crawl-batch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({start_date: dt, end_date: dt, max_races: 36, interval: 2.0})
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error || '結果回収失敗');
    await fetch('/api/ledger/settle', {method: 'POST'});
    await loadCrawlStatus();
    await loadLedger();
    await loadReviews();
    st.textContent =
      `当日精算・回顧完了: +${out.newly_ingested_races}R (払戻 +${out.ingested_payouts}件) 反映`;
  } catch (e) {
    st.textContent = '当日精算エラー: ' + e.message;
  }
}

async function runEnrich() {
  const raceId = document.getElementById('raceSelect').value;
  const st = document.getElementById('statusText');
  st.textContent = 'DuckDB過去走から41特徴量を自動補完中...';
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
        html_fetcher: LiveHtmlFetcherProtocol | None = None,
        auto_seed_samples: bool = True,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self.repository = repository or RaceDataRepository(db_path=self.settings.duckdb_path)
        self.feature_store = DuckDBFeatureStore(self.repository)
        self.html_fetcher: LiveHtmlFetcherProtocol = html_fetcher or RateLimitedHtmlFetcher(
            min_interval_sec=1.2
        )
        self.predictor = predictor or QuantitativePredictor(model_path=self.settings.model_path)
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
            raw_sm = query.get("score_mode", ["benter"])[0]
            bt_sm: ScoreMode = "pure" if raw_sm == "pure" else "benter"
            cache_key = f"bt:{strat}:{bt_sm}"
            if cache_key not in self._bt_cache:
                completed = self.repository.get_completed_races()
                if self.predictor.is_trained and len(completed) >= 20:
                    completed = select_validation_races(
                        completed,
                        val_ratio=self.predictor.val_ratio,
                    )
                report = run_backtest(
                    completed_races=completed,
                    predictor=self.predictor,
                    min_expected_value=self.settings.min_expected_value,
                    strategy=strat,
                    score_mode=bt_sm,
                )
                self._bt_cache[cache_key] = report.model_dump_json()
            return int(HTTPStatus.OK), "application/json; charset=utf-8", self._bt_cache[cache_key]

        if path == "/api/backtest-exotic":
            raw_strat = query.get("strategy", ["kelly"])[0]
            exotic_strat: BetSizingStrategy = "flat" if raw_strat == "flat" else "kelly"
            raw_sm = query.get("score_mode", ["benter"])[0]
            bte_sm: ScoreMode = "pure" if raw_sm == "pure" else "benter"
            raw_min_ev = query.get("min_ev", [None])[0]
            min_ev = (
                float(raw_min_ev) if raw_min_ev is not None else self.settings.min_expected_value
            )
            raw_gamma = query.get("stern_gamma", [None])[0]
            stern_gamma = float(raw_gamma) if raw_gamma is not None else None
            raw_types = query.get("bet_types", [",".join(DEFAULT_EXOTIC_BET_TYPES)])[0]
            bet_types = [s.strip() for s in raw_types.split(",") if s.strip()]

            cache_key = f"bte:{exotic_strat}:{bte_sm}:{min_ev}:{stern_gamma}:{','.join(bet_types)}"
            if cache_key not in self._bt_cache:
                completed = self.repository.get_completed_races()
                if self.predictor.is_trained and len(completed) >= 20:
                    completed = select_validation_races(
                        completed,
                        val_ratio=self.predictor.val_ratio,
                    )
                payout_lookup = self.repository.get_payout_lookup(completed.keys())
                exotic_report = run_exotic_backtest(
                    completed_races=completed,
                    payout_lookup=payout_lookup,
                    predictor=self.predictor,
                    bet_types=bet_types,
                    min_expected_value=min_ev,
                    strategy=exotic_strat,
                    stern_gamma=stern_gamma,
                    score_mode=bte_sm,
                )
                self._bt_cache[cache_key] = exotic_report.model_dump_json()
            return (
                int(HTTPStatus.OK),
                "application/json; charset=utf-8",
                self._bt_cache[cache_key],
            )

        if path == "/api/walk-forward":
            raw_strat = query.get("strategy", ["kelly"])[0]
            wf_strat: BetSizingStrategy = "flat" if raw_strat == "flat" else "kelly"
            raw_folds = query.get("folds", ["4"])[0]
            req_folds = max(2, min(8, int(raw_folds)))
            wf_key = f"wf:{wf_strat}:{req_folds}"
            if wf_key not in self._bt_cache:
                completed = self.repository.get_completed_races()
                wf_cache_file = PROJECT_ROOT / "models" / f"walk_forward_{wf_strat}.json"
                if wf_cache_file.exists() and len(completed) >= 100 and req_folds == 4:
                    cached_rep = WalkForwardReport.model_validate_json(
                        wf_cache_file.read_text(encoding="utf-8")
                    )
                    self._bt_cache[wf_key] = cached_rep.model_dump_json()
                elif len(completed) >= 4:
                    eff_folds = min(req_folds, max(2, len(completed) - 2))
                    rounds = 20 if len(completed) < 100 else 60
                    payout_lookup = self.repository.get_payout_lookup(completed.keys())
                    wf_rep = run_walk_forward_backtest(
                        completed_races=completed,
                        payout_lookup=payout_lookup,
                        num_folds=eff_folds,
                        num_boost_round=rounds,
                        min_expected_value=self.settings.min_expected_value,
                        strategy=wf_strat,
                    )
                    self._bt_cache[wf_key] = wf_rep.model_dump_json()
                else:
                    empty_wf = json.dumps(
                        {
                            "strategy": wf_strat,
                            "num_folds": 0,
                            "total_available_races": len(completed),
                            "total_evaluated_races": 0,
                            "folds": [],
                        },
                        ensure_ascii=False,
                    )
                    self._bt_cache[wf_key] = empty_wf
            return int(HTTPStatus.OK), "application/json; charset=utf-8", self._bt_cache[wf_key]

        if path == "/api/crawl-status":
            prog = self.repository.get_crawl_progress_summary()
            return int(HTTPStatus.OK), "application/json; charset=utf-8", prog.model_dump_json()

        if path == "/api/live-races":
            jst_today = (datetime.now(UTC) + timedelta(hours=9)).strftime("%Y%m%d")
            raw_dt = query.get("date", [jst_today])[0]
            kdt = raw_dt.strip().replace("-", "")
            list_url = f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={kdt}"
            list_html = self.html_fetcher.fetch_html_text(list_url)
            day_items = parse_live_day_race_items(list_html, kaisai_date=kdt)
            body = json.dumps(
                {
                    "kaisai_date": kdt,
                    "races": [it.model_dump() for it in day_items],
                },
                ensure_ascii=False,
            )
            return int(HTTPStatus.OK), "application/json; charset=utf-8", body

        if path == "/api/ledger":
            ledger_sum = self.repository.get_bet_ledger_summary()
            return (
                int(HTTPStatus.OK),
                "application/json; charset=utf-8",
                ledger_sum.model_dump_json(),
            )

        if path == "/api/reviews":
            target_rid = query.get("race_id", [""])[0].strip()
            if target_rid:
                rev_one = self.repository.get_race_review(target_rid)
                body_one = (
                    rev_one.model_dump_json()
                    if rev_one is not None
                    else json.dumps({"review": None}, ensure_ascii=False)
                )
                return int(HTTPStatus.OK), "application/json; charset=utf-8", body_one
            raw_lim = query.get("limit", ["10"])[0]
            lim = max(1, min(100, int(raw_lim)))
            rev_sum = self.repository.get_review_loop_summary(limit_recent=lim)
            return (
                int(HTTPStatus.OK),
                "application/json; charset=utf-8",
                rev_sum.model_dump_json(),
            )

        if path == "/api/ablation":
            raw_strat = query.get("strategy", ["flat"])[0]
            ab_strat: BetSizingStrategy = "kelly" if raw_strat == "kelly" else "flat"
            raw_sm = query.get("score_mode", ["benter"])[0]
            ab_sm: ScoreMode = "pure" if raw_sm == "pure" else "benter"
            ab_key = f"ablation:{ab_strat}:{ab_sm}"
            if ab_key not in self._bt_cache:
                completed = self.repository.get_completed_races()
                if self.predictor.is_trained and len(completed) >= 20:
                    completed = select_validation_races(
                        completed,
                        val_ratio=self.predictor.val_ratio,
                    )
                payout_lookup = self.repository.get_payout_lookup(completed.keys())
                ab_rep = run_ablation_study(
                    completed_races=completed,
                    payout_lookup=payout_lookup,
                    predictor=self.predictor,
                    min_expected_value=self.settings.min_expected_value,
                    strategy=ab_strat,
                    score_mode=ab_sm,
                    max_alpha_logit_delta=self.settings.max_alpha_total_logit_delta,
                    repository=self.repository,
                )
                self._bt_cache[ab_key] = ab_rep.model_dump_json()
            return int(HTTPStatus.OK), "application/json; charset=utf-8", self._bt_cache[ab_key]

        err = json.dumps({"error": f"Not Found: {path}"}, ensure_ascii=False)
        return int(HTTPStatus.NOT_FOUND), "application/json; charset=utf-8", err

    def handle_post(self, path: str, payload: dict[str, object]) -> tuple[int, str, str]:
        """POST リクエストを処理し (status_code, content_type, body) を返す。"""
        try:
            if path == "/api/predict":
                race_id = str(payload.get("race_id", "")).strip()
                dry_run = bool(payload.get("dry_run", True))
                raw_sm = str(payload.get("score_mode", "benter")).strip()
                pred_sm: ScoreMode = "pure" if raw_sm == "pure" else "benter"
                raw_fb = payload.get("enable_feedback_ev")
                fb_ev = bool(raw_fb) if raw_fb is not None else None
                pred_alpha = parse_alpha_overrides(
                    self.settings.to_alpha_config(),
                    disable_csv=str(payload.get("disable_alpha", "")),
                    only_csv=str(payload.get("only_alpha", "")),
                )
                result = self.pipeline.run_race(
                    race_id=race_id,
                    dry_run=dry_run,
                    score_mode=pred_sm,
                    enable_feedback_ev=fb_ev,
                    alpha_config=pred_alpha,
                )
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    result.model_dump_json(),
                )

            if path == "/api/live-race":
                race_target = str(payload.get("race", "")).strip()
                if not race_target:
                    raise ValueError(
                        "race (12桁 site_race_id または出馬表 URL) を指定してください。"
                    )
                raw_override = payload.get("race_id")
                norm_override = str(raw_override).strip() if raw_override else None
                dry_run = bool(payload.get("dry_run", True))
                raw_sm = str(payload.get("score_mode", "benter")).strip()
                lr_sm: ScoreMode = "pure" if raw_sm == "pure" else "benter"
                budget = int(str(payload.get("total_budget", 5_000)))
                p_mode = str(payload.get("portfolio_mode", "formation")).strip()
                max_t = int(str(payload.get("max_tickets", 5)))
                inc_exotic = bool(payload.get("include_exotic_odds", True))
                raw_fb = payload.get("enable_feedback_ev")
                fb_ev_live = bool(raw_fb) if raw_fb is not None else None
                sync_intra = bool(payload.get("sync_intraday", False))
                live_alpha = parse_alpha_overrides(
                    self.settings.to_alpha_config(),
                    disable_csv=str(payload.get("disable_alpha", "")),
                    only_csv=str(payload.get("only_alpha", "")),
                )
                live_out = execute_live_race_pipeline(
                    repository=self.repository,
                    feature_store=self.feature_store,
                    pipeline=self.pipeline,
                    predictor=self.predictor,
                    settings=self.settings,
                    fetcher=self.html_fetcher,
                    race_or_url=race_target,
                    norm_race_id_override=norm_override,
                    score_mode=lr_sm,
                    dry_run=dry_run,
                    total_budget=budget,
                    portfolio_mode=p_mode,
                    max_tickets=max_t,
                    include_exotic_odds=inc_exotic,
                    enable_feedback_ev=fb_ev_live,
                    alpha_config=live_alpha,
                    sync_intraday=sync_intra,
                )
                if live_out.intraday_sync and live_out.intraday_sync.newly_synced_races > 0:
                    self._bt_cache.clear()
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    live_out.model_dump_json(),
                )

            if path == "/api/place-ev":
                race_target = str(payload.get("race", "")).strip()
                raw_rid = payload.get("race_id")
                race_id_val = str(raw_rid).strip() if raw_rid else ""
                raw_pw = payload.get("pure_weight", 0.75)
                pure_w = float(str(raw_pw))
                raw_cw = payload.get("course_weight", 0.55)
                course_w = float(str(raw_cw))
                inc_exotic = bool(payload.get("include_exotic_odds", False))
                sync_intra = bool(payload.get("sync_intraday", False))
                allow_predraw = bool(payload.get("allow_unnumbered_predraw", True))
                raw_entries = payload.get("entries")

                if race_target:
                    pe_out = execute_place_ev_pipeline(
                        repository=self.repository,
                        feature_store=self.feature_store,
                        predictor=self.predictor,
                        settings=self.settings,
                        fetcher=self.html_fetcher,
                        race_or_url=race_target,
                        norm_race_id_override=race_id_val or None,
                        pure_weight=pure_w,
                        course_weight=course_w,
                        include_exotic_odds=inc_exotic,
                        sync_intraday=sync_intra,
                        allow_unnumbered_predraw=allow_predraw,
                    )
                elif isinstance(raw_entries, list) and raw_entries:
                    parsed_entries = [HorseEntry.model_validate(item) for item in raw_entries]
                    eff_rid = race_id_val or parsed_entries[0].race_id
                    pe_out = run_place_ev_for_stored_race(
                        repository=self.repository,
                        predictor=self.predictor,
                        race_id=eff_rid,
                        pure_weight=pure_w,
                        course_weight=course_w,
                        entries_override=parsed_entries,
                        feature_store=self.feature_store,
                    )
                elif race_id_val:
                    pe_out = run_place_ev_for_stored_race(
                        repository=self.repository,
                        predictor=self.predictor,
                        race_id=race_id_val,
                        pure_weight=pure_w,
                        course_weight=course_w,
                    )
                else:
                    raise ValueError("race, race_id, または entries のいずれかを指定してください。")

                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    pe_out.model_dump_json(),
                )

            if path == "/api/review-race":
                race_id = str(payload.get("race_id", "")).strip()
                if not race_id:
                    raise ValueError("race_id を指定してください。")
                dry_run = bool(payload.get("dry_run", False))
                auto_flag = bool(payload.get("auto", False))
                prefer_gem: bool | None = False if dry_run else (None if auto_flag else True)
                rev_out = run_race_review(
                    repository=self.repository,
                    race_id=race_id,
                    predictor=self.predictor,
                    analyzer=self.analyzer,
                    settings=self.settings,
                    prefer_gemini=prefer_gem,
                )
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    rev_out.model_dump_json(),
                )

            if path == "/api/scan-day":
                jst_today = (datetime.now(UTC) + timedelta(hours=9)).strftime("%Y%m%d")
                raw_dt = str(payload.get("date", jst_today)).strip() or jst_today
                min_r = max(1, min(12, int(str(payload.get("min_race_no", 9)))))
                max_r = max(1, min(12, int(str(payload.get("max_race_no", 12)))))
                venue_f = str(payload.get("venue_filter", "")).strip()
                raw_sm = str(payload.get("score_mode", "benter")).strip()
                sc_sm: ScoreMode = "pure" if raw_sm == "pure" else "benter"
                budget = int(str(payload.get("total_budget", 5_000)))
                inc_exotic = bool(payload.get("include_exotic_odds", True))
                sync_intra_sc = bool(payload.get("sync_intraday", False))
                sc_alpha = parse_alpha_overrides(
                    self.settings.to_alpha_config(),
                    disable_csv=str(payload.get("disable_alpha", "")),
                    only_csv=str(payload.get("only_alpha", "")),
                )
                scan_out = scan_live_day_races(
                    repository=self.repository,
                    feature_store=self.feature_store,
                    pipeline=self.pipeline,
                    predictor=self.predictor,
                    settings=self.settings,
                    fetcher=self.html_fetcher,
                    kaisai_date=raw_dt,
                    min_race_no=min_r,
                    max_race_no=max_r,
                    venue_filter=venue_f,
                    score_mode=sc_sm,
                    total_budget=budget,
                    include_exotic_odds=inc_exotic,
                    alpha_config=sc_alpha,
                    sync_intraday=sync_intra_sc,
                )
                if scan_out.intraday_sync and scan_out.intraday_sync.newly_synced_races > 0:
                    self._bt_cache.clear()
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    scan_out.model_dump_json(),
                )

            if path == "/api/sync-intraday":
                jst_today = (datetime.now(UTC) + timedelta(hours=9)).strftime("%Y%m%d")
                raw_dt = str(payload.get("date", jst_today)).strip() or jst_today
                before_r = max(1, min(13, int(str(payload.get("before_race_number", 12)))))
                venue_f = str(payload.get("venue_filter", "")).strip()
                sync_out = sync_intraday_prior_results(
                    repository=self.repository,
                    feature_store=self.feature_store,
                    fetcher=self.html_fetcher,
                    kaisai_date=raw_dt,
                    before_race_number=before_r,
                    venue_filter=venue_f,
                    settings=self.settings,
                    analyzer=self.analyzer,
                )
                if sync_out.newly_synced_races > 0:
                    self._bt_cache.clear()
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    sync_out.model_dump_json(),
                )

            if path == "/api/win5":
                jst_today = (datetime.now(UTC) + timedelta(hours=9)).strftime("%Y%m%d")
                raw_dt = str(payload.get("date", jst_today)).strip() or jst_today
                cmp_dt = str(payload.get("compare_date", "")).strip()
                budget_w5 = max(100, int(str(payload.get("budget_yen", 6_000))))
                pool_w5 = max(1_000_000, int(str(payload.get("pool_yen", 600_000_000))))
                co_w5 = max(0, int(str(payload.get("carryover_yen", 0))))
                cmp_co_w5 = max(0, int(str(payload.get("compare_carryover_yen", 0))))
                max_leg = max(1, min(8, int(str(payload.get("max_per_leg", 6)))))
                offline_w5 = bool(payload.get("offline", False))
                sync_w5 = bool(payload.get("sync_intraday", False)) and not offline_w5
                raw_sm_w5 = str(payload.get("score_mode", "benter")).strip()
                w5_sm: ScoreMode = "pure" if raw_sm_w5 == "pure" else "benter"
                raw_st_w5 = str(payload.get("strategy_mode", "ev_anti_crowd")).strip()
                w5_strat: Win5StrategyMode = (
                    "hit_prob"
                    if raw_st_w5 == "hit_prob"
                    else ("balanced" if raw_st_w5 == "balanced" else "ev_anti_crowd")
                )
                w5_alpha = parse_alpha_overrides(
                    self.settings.to_alpha_config(),
                    disable_csv=str(payload.get("disable_alpha", "")),
                    only_csv=str(payload.get("only_alpha", "")),
                )
                raw_races_val = payload.get("races", "")
                if isinstance(raw_races_val, list):
                    explicit_r = [str(x).strip() for x in raw_races_val if str(x).strip()] or None
                else:
                    explicit_r = [
                        s.strip() for s in str(raw_races_val).split(",") if s.strip()
                    ] or None

                if cmp_dt:
                    cmp_out = compare_win5_days(
                        repository=self.repository,
                        feature_store=self.feature_store,
                        pipeline=self.pipeline,
                        predictor=self.predictor,
                        settings=self.settings,
                        fetcher=None if offline_w5 else self.html_fetcher,
                        primary_date=raw_dt,
                        compare_date=cmp_dt,
                        budget_yen=budget_w5,
                        pool_yen=pool_w5,
                        primary_carryover_yen=co_w5,
                        compare_carryover_yen=cmp_co_w5,
                        strategy_mode=w5_strat,
                        score_mode=w5_sm,
                        max_per_leg=max_leg,
                        alpha_config=w5_alpha,
                        sync_intraday=sync_w5,
                        offline=offline_w5,
                    )
                    return (
                        int(HTTPStatus.OK),
                        "application/json; charset=utf-8",
                        cmp_out.model_dump_json(),
                    )

                w5_out = run_win5_simulation(
                    repository=self.repository,
                    feature_store=self.feature_store,
                    pipeline=self.pipeline,
                    predictor=self.predictor,
                    settings=self.settings,
                    fetcher=None if offline_w5 else self.html_fetcher,
                    kaisai_date=raw_dt,
                    explicit_races=explicit_r,
                    budget_yen=budget_w5,
                    pool_yen=pool_w5,
                    carryover_yen=co_w5,
                    strategy_mode=w5_strat,
                    score_mode=w5_sm,
                    max_per_leg=max_leg,
                    alpha_config=w5_alpha,
                    sync_intraday=sync_w5,
                    offline=offline_w5,
                )
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    w5_out.model_dump_json(),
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

            if path == "/api/portfolio":
                race_id = str(payload.get("race_id", "")).strip()
                budget = int(str(payload.get("total_budget", 5_000)))
                mode = str(payload.get("mode", "kelly")).strip()
                raw_sm = str(payload.get("score_mode", "benter")).strip()
                pf_sm: ScoreMode = "pure" if raw_sm == "pure" else "benter"
                max_tickets = max(1, min(10, int(str(payload.get("max_tickets", 5)))))
                raw_pipe = payload.get("pipeline_result")
                if isinstance(raw_pipe, dict):
                    pipe_res = HybridPipelineResult.model_validate(raw_pipe)
                    pf_sm = "pure" if pipe_res.score_mode == "pure" else "benter"
                else:
                    if not race_id:
                        raise ValueError("race_id を指定してください。")
                    pipe_res = self.pipeline.run_race(
                        race_id=race_id,
                        dry_run=True,
                        score_mode=pf_sm,
                    )
                stern_gamma = self.predictor.stern_gamma_for_mode(pf_sm)
                race_entries = (
                    self.repository.get_race_entries(pipe_res.race_id) if pipe_res.race_id else []
                )
                mkt_odds_map = (
                    self.repository.get_race_market_odds_map(pipe_res.race_id)
                    if pipe_res.race_id
                    else {}
                )
                sheet = build_ticket_portfolio_sheet(
                    pipeline_result=pipe_res,
                    total_budget=budget,
                    mode=mode,
                    min_expected_value=self.settings.min_expected_value,
                    max_tickets=max_tickets,
                    stern_gamma=stern_gamma,
                    entries=race_entries or None,
                    market_odds_map=mkt_odds_map or None,
                )
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    sheet.model_dump_json(),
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
                raw_shutuba = self.html_fetcher.fetch_html_text(url)
                entries = parse_shutuba_html(html_text=raw_shutuba, race_id=race_id)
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
                raw_html = self.html_fetcher.fetch_html_text(url)
                parsed_res = ingest_single_result_html(
                    repository=self.repository,
                    feature_store=self.feature_store,
                    html_text=raw_html,
                    norm_race_id=race_id,
                    settings=self.settings,
                    analyzer=self.analyzer,
                )
                self._bt_cache.clear()
                saved_rev = self.repository.get_race_review(race_id)
                res_payload = {
                    "race_id": race_id,
                    "race_name": parsed_res.race_name,
                    "course": parsed_res.course,
                    "ingested_completed_horses": len(parsed_res.pre_race_entries),
                    "ingested_payouts": len(parsed_res.payouts),
                    "review_mode": saved_rev.review_mode if saved_rev else None,
                    "review_failure_category": saved_rev.failure_category if saved_rev else None,
                }
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    json.dumps(res_payload, ensure_ascii=False),
                )

            if path == "/api/crawl-batch":
                start_date = str(payload.get("start_date", "2021-08-01")).strip()
                raw_end = payload.get("end_date")
                end_date = str(raw_end).strip() if raw_end else None
                max_races = max(1, min(500, int(str(payload.get("max_races", 24)))))
                interval_sec = max(2.0, float(str(payload.get("interval", 2.5))))
                crawler = HistoricalJraCrawler(
                    repository=self.repository,
                    min_interval_sec=interval_sec,
                    settings=self.settings,
                    analyzer=self.analyzer,
                )
                batch_sum = crawler.crawl_period(
                    start_date=start_date,
                    end_date=end_date,
                    max_races=max_races,
                )
                if batch_sum.newly_ingested_races > 0:
                    self._bt_cache.clear()
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    batch_sum.model_dump_json(),
                )

            if path == "/api/rebuild-features":
                since = str(payload.get("since", "")).strip()
                rb_res = self.feature_store.rebuild_chronological_features(since_race_id=since)
                self._bt_cache.clear()
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    json.dumps(rb_res, ensure_ascii=False),
                )

            if path == "/api/market-odds":
                race_id = str(payload.get("race_id", "")).strip()
                spec = str(payload.get("odds_spec", "")).strip()
                if not race_id or not spec:
                    raise ValueError("race_id と odds_spec を指定してください。")
                recs = parse_exotic_odds_spec(race_id=race_id, spec=spec)
                saved = self.repository.ingest_market_odds(recs)
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    json.dumps(
                        {"race_id": race_id, "ingested_market_odds": saved},
                        ensure_ascii=False,
                    ),
                )

            if path == "/api/ledger/record":
                from keiba_ai.schemas import TicketPortfolioSheet

                raw_sheet = payload.get("sheet")
                score_mode = str(payload.get("score_mode", "benter")).strip()
                if isinstance(raw_sheet, dict):
                    sheet_obj = TicketPortfolioSheet.model_validate(raw_sheet)
                else:
                    race_id = str(payload.get("race_id", "")).strip()
                    if not race_id:
                        raise ValueError("sheet または race_id を指定してください。")
                    budget = int(str(payload.get("total_budget", 5_000)))
                    mode = str(payload.get("mode", "formation")).strip()
                    sm_lit: ScoreMode = "pure" if score_mode == "pure" else "benter"
                    pipe_res = self.pipeline.run_race(
                        race_id=race_id,
                        dry_run=True,
                        score_mode=sm_lit,
                    )
                    r_entries = self.repository.get_race_entries(race_id)
                    mkt_map = self.repository.get_race_market_odds_map(race_id)
                    sheet_obj = build_ticket_portfolio_sheet(
                        pipeline_result=pipe_res,
                        total_budget=budget,
                        mode=mode,
                        min_expected_value=self.settings.min_expected_value,
                        stern_gamma=self.predictor.stern_gamma_for_mode(sm_lit),
                        entries=r_entries or None,
                        market_odds_map=mkt_map or None,
                    )
                recorded = self.repository.record_portfolio_to_ledger(
                    sheet=sheet_obj,
                    score_mode=score_mode,
                )
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    json.dumps(
                        {
                            "race_id": sheet_obj.race_id,
                            "recorded_tickets": recorded,
                            "allocated_total": sheet_obj.allocated_total,
                        },
                        ensure_ascii=False,
                    ),
                )

            if path == "/api/ledger/settle":
                settled_cnt = self.repository.settle_pending_ledger_bets()
                return (
                    int(HTTPStatus.OK),
                    "application/json; charset=utf-8",
                    json.dumps({"settled_tickets": settled_cnt}, ensure_ascii=False),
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
