"""Standalone HTML Trace Replay & MuJoCo X-Z SVG Trajectory Viewer (v1.1)."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>RoboHarness v1.1 — Audit-Hardened MuJoCo + Live Qwen-35B Trace Replay</title>
  <style>
    :root {
      --bg: #0f172a; --panel: #1e293b; --panel-2: #0b1220; --border: #334155;
      --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
      --ok: #22c55e; --warn: #f59e0b; --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
    header { padding: 24px 32px; border-bottom: 1px solid var(--border); background: linear-gradient(135deg, #0f172a 0%, #172554 100%); }
    header h1 { margin: 0 0 6px; font-size: 22px; }
    header p { margin: 0; color: var(--muted); font-size: 13px; }
    main { max-width: 1320px; margin: 0 auto; padding: 24px 32px 64px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-bottom: 20px; }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }
    .card h3 { margin: 0 0 6px; font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi { font-size: 28px; font-weight: 700; }
    .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
    .b-ok { background: rgba(34,197,94,0.18); color: #86efac; }
    .b-warn { background: rgba(245,158,11,0.18); color: #fcd34d; }
    .b-err { background: rgba(239,68,68,0.18); color: #fca5a5; }
    .b-info { background: rgba(56,189,248,0.18); color: #7dd3fc; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; background: var(--panel-2); }
    section { margin-bottom: 26px; }
    section h2 { font-size: 16px; margin: 0 0 10px; color: #f8fafc; }
    .replay-box { display: grid; grid-template-columns: 320px 1fr; gap: 16px; }
    @media (max-width: 900px) { .replay-box { grid-template-columns: 1fr; } }
    .ep-list { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; max-height: 620px; overflow-y: auto; }
    .ep-item { padding: 10px 14px; border-bottom: 1px solid var(--border); cursor: pointer; font-size: 12px; }
    .ep-item:hover { background: rgba(56,189,248,0.08); }
    .ep-item.active { background: rgba(56,189,248,0.18); border-left: 3px solid var(--accent); }
    .trace-pane { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; max-height: 620px; overflow-y: auto; }
    .svg-box { background: #020617; border: 1px solid var(--border); border-radius: 8px; padding: 10px; margin-bottom: 14px; }
    .span-card { background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 11px 13px; margin-bottom: 10px; }
    .span-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 5px; }
    pre { margin: 6px 0 0; padding: 8px 10px; background: #020617; border-radius: 6px; font-size: 11.5px; overflow-x: auto; color: #cbd5e1; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  </style>
</head>
<body>
<header>
  <h1>RoboHarness v1.1 — Audit-Hardened Real MuJoCo 3.x + Live Qwen-35B Trace Replay</h1>
  <p id="meta-line"></p>
</header>
<main>
  <section>
    <h2>1. Paired Unseen Benchmark Summary (Wilson 95% CI, Served-Model Verified &amp; Watchdog Telemetry)</h2>
    <div class="grid" id="kpi-grid"></div>
    <div class="card">
      <table>
        <thead>
          <tr>
            <th>Arm</th><th>Success Rate (Wilson 95% CI)</th><th>Avg Turns</th><th>Avg Recoveries</th>
            <th>P50 / P95 LLM (ms)</th><th>Max Obs Age (ms)</th><th>Min Control Hz</th><th>Failure Taxonomy</th>
          </tr>
        </thead>
        <tbody id="summary-tbody"></tbody>
      </table>
      <p class="sub" id="mcnemar-line" style="margin-top:10px;"></p>
    </div>
  </section>

  <section>
    <h2>2. 5-Family Stress Breakdown (Variable Obstacle, Impulse, Noisy Perception &amp; Extreme Combo)</h2>
    <div class="card">
      <table>
        <thead>
          <tr><th>Task Family</th><th>Arm S (Sync)</th><th>Arm A (Async NoRec)</th><th>Arm B (+Recovery)</th><th>Arm C (+Frozen Mem)</th></tr>
        </thead>
        <tbody id="family-tbody"></tbody>
      </table>
    </div>
  </section>

  <section>
    <h2>3. Interactive MuJoCo X–Z Trajectory SVG &amp; JSONL Span Inspector</h2>
    <div class="replay-box">
      <div class="ep-list" id="ep-list"></div>
      <div class="trace-pane" id="trace-pane"></div>
    </div>
  </section>
</main>
<script>
const REPORT = __REPORT_JSON__;
const EPISODES = __EPISODES_JSON__;
const GEOMS = __GEOMS_JSON__;

const servedStr = (REPORT.served_models_verified || [REPORT.requested_model]).join(", ");
document.getElementById("meta-line").textContent =
  `${REPORT.benchmark} | Served Model (HTTP verified): ${servedStr} | Unseen N=${REPORT.unseen_n_per_arm}/arm | ParseFallbacks=${REPORT.parse_fallbacks}`;

const kpiGrid = document.getElementById("kpi-grid");
const summaryTbody = document.getElementById("summary-tbody");
const armOrder = ["Arm_S_SyncBlocking", "Arm_A_AsyncNoRecovery", "Arm_B_AsyncRecovery", "Arm_C_AsyncRecoveryMem"];

for (const arm of armOrder) {
  const s = REPORT.summaries[arm];
  if (!s) continue;
  const color = s.sr_pct >= 80 ? "var(--ok)" : (s.sr_pct >= 40 ? "var(--warn)" : "var(--err)");
  kpiGrid.innerHTML += `
    <div class="card">
      <h3>${arm}</h3>
      <div class="kpi" style="color:${color}">${s.sr_pct.toFixed(1)}%</div>
      <div class="sub">${s.success_count}/${s.n} · 95% CI [${s.ci95_pct[0]}%, ${s.ci95_pct[1]}%]</div>
      <div class="sub">Max obs_age: <b>${s.max_obs_age_ms} ms</b> · Min Hz: <b>${s.min_control_hz}</b></div>
    </div>`;
  const tax = Object.entries(s.taxonomy).map(([k,v]) => `${k}:${v}`).join(", ");
  summaryTbody.innerHTML += `
    <tr>
      <td class="mono">${arm}</td>
      <td><b>${s.sr_pct.toFixed(1)}%</b> [${s.ci95_pct[0]}%, ${s.ci95_pct[1]}%] (${s.success_count}/${s.n})</td>
      <td>${s.avg_turns}</td>
      <td>${s.avg_recoveries}</td>
      <td>${s.p50_llm_ms} / ${s.p95_llm_ms}</td>
      <td>${s.max_obs_age_ms > 200 ? '<span class="badge b-err">' + s.max_obs_age_ms + ' ms</span>' : '<span class="badge b-ok">' + s.max_obs_age_ms + ' ms</span>'}</td>
      <td>${s.min_control_hz}</td>
      <td class="mono" style="font-size:11px">${tax}</td>
    </tr>`;
}

const pm = REPORT.paired_mcnemar || {};
document.getElementById("mcnemar-line").innerHTML =
  "<b>Exact Paired McNemar Tests:</b> " +
  Object.entries(pm).map(([k,v]) => `${k}: b_only=${v.b_only}, a_only=${v.a_only}, <b>p=${v.p_value}</b>`).join(" &nbsp;|&nbsp; ");

const famTbody = document.getElementById("family-tbody");
for (const [fam, row] of Object.entries(REPORT.family_breakdown || {})) {
  const fmt = (x) => x ? `${x.success}/${x.n} (${x.sr_pct}%) · ${x.avg_turns}t / ${x.avg_recoveries}r` : "-";
  famTbody.innerHTML += `
    <tr>
      <td class="mono"><b>${fam}</b></td>
      <td>${fmt(row.Arm_S_SyncBlocking)}</td>
      <td>${fmt(row.Arm_A_AsyncNoRecovery)}</td>
      <td>${fmt(row.Arm_B_AsyncRecovery)}</td>
      <td>${fmt(row.Arm_C_AsyncRecoveryMem)}</td>
    </tr>`;
}

function buildSideSvg(epId, spans) {
  const g = GEOMS[epId];
  const W = 740, H = 190;
  // Map x in [-0.30, 0.45] -> [40, 700], z in [0.0, 0.42] -> [165, 20]
  const mx = x => 40 + ((x + 0.30) / 0.75) * 660;
  const mz = z => 165 - (Math.max(0, Math.min(0.42, z)) / 0.42) * 145;
  let elems = `<line x1="30" y1="165" x2="710" y2="165" stroke="#475569" stroke-width="2"/>`;
  elems += `<text x="35" y="182" fill="#94a3b8" font-size="10">MuJoCo Side View (X–Z meters)</text>`;

  if (g && g.initial) {
    const init = g.initial, fin = g.final;
    if (init.obstacle && init.obstacle.present) {
      const ox1 = mx(init.obstacle.x - init.obstacle.sx);
      const ox2 = mx(init.obstacle.x + init.obstacle.sx);
      const ozTop = mz(init.obstacle.height);
      elems += `<rect x="${ox1}" y="${ozTop}" width="${Math.max(6, ox2 - ox1)}" height="${165 - ozTop}" fill="rgba(239,68,68,0.55)" stroke="#ef4444" stroke-width="1.5"/>`;
      elems += `<text x="${ox1 - 12}" y="${ozTop - 4}" fill="#fca5a5" font-size="10">obs h=${init.obstacle.height}m</text>`;
    }
    const gx = mx(init.goal_xy[0]);
    elems += `<rect x="${gx - 20}" y="160" width="40" height="6" fill="#22c55e"/>`;
    elems += `<text x="${gx - 18}" y="182" fill="#86efac" font-size="10">Goal</text>`;

    const bx0 = mx(init.block_pos[0]), bz0 = mz(init.block_pos[2]);
    elems += `<circle cx="${bx0}" cy="${bz0}" r="6" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="2,2"/>`;
    const bx1 = mx(fin.block_pos[0]), bz1 = mz(fin.block_pos[2]);
    elems += `<rect x="${bx1 - 6}" y="${bz1 - 6}" width="12" height="12" fill="#f59e0b"/>`;
  }

  let pts = [];
  for (const sp of spans) {
    if (!sp.eef_pos || sp.eef_pos.length < 3) continue;
    const x = mx(sp.eef_pos[0]), z = mz(sp.eef_pos[2]);
    pts.push(`${x.toFixed(1)},${z.toFixed(1)}`);
  }
  if (pts.length >= 2) {
    elems += `<polyline points="${pts.join(" ")}" fill="none" stroke="#38bdf8" stroke-width="2"/>`;
  }
  for (const sp of spans) {
    if (!sp.eef_pos || sp.eef_pos.length < 3) continue;
    const x = mx(sp.eef_pos[0]), z = mz(sp.eef_pos[2]);
    const col = sp.exec_ok ? "#38bdf8" : "#ef4444";
    elems += `<circle cx="${x}" cy="${z}" r="5" fill="${col}" stroke="#0f172a" stroke-width="1.5"/>`;
    elems += `<text x="${x + 7}" y="${z - 4}" fill="#e2e8f0" font-size="10">T${sp.turn}</text>`;
  }
  return `<div class="svg-box"><svg viewBox="0 0 ${W} ${H}" width="100%" height="190">${elems}</svg></div>`;
}

const epList = document.getElementById("ep-list");
const tracePane = document.getElementById("trace-pane");
const epIds = Object.keys(EPISODES);

function renderEpisode(epId) {
  document.querySelectorAll(".ep-item").forEach(el => el.classList.toggle("active", el.dataset.id === epId));
  const spans = EPISODES[epId] || [];
  const g = GEOMS[epId];
  const outcomeTag = g ? (g.physical_success ? '<span class="badge b-ok">PHYSICAL SUCCESS</span>' : `<span class="badge b-err">${g.failure_class}</span>`) : "";
  let htmlStr = `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;"><h3 style="margin:0" class="mono">${epId}</h3>${outcomeTag}</div>`;
  htmlStr += buildSideSvg(epId, spans);
  for (const sp of spans) {
    const arbBadge = sp.arbiter_status === "allowed" ? "b-ok" : (sp.arbiter_status === "clamped" ? "b-warn" : "b-err");
    const okBadge = sp.exec_ok ? "b-ok" : "b-err";
    const eef = (sp.eef_pos || []).map(v => Number(v).toFixed(3)).join(", ");
    htmlStr += `
      <div class="span-card">
        <div class="span-head">
          <div><b>Turn ${sp.turn}</b> · <span class="mono">${sp.tool_name}</span></div>
          <div>
            <span class="badge ${arbBadge}">Arbiter: ${sp.arbiter_status}</span>
            <span class="badge ${okBadge}">${sp.exec_ok ? "OK" : sp.fault_type}</span>
            <span class="badge b-info">LLM ${Number(sp.llm_latency_ms).toFixed(0)}ms · obs_age ${Number(sp.obs_age_ms).toFixed(1)}ms · ${Number(sp.control_hz).toFixed(0)}Hz</span>
          </div>
        </div>
        <div class="sub">EEF: [${eef}] · Message: ${sp.message || ""}</div>
        <pre>${JSON.stringify(sp.arguments, null, 2)}</pre>
      </div>`;
  }
  tracePane.innerHTML = htmlStr;
}

for (const epId of epIds) {
  const spans = EPISODES[epId];
  const g = GEOMS[epId];
  const ok = g ? g.physical_success : !spans.some(s => !s.exec_ok);
  const el = document.createElement("div");
  el.className = "ep-item mono";
  el.dataset.id = epId;
  el.innerHTML = `<div>${epId}</div><div class="sub">${spans.length} turns · ${ok ? '<span class="badge b-ok">SUCCESS</span>' : '<span class="badge b-err">' + (g ? g.failure_class : 'FAIL') + '</span>'}</div>`;
  el.onclick = () => renderEpisode(epId);
  epList.appendChild(el);
}
if (epIds.length > 0) renderEpisode(epIds[0]);
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Render RoboHarness v1.1 traces + SVG trajectories to HTML")
    parser.add_argument("--results", required=True)
    parser.add_argument("--traces", required=True)
    parser.add_argument("--geometries", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    report = json.loads(Path(args.results).read_text(encoding="utf-8"))
    geoms = json.loads(Path(args.geometries).read_text(encoding="utf-8")) if args.geometries and Path(args.geometries).exists() else {}
    episodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with Path(args.traces).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                episodes[rec["episode_id"]].append(rec)

    out_html = HTML_TEMPLATE.replace("__REPORT_JSON__", json.dumps(report, ensure_ascii=False))
    out_html = out_html.replace("__EPISODES_JSON__", json.dumps(dict(episodes), ensure_ascii=False))
    out_html = out_html.replace("__GEOMS_JSON__", json.dumps(geoms, ensure_ascii=False))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_html, encoding="utf-8")
    print(f"Rendered HTML SVG Trace Dashboard: {out_path} ({len(episodes)} episodes)")


if __name__ == "__main__":
    main()
