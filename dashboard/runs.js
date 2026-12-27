// Training monitor for the block-token dashboard. Active only when the page is served by serve.py.
{
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const PAL = ["#1240e0", "#e2451c", "#0d9488", "#a16207", "#7c3aed", "#db2777", "#475569", "#65a30d"];
const local = /^(localhost|127\.0\.0\.1|\[::1\]|0\.0\.0\.0)$/.test(location.hostname) || location.search.includes("server");

const CSS = `
#runsOn .tltext{font-family:ui-monospace,Consolas,monospace;font-size:13px;line-height:1.75;white-space:pre-wrap;word-break:break-word;max-height:560px;overflow:auto;border:1px solid var(--line);border-radius:8px;padding:10px 12px;background:var(--bg);margin-top:8px}
#runsOn .tltext span{border-radius:2px}
#runsOn .tltext span:hover,#runsOn .tltext span.hl{outline:2px solid currentColor}
#runsOn .tltop{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:14px;margin-top:10px}
#runsOn .tltop td{font-family:ui-monospace,Consolas,monospace;font-size:12px;cursor:pointer}
#runsOn .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:14px;margin-top:12px}
#runsOn .card{background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
#runsOn .card h3{margin:0 0 2px;font-size:16px}
#runsOn .card .note{margin:0 0 4px}
#runsOn svg.ch{width:100%;height:200px;display:block}
#runsOn .legend{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:13px;margin:6px 0}
#runsOn .legend i{display:inline-block;width:14px;height:3px;margin-right:5px;vertical-align:3px}
#runsOn .info{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:10px;margin:10px 0}
#runsOn .info b{display:block;font:600 20px "Space Grotesk",Inter,sans-serif;color:var(--coi)}
#runsOn .info span{font-size:13px;color:var(--mute)}
#runsOn pre.log{max-height:220px;font-size:12px;white-space:pre-wrap}
#runsOn .heat td{text-align:center;font-variant-numeric:tabular-nums;border:1px solid var(--line)}
#runsOn tr.focus td{background:var(--zone)}
#runsOn .ctl{display:flex;flex-wrap:wrap;gap:12px;align-items:center;font-size:14px;margin-top:10px}
#runsOn .ctl input[type=range]{width:140px}
#runsOn .bar{height:6px;background:var(--off);border-radius:3px;overflow:hidden;min-width:60px}
#runsOn .bar div{height:100%;background:var(--co)}
`;

const HTML = `
<div class="act"><input class="runinput" id="runName" aria-label="Run name" value="block_b16_w128"><button class="pri" id="launch" type="button">Launch run with this config</button><label title="Train inside WSL (Ubuntu). There torch.compile and flex attention work: set Compile on and Attention backend to flex for the fastest training."><input type="checkbox" id="runWsl"> run in WSL (faster with compile + flex)</label><span id="launchMsg" class="note"></span></div>
<div class="scroll"><table><thead><tr><th>Show</th><th>Run</th><th>Status</th><th>Progress</th><th>Loss</th><th>Eval loss</th><th>Tok/s</th><th>ETA</th><th></th></tr></thead><tbody id="runRows"></tbody></table></div>
<div class="ctl">
  <label for="smooth">Smoothing</label><input type="range" id="smooth" min="0" max="0.99" step="0.01" value="0.8"><span id="smoothV">0.80</span>
  <label><input type="checkbox" id="logy"> Log scale for loss</label>
  <label><input type="checkbox" id="xtok"> X axis in tokens</label>
  <label><input type="checkbox" id="logx"> Log scale for x axis</label>
</div>
<div class="legend" id="legend"></div>
<div class="grid">
  <div class="card"><h3>Training loss</h3><p class="note">Thin: raw. Thick: smoothed.</p><svg class="ch" id="c_loss"></svg></div>
  <div class="card"><h3>Eval loss</h3><p class="note">Held-out data, at every eval.</p><svg class="ch" id="c_eval"></svg></div>
  <div class="card"><h3>Loss by position in the sequence</h3><p class="note">Latest eval. Falling to the right means far context is used.</p><svg class="ch" id="c_pos"></svg></div>
  <div class="card"><h3>Learning rate</h3><svg class="ch" id="c_lr"></svg></div>
  <div class="card"><h3>Gradient norm</h3><p class="note">Before clipping.</p><svg class="ch" id="c_gn"></svg></div>
  <div class="card"><h3>Throughput</h3><p class="note">Tokens per second.</p><svg class="ch" id="c_tps"></svg></div>
  <div class="card"><h3>GPU memory</h3><p class="note">Peak allocated, GB.</p><svg class="ch" id="c_mem"></svg></div>
  <div class="card"><h3>Long-range accuracy</h3><p class="note">Needle recall or synthetic answer accuracy, per eval.</p><svg class="ch" id="c_acc"></svg></div>
  <div class="card"><h3>Block-token use: extra loss without them</h3><p class="note">Eval loss increase when normal tokens can't see block tokens. Solid: all hidden. Dashed: only far ones (beyond the window). Dotted: swapped with another sequence's. Near zero means the blocks are not used.</p><svg class="ch" id="c_bu"></svg></div>
  <div class="card"><h3>Extra loss by position, blocks hidden</h3><p class="note">Latest eval. Rising to the right means block tokens carry far-away information.</p><svg class="ch" id="c_bupos"></svg></div>
  <div class="card"><h3>Attention on block tokens</h3><p class="note">Share of normal tokens' attention, %. Solid: all block tokens. Dashed: far ones only.</p><svg class="ch" id="c_buatt"></svg></div>
  <div class="card"><h3>Needle with and without blocks</h3><p class="note">Mean needle recall, %. Solid: normal. Dashed: block tokens hidden.</p><svg class="ch" id="c_bunh"></svg></div>
  <div class="card"><h3>Needle: log-probability of the right digits</h3><p class="note">Mean log-prob per digit of the hidden number (higher = better; about −2.3 is a blind guess between 10 digits). Shows retrieval forming before exact recall. Solid: normal. Dashed: block tokens hidden.</p><svg class="ch" id="c_nlp"></svg></div>
  <div class="card"><h3>Loops sampled</h3><p class="note">Only for looped models with random loop counts.</p><svg class="ch" id="c_loops"></svg></div>
</div>
<h3>Run details</h3>
<p class="note" id="focusNote">Click a run's name to see its details.</p>
<div class="info" id="info"></div>
<div id="needle"></div>
<h3>Token loss viewer</h3>
<p class="note">The loss of every token in one text sample, for each run ticked above (up to 6), using its latest checkpoint. Computed on the CPU and cached, so it doesn't disturb a training run. Hover a token for the details.</p>
<div class="act">
  <label>Sample <input id="tlSample" type="number" value="0" min="0" style="width:5em"></label>
  <select id="tlSplit" aria-label="Data"><option value="eval">held-out text</option><option value="train">training text</option></select>
  <select id="tlTokens" aria-label="Tokens"><option value="512">512 tokens</option><option value="1024" selected>1024 tokens</option><option value="2048">2048 tokens</option></select>
  <label><input type="checkbox" id="tlAblate"> also block models with block tokens hidden</label>
  <button type="button" class="pri" id="tlLoad">Load</button><button type="button" id="tlRand">Random sample</button>
  <span id="tlMsg" class="note"></span>
</div>
<div class="act" id="tlPick" hidden><label>Colour by <select id="tlA"></select></label><label>compared with <select id="tlB"></select></label><span id="tlLegend" class="note"></span></div>
<div id="tlSummary"></div>
<div id="tlText" class="tltext" hidden></div>
<div id="tlTop"></div>
<h3>Last log lines</h3>
<pre class="log" id="log"></pre>
`;

let runs = [], data = {}, shown = new Set(), focus = null, cfgs = {};

const fmt = v => { const a = Math.abs(v); return a === 0 ? "0" : Number.isInteger(v) && a < 1e4 ? String(v) : a >= 1e9 ? (v / 1e9).toFixed(1) + "G" : a >= 1e6 ? (v / 1e6).toFixed(1) + "M" : a >= 1e4 ? (v / 1e3).toFixed(0) + "k" : a >= 100 ? v.toFixed(0) : a >= 1 ? v.toFixed(2) : a >= 0.01 ? v.toFixed(3) : v.toExponential(1); };
const dur = s => !isFinite(s) || s < 0 ? "" : s >= 86400 ? (s / 86400).toFixed(1) + " d" : s >= 3600 ? (s / 3600).toFixed(1) + " h" : s >= 60 ? Math.round(s / 60) + " min" : Math.round(s) + " s";
const color = n => PAL[[...shown].indexOf(n) % PAL.length] || PAL[0];

function ema(pts, a) {
  if (!a) return pts;
  let m = 0, k = 0; return pts.map(([x, y]) => (m = a * m + (1 - a) * y, k++, [x, m / (1 - a ** k)]));
}

// A resumed run restarts from its checkpoint: drop what the stopped process logged after that step.
function cleanResumed(d) {
  const out = [];
  for (const r of d) {
    if (r.kind === "event" && r.resume) for (let i = out.length - 1; i >= 0; i--) if (out[i].kind !== "event" && out[i].step > r.step) out.splice(i, 1);
    out.push(r);
  }
  return out;
}
const markTag = l => /data changed/.test(l) ? "new data" : /^resumed/.test(l) ? "resumed" : /^stopped/.test(l) ? "stopped" : "event";

function chart(id, series, o = {}) {
  const svg = $(id); if (!svg) return;
  const card = svg.closest(".card"), has = series.some(s => s.pts.some(p => isFinite(p[1])));
  if (card && o.hideEmpty) card.hidden = !has;
  const W = svg.clientWidth || 340, H = svg.clientHeight || 200, L = 46, R = 8, T = 8, B = 24;
  const lx = o.marks !== undefined && !!$("logx")?.checked;  // only step/token charts (they pass event marks)
  const okp = p => isFinite(p[1]) && (!o.logy || p[1] > 0) && (!lx || p[0] > 0);
  const all = series.flatMap(s => s.pts).filter(okp);
  if (!all.length) { svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" font-size="13" fill="currentColor" opacity=".6">No data yet</text>`; return; }
  const ty = v => o.logy ? Math.log10(v) : v;
  const tx = v => lx ? Math.log10(v) : v;
  let x0 = Math.min(...all.map(p => tx(p[0]))), x1 = Math.max(...all.map(p => tx(p[0])));
  let y0 = Math.min(...all.map(p => ty(p[1]))), y1 = Math.max(...all.map(p => ty(p[1])));
  if (o.zero && !o.logy) y0 = Math.min(0, y0);
  if (y1 === y0) { y1 += 1e-3 + Math.abs(y1) * 0.05; y0 -= 1e-3 + Math.abs(y0) * 0.05; }
  if (x1 === x0) x1 = x0 + 1;
  const pad = (y1 - y0) * 0.05; y0 -= o.zero ? 0 : pad; y1 += pad;
  const X = v => L + (W - L - R) * (tx(v) - x0) / (x1 - x0), Y = v => T + (H - T - B) * (1 - (ty(v) - y0) / (y1 - y0));
  let h = "";
  const dec = Math.max(0, Math.min(6, Math.ceil(-Math.log10((y1 - y0) / 4)) + 1));
  const small = Math.max(Math.abs(y0), Math.abs(y1)) < 0.01;
  const yl = v => o.logy ? fmt(v) : small ? (v === 0 ? "0" : v.toExponential(1)) : Math.abs(v) >= 1e4 ? fmt(v) : v.toFixed(dec);
  for (let i = 0; i <= 4; i++) {
    const yv = y0 + (y1 - y0) * i / 4, yy = T + (H - T - B) * (1 - i / 4), lab = o.logy ? 10 ** yv : yv;
    h += `<line x1="${L}" x2="${W - R}" y1="${yy}" y2="${yy}" stroke="currentColor" opacity=".1"/><text x="${L - 4}" y="${yy + 4}" font-size="11" text-anchor="end" fill="currentColor" opacity=".7">${yl(lab)}</text>`;
  }
  if (lx) {  // log x: ticks at 1, 2, 5 x powers of ten inside the range
    const ticks = [];
    for (let e = Math.floor(x0); e <= Math.ceil(x1); e++) for (const m of [1, 2, 5]) { const v = m * 10 ** e, t = Math.log10(v); if (t >= x0 - 1e-9 && t <= x1 + 1e-9) ticks.push(v); }
    const step = Math.max(1, Math.ceil(ticks.length / 6));
    ticks.filter((_, i) => i % step === 0).forEach(v => { const xx = X(v); h += `<line x1="${xx}" x2="${xx}" y1="${T}" y2="${H - B}" stroke="currentColor" opacity=".08"/><text x="${xx}" y="${H - 6}" font-size="11" text-anchor="middle" fill="currentColor" opacity=".7">${o.xfmt ? o.xfmt(v) : fmt(Math.round(v))}</text>`; });
  } else for (let i = 0; i <= 3; i++) { const xv = x0 + (x1 - x0) * i / 3; h += `<text x="${X(xv)}" y="${H - 6}" font-size="11" text-anchor="${i === 0 ? "start" : i === 3 ? "end" : "middle"}" fill="currentColor" opacity=".7">${o.xfmt ? o.xfmt(xv) : fmt(Math.round(xv))}</text>`; }
  for (const m of o.marks || []) {  // events (resume, data change): dashed vertical line + tag, full text on hover
    if (lx && m.x <= 0) continue;
    if (tx(m.x) < x0 || tx(m.x) > x1) continue;
    const xx = X(m.x).toFixed(1), tag = markTag(m.label);
    h += `<g><title>${esc(`step ${m.step}: ${m.label}`)}</title><line x1="${xx}" x2="${xx}" y1="${T}" y2="${H - B}" stroke="${m.color}" stroke-width="1.5" stroke-dasharray="5 3" opacity=".9"/>` +
      `<text x="${+xx + 3}" y="${T + 10}" font-size="10" font-weight="600" fill="${m.color}">${esc(tag)}</text><line x1="${xx}" x2="${xx}" y1="${T}" y2="${H - B}" stroke="transparent" stroke-width="10"/></g>`;
  }
  for (const s of series) {
    const p = s.pts.filter(okp);
    if (!p.length) continue;
    if (p.length === 1 || s.dots) h += p.map(q => `<circle cx="${X(q[0]).toFixed(1)}" cy="${Y(q[1]).toFixed(1)}" r="3" fill="${s.color}" opacity="${s.op ?? 1}"/>`).join("");
    if (p.length > 1) h += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.w ?? 2}"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""} opacity="${s.op ?? 1}" stroke-linejoin="round" points="${p.map(q => X(q[0]).toFixed(1) + "," + Y(q[1]).toFixed(1)).join(" ")}"/>`;
  }
  svg.innerHTML = h;
}

const xOf = (n, r) => $("xtok")?.checked ? r.step * tokPerStep(n) : r.step;
function tokPerStep(n) { const t = cfgs[n]?.train; return t ? t.batch_size * t.grad_accum * t.seq_len : 1; }
const xfmt = () => ($("xtok")?.checked ? v => fmt(v) + " tok" : v => fmt(Math.round(v)));

function draw() {
  const names = [...shown].filter(n => data[n]);
  $("legend").innerHTML = names.map(n => `<span><i style="background:${color(n)}"></i>${esc(n)}</span>`).join("");
  if (names.some(n => data[n].some(r => r.kind === "event" && r.label))) $("legend").innerHTML += `<span class="note">Dashed vertical lines: run resumed / data changed (hover for details)</span>`;
  const a = +$("smooth").value; $("smoothV").textContent = a.toFixed(2);
  const tr = n => data[n].filter(r => r.kind === "train"), ev = n => data[n].filter(r => r.kind === "eval");
  const line = (key, src = tr) => names.map(n => ({ color: color(n), pts: src(n).filter(r => r[key] != null).map(r => [xOf(n, r), r[key]]) }));
  const xf = xfmt();
  const marks = names.flatMap(n => data[n].filter(r => r.kind === "event" && r.label).map(r => ({ x: xOf(n, r), step: r.step, label: r.label, color: color(n) })));
  chart("c_loss", names.flatMap(n => { const p = tr(n).filter(r => r.loss != null).map(r => [xOf(n, r), r.loss]); return [{ color: color(n), pts: p, w: 1, op: .3 }, { color: color(n), pts: ema(p, a), w: 2.5 }]; }), { logy: $("logy").checked, xfmt: xf, marks });
  chart("c_eval", line("eval_loss", ev).map(s => ({ ...s, dots: true })), { logy: $("logy").checked, xfmt: xf, marks });
  chart("c_lr", line("lr"), { zero: true, xfmt: xf, marks });
  chart("c_gn", names.flatMap(n => { const p = tr(n).filter(r => r.grad_norm != null).map(r => [xOf(n, r), r.grad_norm]); return [{ color: color(n), pts: p, w: 1, op: .3 }, { color: color(n), pts: ema(p, a), w: 2 }]; }), { xfmt: xf, marks });
  chart("c_tps", line("tok_per_s"), { zero: true, xfmt: xf, marks });
  chart("c_mem", line("mem_gb"), { zero: true, xfmt: xf, hideEmpty: true, marks });
  chart("c_loops", line("n_loops").map(s => ({ ...s, dots: true, w: 1 })), { zero: true, xfmt: xf, hideEmpty: true, marks });
  // loss by position (latest eval of each run)
  chart("c_pos", names.map(n => { const e = ev(n).filter(r => r.loss_by_position).at(-1); const lb = e ? e.loss_by_position : []; return { color: color(n), dots: true, pts: lb.map((v, i) => [(i + 1) / lb.length, v]) }; }), { xfmt: v => Math.round(v * 100) + "%" });
  // block-token use (ablation metrics written by btm.evaluate.block_usage)
  const evl = (n, k, f = 1) => ev(n).filter(r => r[k] != null).map(r => [xOf(n, r), f * r[k]]);
  chart("c_bu", names.flatMap(n => [["bu_delta_no_blocks", ""], ["bu_delta_no_far_blocks", "6 4"], ["bu_delta_swapped_blocks", "2 3"]].map(([k, dash]) => ({ color: color(n), dash, dots: true, pts: evl(n, k) }))), { zero: true, xfmt: xf, hideEmpty: true, marks });
  chart("c_bupos", names.map(n => { const e = ev(n).filter(r => r.bu_delta_by_position).at(-1); const lb = e ? e.bu_delta_by_position : []; return { color: color(n), dots: true, pts: lb.map((v, i) => [(i + 1) / lb.length, v]) }; }), { zero: true, hideEmpty: true, xfmt: v => Math.round(v * 100) + "%" });
  chart("c_buatt", names.flatMap(n => [{ color: color(n), dots: true, pts: evl(n, "bu_attn_share", 100) }, { color: color(n), dash: "6 4", dots: true, pts: evl(n, "bu_attn_share_far", 100) }]), { zero: true, xfmt: xf, hideEmpty: true, marks });
  chart("c_bunh", names.flatMap(n => [{ color: color(n), dots: true, pts: evl(n, "nh_avg", 100) }, { color: color(n), dash: "6 4", dots: true, pts: evl(n, "nh_avg_no_blocks", 100) }]), { zero: true, xfmt: xf, hideEmpty: true, marks });
  chart("c_nlp", names.flatMap(n => [{ color: color(n), dots: true, pts: evl(n, "nh_lp_avg", 1) }, { color: color(n), dash: "6 4", dots: true, pts: evl(n, "nh_lp_avg_no_blocks", 1) }]), { xfmt: xf, hideEmpty: true, marks });
  // accuracy: answer_acc or mean needle accuracy
  chart("c_acc", names.map(n => ({ color: color(n), dots: true, pts: ev(n).map(r => { const nd = Object.keys(r).filter(k => /^needle_\d+_/.test(k)); const v = r.answer_acc ?? (nd.length ? nd.reduce((s, k) => s + r[k], 0) / nd.length : null); return [xOf(n, r), v == null ? NaN : 100 * v]; }) })), { zero: true, xfmt: xf, marks });
  drawFocus();
}

function drawFocus() {
  if (!focus || !data[focus]) { $("info").innerHTML = ""; $("needle").innerHTML = ""; return; }
  $("focusNote").textContent = `Details for ${focus}.`;
  const d = data[focus], c = cfgs[focus] || {}, m = c.model || {}, t = c.train || {};
  const start = d.find(r => r.kind === "start"), tr = d.filter(r => r.kind === "train"), last = tr.at(-1), ev = d.filter(r => r.kind === "eval").at(-1);
  const t0 = start?.time ?? d[0]?.time, tl = d.at(-1)?.time, step = last?.step ?? 0, max = t.max_steps || 1;
  const rate = tr.length > 1 ? (tr.at(-1).step - tr[0].step) / Math.max(1e-9, tr.at(-1).time - tr[0].time) : 0;
  const best = Math.min(...d.filter(r => r.eval_loss != null).map(r => r.eval_loss));
  const arch = m.attention === "block" ? `block · B=${m.block_size} · n=${m.window}${m.summary_tokens_per_block > 1 ? ` · ${m.summary_tokens_per_block}/block` : ""}` : m.attention === "sliding" ? `sliding · n=${m.window}` : "full attention";
  const items = [
    [start?.params ? fmt(start.params) : "", "parameters"],
    [arch, "attention"],
    [m.n_loops > 1 ? `${m.n_loops}× layers ${m.loop_start}–${m.loop_end - 1}` : "no", "looping"],
    [`${t.seq_len ?? ""} × ${t.batch_size ?? ""} × ${t.grad_accum ?? ""}`, "seq × batch × accum"],
    [`${step} / ${max}`, "step"],
    [last ? last.loss.toFixed(3) : "", "train loss"],
    [isFinite(best) ? best.toFixed(3) : "", "best eval loss"],
    [ev?.eval_ppl != null ? fmt(ev.eval_ppl) : "", "eval perplexity"],
    [t0 && tl ? dur(tl - t0) : "", "elapsed"],
    [rate > 0 && step < max ? dur((max - step) / rate) : "", "time left"],
    [start?.device ?? "", "device"],
    [last?.mem_gb != null ? last.mem_gb.toFixed(2) + " GB" : "", "GPU memory"],
  ];
  $("info").innerHTML = items.map(([a, b]) => `<div><b>${esc(a || "–")}</b><span>${esc(b)}</span></div>`).join("");
  const evs = d.filter(r => r.kind === "event" && r.label);
  if (evs.length) $("info").innerHTML += `<div style="grid-column:1/-1"><b>Events</b><span>${evs.map(r => esc(`step ${r.step}: ${r.label}`)).join("<br>")}</span></div>`;
  // needle heat table
  const nd = ev ? Object.keys(ev).filter(k => /^needle_\d+_/.test(k)) : [];
  if (nd.length) {
    const Ls = [...new Set(nd.map(k => +k.split("_")[1]))].sort((a, b) => a - b), Ds = [...new Set(nd.map(k => k.split("_")[2]))].sort();
    $("needle").innerHTML = `<h3>Needle in a haystack (latest eval)</h3><div class="scroll"><table class="heat"><thead><tr><th>Context</th>${Ds.map(x => `<th>depth ${esc(x)}</th>`).join("")}</tr></thead><tbody>` +
      Ls.map(L => `<tr><td>${L}</td>${Ds.map(D => { const v = ev[`needle_${L}_${D}`]; const dg = ev[`needle_digit_${L}_${D}`], lp = ev[`needle_lp_${L}_${D}`]; const extra = lp == null ? "" : `<br><small title="digits right · mean log-prob per digit">${Math.round(100 * dg)}% · ${lp.toFixed(2)}</small>`; return v == null ? "<td></td>" : `<td style="background:color-mix(in srgb,var(--co) ${Math.round(v * 70)}%,transparent);color:${v > .6 ? "#fff" : "inherit"}">${Math.round(v * 100)}%${extra}</td>`; }).join("")}</tr>`).join("") + `</tbody></table></div>`;
  } else $("needle").innerHTML = "";
}

async function api(path, opts) { const r = await fetch(path, opts); if (!r.ok) throw new Error(await r.text()); return r.json(); }

async function refresh() {
  try { runs = await api("api/runs"); } catch (e) { return; }
  await Promise.all(runs.map(async r => {
    try { data[r.name] = cleanResumed(await api("api/runs/" + encodeURIComponent(r.name) + "/metrics")); } catch (e) { data[r.name] = data[r.name] || []; }
    if (!cfgs[r.name] || r.status === "running") { try { cfgs[r.name] = await api("api/runs/" + encodeURIComponent(r.name) + "/config"); } catch (e) {} }
  }));
  if (!shown.size) runs.slice(0, 4).forEach(r => shown.add(r.name));
  if (!focus && runs.length) focus = runs[0].name;
  $("runRows").innerHTML = runs.map(r => {
    const d = data[r.name] || [], tr = d.filter(x => x.kind === "train"), last = tr.at(-1), ev = d.filter(x => x.kind === "eval").at(-1);
    const max = cfgs[r.name]?.train?.max_steps || 1, step = last?.step || 0;
    const rate = tr.length > 1 ? (tr.at(-1).step - tr[0].step) / Math.max(1e-9, tr.at(-1).time - tr[0].time) : 0;
    const btn = r.status === "running" ? `<button type="button" data-stop="${esc(r.name)}">Stop</button>` : `<button type="button" data-load="${esc(r.name)}">Load config</button>` + (r.status !== "done" ? ` <button type="button" data-resume="${esc(r.name)}" title="Continue from its last checkpoint">Resume</button>` : "");
    return `<tr class="${r.name === focus ? "focus" : ""}"><td><input type="checkbox" data-run="${esc(r.name)}" ${shown.has(r.name) ? "checked" : ""} aria-label="Show ${esc(r.name)}"></td>
      <td><a href="#runs" data-focus="${esc(r.name)}" style="color:${shown.has(r.name) ? color(r.name) : "inherit"};font-weight:600">${esc(r.name)}</a></td><td>${esc(r.status)}</td>
      <td><div class="bar" title="${step} / ${max}"><div style="width:${Math.min(100, 100 * step / max)}%"></div></div></td>
      <td>${last ? esc(last.loss.toFixed(3)) : ""}</td><td>${ev?.eval_loss != null ? esc(ev.eval_loss.toFixed(3)) : ""}</td>
      <td>${last?.tok_per_s ? esc(fmt(last.tok_per_s)) : ""}</td><td>${r.status === "running" && rate > 0 ? esc(dur((max - step) / rate)) : ""}</td><td>${btn}</td></tr>`;
  }).join("");
  if (focus) { try { const l = await api("api/runs/" + encodeURIComponent(focus) + "/log"); $("log").textContent = l.tail || "(empty)"; } catch (e) { $("log").textContent = ""; } }
  draw();
}

function init() {
  const st = document.createElement("style"); st.textContent = CSS; document.head.appendChild(st);
  $("runsOn").innerHTML = HTML; $("runsOff").hidden = true; $("runsOn").hidden = false;
  tlInit();
  $("runRows").addEventListener("change", e => { const n = e.target.dataset.run; if (!n) return; e.target.checked ? shown.add(n) : shown.delete(n); refresh(); });
  $("runRows").addEventListener("click", async e => {
    const s = e.target.dataset.stop, l = e.target.dataset.load, f = e.target.dataset.focus, rs = e.target.dataset.resume;
    if (rs) { try { await api("api/runs/" + encodeURIComponent(rs) + "/resume", { method: "POST" }); } catch (er) { $("launchMsg").textContent = String(er.message).slice(0, 200); } refresh(); }
    if (f) { e.preventDefault(); focus = f; refresh(); }
    if (s) {
      const r = await api("api/runs/" + encodeURIComponent(s) + "/stop", { method: "POST" }).catch(() => null);
      $("launchMsg").textContent = r?.forced ? `${s} stopped immediately.` : `${s} will save a checkpoint and stop after its current step. Click Stop again to stop at once.`;
      refresh();
    }
    if (l && window.BTM) { try { window.BTM.setCfg(await api("api/runs/" + encodeURIComponent(l) + "/config")); } catch (er) {} }
  });
  ["smooth", "logy", "xtok", "logx"].forEach(id => $(id).addEventListener("input", draw));
  $("launch").addEventListener("click", async () => {
    const name = $("runName").value.trim();
    if (!/^[A-Za-z0-9_.-]+$/.test(name)) { $("launchMsg").textContent = "Use letters, digits, dot, dash or underscore."; return; }
    const cfg = window.BTM?.cfg; if (!cfg) return;
    const errs = window.BTM.validate(cfg); if (errs.length) { $("launchMsg").textContent = "Fix the checks first."; return; }
    $("launch").disabled = true;
    try { await api("api/launch", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name, config: cfg, runner: $("runWsl").checked ? "wsl" : "local" }) }); $("launchMsg").textContent = "Started."; shown.add(name); focus = name; refresh(); }
    catch (e) { $("launchMsg").textContent = String(e.message).slice(0, 200); }
    $("launch").disabled = false;
  });
  const ro = new ResizeObserver(draw); ro.observe($("runsOn"));
  refresh(); setInterval(refresh, 5000);
}

(async () => {
  if (!local) return;
  try { const p = await api("api/ping"); if (p.ok) init(); } catch (e) {}
})();


// ---- token loss viewer ----------------------------------------------------------------------
let tl = null;
const tlShow = t => esc(t).replace(/\n/g, "↵\n");
const tlMean = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : NaN;
async function tlLoad() {
  const runsSel = [...shown].filter(n => data[n]).slice(0, 6);
  if (!runsSel.length) { $("tlMsg").textContent = "Tick at least one run in the table above."; return; }
  $("tlMsg").textContent = `Computing ${runsSel.length} run(s) on the CPU… (cached afterwards)`; $("tlLoad").disabled = true;
  try {
    tl = await api("api/tokenloss", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ runs: runsSel, sample: +$("tlSample").value || 0, split: $("tlSplit").value, tokens: +$("tlTokens").value, ablate: $("tlAblate").checked }) });
    const ok = tl.series.filter(x => x.loss);
    const errs = tl.series.filter(x => x.error).map(x => `${x.name}: ${x.error}`);
    $("tlMsg").textContent = errs.join(" · ") || `Text from ${tl.data_from}'s ${tl.split === "train" ? "training" : "held-out"} data.`;
    $("tlA").innerHTML = ok.map((x, i) => `<option value="${i}">${esc(x.name)}</option>`).join("");
    $("tlB").innerHTML = `<option value="">nothing (show loss)</option>` + ok.map((x, i) => `<option value="${i}">${esc(x.name)}</option>`).join("");
    if (ok.length > 1) $("tlB").value = "1";
    $("tlPick").hidden = !ok.length;
    tlDraw();
  } catch (e) { $("tlMsg").textContent = String(e.message).slice(0, 300); }
  $("tlLoad").disabled = false;
}
function tlDraw() {
  if (!tl) return;
  const ok = tl.series.filter(x => x.loss), T = tl.tokens;
  if (!ok.length) { $("tlText").hidden = true; $("tlSummary").innerHTML = ""; $("tlTop").innerHTML = ""; return; }
  const A = ok[+$("tlA").value || 0], B = $("tlB").value === "" ? null : ok[+$("tlB").value];
  const n = A.loss.length, half = Math.floor(n / 2);
  $("tlSummary").innerHTML = `<div class="scroll"><table><thead><tr><th>Run</th><th>Step</th><th>Mean loss</th><th>First half</th><th>Second half</th></tr></thead><tbody>` +
    ok.map(x => `<tr><td>${esc(x.name)}</td><td>${x.step ?? ""}</td><td>${tlMean(x.loss).toFixed(3)}</td><td>${tlMean(x.loss.slice(0, half)).toFixed(3)}</td><td>${tlMean(x.loss.slice(half)).toFixed(3)}</td></tr>`).join("") + `</tbody></table></div>`;
  $("tlLegend").textContent = B && B !== A
    ? `Blue: ${A.name} has the lower loss. Red: ${B.name} has the lower loss. Stronger colour = bigger difference (full at 3 nats).`
    : `Red = high loss for ${A.name} (full at 8 nats). The first token has no loss.`;
  const col = i => {
    if (i === 0) return "";
    const a = A.loss[i - 1];
    if (B && B !== A) { const d = a - B.loss[i - 1], v = Math.min(1, Math.abs(d) / 3) * .8; return d < 0 ? `rgba(37,99,235,${v.toFixed(2)})` : `rgba(220,38,38,${v.toFixed(2)})`; }
    return `rgba(220,38,38,${(Math.min(1, a / 8) * .8).toFixed(2)})`;
  };
  const tip = i => i === 0 ? "first token" : `#${i} ${JSON.stringify(T[i])}\n` + ok.map(x => `${x.name}: loss ${x.loss[i - 1].toFixed(2)}, predicted ${JSON.stringify(x.pred[i - 1])}`).join("\n");
  $("tlText").innerHTML = T.map((t, i) => `<span id="tl_${i}" style="background:${col(i)}" title="${esc(tip(i))}">${tlShow(t)}</span>`).join("");
  $("tlText").hidden = false;
  // biggest differences (or highest losses), with a little context
  const idx = [...Array(n).keys()].map(i => i + 1);
  const ctx = i => `${tlShow(T.slice(Math.max(1, i - 6), i).join("")).slice(-40)}<b>${tlShow(T[i])}</b>`;
  const list = (title, rows, val) => `<div><h3>${esc(title)}</h3><table><tbody>${rows.map(i => `<tr data-tl="${i}"><td>${ctx(i)}</td><td style="text-align:right">${val(i)}</td></tr>`).join("")}</tbody></table></div>`;
  if (B && B !== A) {
    const d = i => A.loss[i - 1] - B.loss[i - 1], by = [...idx].sort((x, y) => d(x) - d(y));
    $("tlTop").innerHTML = `<div class="tltop">` + list(`Where ${A.name} is much better`, by.slice(0, 12), i => d(i).toFixed(2)) + list(`Where ${B.name} is much better`, by.slice(-12).reverse(), i => "+" + d(i).toFixed(2)) + `</div>`;
  } else {
    const by = [...idx].sort((x, y) => A.loss[y - 1] - A.loss[x - 1]);
    $("tlTop").innerHTML = `<div class="tltop">` + list(`Hardest tokens for ${A.name}`, by.slice(0, 12), i => A.loss[i - 1].toFixed(2)) + `</div>`;
  }
}
function tlInit() {
  $("tlLoad").addEventListener("click", tlLoad);
  $("tlRand").addEventListener("click", () => { $("tlSample").value = Math.floor(Math.random() * 10000); tlLoad(); });
  ["tlA", "tlB"].forEach(id => $(id).addEventListener("change", tlDraw));
  $("tlTop").addEventListener("click", e => {
    const tr = e.target.closest("tr[data-tl]"); if (!tr) return;
    const sp = $("tl_" + tr.dataset.tl); if (!sp) return;
    document.querySelectorAll("#tlText .hl").forEach(x => x.classList.remove("hl"));
    sp.classList.add("hl"); sp.scrollIntoView({ block: "center", behavior: "smooth" });
  });
}
}
