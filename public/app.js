const $ = (s) => document.querySelector(s);
const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
$("#ex").addEventListener("click", (e) => { if (e.target.tagName === "A") { e.preventDefault(); $("#q").value = e.target.textContent; $("#f").requestSubmit(); } });
$("#f").addEventListener("submit", async (e) => {
  e.preventDefault(); const go = $("#go"); go.disabled = true; go.textContent = "…";
  const headers = { "Content-Type": "application/json" }; if ($("#key").value) headers["X-API-Key"] = $("#key").value;
  try {
    const r = await fetch("/api/search", { method: "POST", headers, body: JSON.stringify({ query: $("#q").value, k: 5, llm: $("#llm").checked, live: $("#live").checked }) });
    const d = await r.json(); if (!r.ok) throw new Error(d.error || r.status); render(d);
  } catch (err) { $("#out").hidden = false; $("#decision").innerHTML = `<span class="pill abst">error</span> ${esc(err.message)}`; $("#answer").innerHTML = ""; $("#results").innerHTML = ""; }
  go.disabled = false; go.textContent = "Search";
});
function render(d) {
  $("#out").hidden = false; const dec = d.decision, qv = dec.q_values, best = Math.max(...Object.values(qv)), lo = Math.min(...Object.values(qv));
  const bars = Object.entries(qv).map(([t, v]) => `<div class="q ${t === dec.tool ? "best" : ""}"><span>${t}</span><div class="bar"><i style="width:${Math.max(3, ((v - lo) / (best - lo + 1e-9)) * 100)}%"></i></div><span>${v.toFixed(2)}</span></div>`).join("");
  const pii = Object.keys(d.pii_redacted).length ? `<p class="note">Personal data detected and redacted before processing: ${esc(Object.entries(d.pii_redacted).map(([k, v]) => k + "×" + v).join(", "))}</p>` : "";
  const tr = d.translated_query ? `<p class="note">German query translated for retrieval: “${esc(d.translated_query)}”</p>` : "";
  $("#decision").innerHTML = `<span class="pill ${dec.abstained ? "abst" : "ok"}">${dec.abstained ? "ABSTAINED" : "tool: " + dec.tool}</span><span class="pill">${dec.latency_ms} ms</span><span class="pill">request ${esc(d.request_id)}</span><span class="pill">model ${esc(d.model)}</span>
    <p style="margin:.6em 0 .3em;color:var(--mut);font-size:13px">Learned Q-values for this query state (higher = policy expects better retrieval):</p>${bars}${pii}${tr}`;
  $("#answer").innerHTML = `<h2>Answer <span class="pill">${esc(d.answer_source)}</span></h2><p>${esc(d.answer || "")}</p>${d.llm_rejected ? `<p class="note">LLM answer rejected by groundedness gate (${esc(d.llm_rejected)}); extractive answer shown.</p>` : ""}`;
  const live = (d.live || []).map((l) => `<div class="r"><h3>live · ${esc(l.host)}</h3><p>${esc(l.text.slice(0, 280))}…</p><a href="${esc(l.url)}" rel="noopener noreferrer">${esc(l.url)}</a></div>`).join("");
  $("#results").innerHTML = `<div class="card">${(d.results || []).map((r) => `<div class="r"><h3>[${r.rank}] ${esc(r.title.split(" > ").slice(-2).join(" › ").replace(/\[\[.*?\]\]/g, ""))}</h3><p>${esc(r.text.slice(0, 320))}…</p><a href="${esc(r.url)}" rel="noopener noreferrer">${esc(r.url)}</a> <span class="lic">· ${esc(r.repo)} · ${esc(r.license)}</span></div>`).join("") || "<p>No passages returned.</p>"}${live}</div>`;
}
(async () => {
  try {
    const m = await (await fetch("/api/model")).json(), h = m.heldout_results; if (!h) { $("#modelbody").textContent = "no results file"; return; }
    const f = (x) => x.toFixed(3), row = (n, l) => { const p = h[n].metrics.POLICY, b = h[n].metrics.BM25; return `<tr><td>${l}</td><td>${h[n].n}</td><td>${f(p.R1[0])}</td><td>${f(p.R10[0])}</td><td>${f(p.nDCG[0])} <small>[${f(p.nDCG[1])}–${f(p.nDCG[2])}]</small></td><td>${f(b.nDCG[0])}</td></tr>`; };
    $("#modelbody").innerHTML = `<p style="color:var(--mut);font-size:13px">Held-out TEST documents (never used for training or tuning). Policy = what this service runs.</p><table><tr><th>Query set</th><th>n</th><th>R@1</th><th>R@10</th><th>nDCG@10 [95% CI]</th><th>BM25 only</th></tr>${row("test_heading", "headings→section")}${row("test_question", "questions")}${row("author_82", "natural questions (author-written)")}${row("test_keyword", "keyword queries (easy)")}</table>
     <p style="color:var(--mut);font-size:13px">Out-of-domain abstention: far ${(h.ood.far.abstain_rate * 100).toFixed(0)}%, near ${(h.ood.near.abstain_rate * 100).toFixed(0)}% · false-abstain on in-domain ≈ ${(h.test_question.abstain_rate * 100).toFixed(1)}%. Full details in the README.</p>`;
  } catch (e) { $("#modelbody").textContent = "unavailable"; }
})();
