const $ = id => document.getElementById(id);
let DATA = null, decisions = {}, active = null, strategy = 2;

const EX = {
  btnEx1: "The wether is nice today. I do not know wether it will rain. Ther is a bote on the river and I met ther friends.",
  btnEx2: "Priya works at Infosys in Hyderabad and uses TensorFlow. The patient recieved paracetamol for the inflamation."
};
Object.keys(EX).forEach(k => $(k).onclick = () => { $("inp").value = EX[k]; check(); });

async function check() {
  $("status").textContent = "checking…";
  const r = await fetch("/api/check", {method: "POST", headers: {"Content-Type": "application/json"},
                                       body: JSON.stringify({text: $("inp").value})});
  DATA = await r.json();
  decisions = {};
  DATA.issues.forEach(i => decisions[i.id] = i.recommended);   // default = system recommendation (original if uncertain)
  active = null; $("panel").hidden = true; $("finalMsg").textContent = "";
  $("status").textContent = DATA.issues.length + " issue(s) found";
  render();
}

function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }

function render() {
  const o = $("orig"), c = $("corr"); o.textContent = ""; c.textContent = "";
  let pos = 0; const t = DATA.original;
  DATA.issues.forEach(i => {
    o.append(t.slice(pos, i.start)); c.append(t.slice(pos, i.start));
    const cls = "err " + (i.kind === "real-word" ? "real " : "") + (i.status === "uncertain" ? "unc " : "")
                + (decisions[i.id].toLowerCase() !== i.original.toLowerCase() ? "fixed " : "") + (active === i.id ? "active" : "");
    const a = el("span", cls, i.original); a.onclick = () => openPanel(i.id); o.append(a);
    const b = el("span", cls, decisions[i.id]); b.onclick = () => openPanel(i.id); c.append(b);
    pos = i.end;
  });
  o.append(t.slice(pos)); c.append(t.slice(pos));
}

function openPanel(id) {
  active = id; const i = DATA.issues.find(x => x.id === id);
  $("panel").hidden = false; $("pWord").textContent = i.original;
  $("pKind").textContent = i.kind; $("pStatus").textContent = i.status === "auto_correct" ? "recommended correction" : "uncertain – original kept";
  $("pConf").textContent = i.confidence; $("pConf").className = "pill " + i.confidence;
  const tb = $("cands"); tb.textContent = "";
  i.candidates.forEach((c, n) => {
    const tr = el("tr", c.is_original ? "orig" : (n === 0 ? "top" : ""));
    tr.append(el("td", "", c.is_original ? c.word + " (keep original)" : c.word));
    tr.append(el("td", "mut", c.edit_desc.join("; ") || "–"));
    [c.lexical, c.contextual, c.prior].forEach(v => tr.append(el("td", "", v.toFixed(2))));
    const f = el("td"); if (c.final !== null) { f.append(el("span", "", c.final.toFixed(3) + " "));
       const bar = el("div", "bar"); const b = document.createElement("b"); b.style.width = (c.final * 100) + "%"; bar.append(b); f.append(bar); }
    else f.textContent = "–"; tr.append(f);
    const act = el("td");
    if (!c.is_original) { const btn = el("button", decisions[id].toLowerCase() === c.word.toLowerCase() ? "sel" : "", "use");
      btn.onclick = () => { decisions[id] = matchCase(i.original, c.word); fb("select", i, c.word); render(); openPanel(id); }; act.append(btn); }
    tr.append(act); tb.append(tr);
  });
  showExpl(i); render();
}
function matchCase(src, w) { return src[0] === src[0].toUpperCase() && src[0] !== src[0].toLowerCase() ? w[0].toUpperCase() + w.slice(1) : w; }
function showExpl(i) { $("expl").textContent = strategy === 1 ? i.explanations.lexical : i.explanations.contextual;
  $("s1").className = strategy === 1 ? "sel" : ""; $("s2").className = strategy === 2 ? "sel" : ""; }
$("s1").onclick = () => { strategy = 1; showExpl(DATA.issues.find(x => x.id === active)); };
$("s2").onclick = () => { strategy = 2; showExpl(DATA.issues.find(x => x.id === active)); };
$("keepOrig").onclick = () => { const i = DATA.issues.find(x => x.id === active); decisions[active] = i.original; fb("reject", i, null); render(); openPanel(active); };
function fb(action, i, chosen, extra) {
  fetch("/api/feedback", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({action, original: i.original, recommended: i.recommended, chosen, kind: i.kind, status: i.status,
                          context: DATA.original.slice(Math.max(0, i.start - 30), i.end + 30), strategy, ...extra})});
}
$("fbUp").onclick = () => { fb("explanation_rating", DATA.issues.find(x => x.id === active), null, {helpful: true}); $("fbMsg").textContent = "thanks!"; };
$("fbDown").onclick = () => { fb("explanation_rating", DATA.issues.find(x => x.id === active), null, {helpful: false}); $("fbMsg").textContent = "thanks – logged as inaccurate"; };
$("btnAll").onclick = () => { DATA.issues.forEach(i => decisions[i.id] = matchCase(i.original, i.candidates.find(c => !c.is_original)?.word || i.original)); render(); };
$("btnNone").onclick = () => { DATA.issues.forEach(i => decisions[i.id] = i.original); render(); };
$("btnFinal").onclick = async () => {
  const r = await fetch("/api/finalize", {method: "POST", headers: {"Content-Type": "application/json"},
                         body: JSON.stringify({text: DATA.original, choices: decisions})});
  const j = await r.json(); $("finalMsg").textContent = "Final text sent to the terminal: " + j.corrected;
};
$("btnCheck").onclick = check;
