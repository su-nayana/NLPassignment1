"""Creates report figures: python experiments/make_figures.py  (needs graphviz `dot` and matplotlib)"""
import json, os, subprocess
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "report", "figures"); RES = os.path.join(ROOT, "results")

# ---------- 1. proposed explainable architecture (workflow diagram)
DOT = r'''
digraph G { rankdir=TB; nodesep=0.35; ranksep=0.42; fontname="Helvetica"; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, fillcolor="#eef2ff", color="#6272a4"]; edge [fontname="Helvetica", fontsize=9, color="#555555"];
 input [label="User text", shape=oval, fillcolor="#ffffff"];
 pre [label="1. Text preprocessing\ntokenise · sentence split · token classes\n(abbrev / camelCase / domain / proper noun / inflection)"];
 det [label="2. Error detection\nnon-word: vocabulary + morphology\nreal-word: n-gram / LM context gain"];
 cand [label="3. Candidate generation\nDamerau edits (ins/del/sub/trans)\nphonetic · homophones · confusion sets"];
 rank [label="4. Contextual ranking (log-linear)\nS = a·lexical + b·log P(window) + c·prior\n+ (proposed) contextual LM / embeddings, POS"];
 unc [label="5. Uncertainty assessment\nposterior · margin · evidence support\ncalibrated confidence + abstain rule", fillcolor="#fff4e5", color="#b54708"];
 expl [label="6. Explanation generation (evidence-bound)\nclaims are extracted from the SAME score record\n(edit script, n-gram counts, factor contributions,\ncounterfactual, uncertainty reasons)", fillcolor="#e8f7ee", color="#067647"];
 ver [label="6b. Faithfulness verifier (proposed)\nre-derive every claim · ablation re-rank ·\nblock or down-grade unverifiable explanations", fillcolor="#e8f7ee", color="#067647"];
 ui [label="7. User interface\nhighlight · candidates + scores · explanation\naccept / reject / choose alternative", fillcolor="#ffffff"];
 fb [label="8. User feedback store\nrejections · explanation ratings · domain terms", fillcolor="#fde8ef", color="#c11574"];
 learn [label="9. Offline improvement loop\nupdate domain lexicon · confusion sets · re-tune weights\nre-calibrate confidence · adapt LM", fillcolor="#fde8ef", color="#c11574"];
 input -> pre -> det; det -> cand [label="flagged word"]; det -> ui [label="not flagged", style=dashed];
 cand -> rank -> unc -> expl -> ver -> ui;
 unc -> ui [label="auto-correct | keep original + suggestions", style=dashed];
 ui -> fb [label="decisions"]; fb -> learn; learn -> det [style=dotted, label="lexicon / thresholds"]; learn -> rank [style=dotted, label="weights"]; learn -> expl [style=dotted, label="templates / wording"];
}'''
open(os.path.join(FIG, "architecture.dot"), "w").write(DOT)
subprocess.run(["dot", "-Tpng", "-Gdpi=160", os.path.join(FIG, "architecture.dot"), "-o", os.path.join(FIG, "architecture.png")], check=True)

# ---------- 2. current pipeline diagram (as implemented)
DOT2 = r'''
digraph G { rankdir=LR; nodesep=0.3; ranksep=0.35; node [shape=box, style="rounded,filled", fillcolor="#eef2ff", color="#6272a4", fontname="Helvetica", fontsize=10]; edge [color="#555555"];
 a [label="Browser\nHTML+JS"]; b [label="Flask API\n/api/check\n/api/finalize\n/api/feedback"]; c [label="IntelligentSpellChecker\n(detect → candidates → rank → decide)"]; d [label="Resources\nvocab · trigram LM\nCMU · domain lexicon"]; e [label="Explainer\n(strategy 1 / 2)"];
 a -> b [label=" JSON"]; b -> c; c -> d [dir=both]; c -> e; e -> b; b -> a [label=" issues, scores,\nexplanations"]; }'''
open(os.path.join(FIG, "system.dot"), "w").write(DOT2)
subprocess.run(["dot", "-Tpng", "-Gdpi=160", os.path.join(FIG, "system.dot"), "-o", os.path.join(FIG, "system.png")], check=True)

# ---------- 3. performance chart
A = json.load(open(os.path.join(RES, "taskA_results.json")))["systems"]
names = list(A)
labels = ["Dictionary +\nedit distance", "pyspellchecker", "Proposed"]
metrics = [("f1", "Detection F1"), ("correction_accuracy", "Correction accuracy"), ("false_correction_rate", "False-correction rate")]
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
for a_, (m, t) in zip(ax, metrics):
    vals = [A[n]["ALL"][m] for n in names]
    bars = a_.bar(labels, vals, color=["#9aa5b1", "#9aa5b1", "#1d4ed8"])
    a_.set_title(t, fontsize=10); a_.set_ylim(0, max(1.0 if m != "false_correction_rate" else 0.03, max(vals) * 1.2))
    for b_, v in zip(bars, vals):
        a_.text(b_.get_x() + b_.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    a_.tick_params(axis="x", labelsize=7)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "taskA_comparison.png"), dpi=170); plt.close()

# ---------- 4. explanation strategy chart
S = json.load(open(os.path.join(RES, "taskB_strategy_comparison.json")))["Pooled Task A + B (76 sentences)"]
keys = [("faithfulness_primary_factor_%", "Faithfulness\n(primary factor)"), ("faithfulness_ablation_flip_%", "Faithfulness\n(ablation flips)"),
        ("contextual_relevance_%", "Contextual\nrelevance"), ("TIES_discriminates_%", "Separates\nlexical ties"), ("consistency_with_decision_%", "Consistency")]
import numpy as np
x = np.arange(len(keys)); w = 0.38
fig, ax = plt.subplots(figsize=(8.5, 3.4))
b1 = ax.bar(x - w / 2, [S["strategy1"][k] for k, _ in keys], w, label="Strategy 1: lexical", color="#9aa5b1")
b2 = ax.bar(x + w / 2, [S["strategy2"][k] for k, _ in keys], w, label="Strategy 2: lexical + contextual", color="#067647")
for bars in (b1, b2):
    for b_ in bars:
        ax.text(b_.get_x() + b_.get_width() / 2, b_.get_height() + 1, f"{b_.get_height():.0f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in keys], fontsize=8); ax.set_ylim(0, 115); ax.set_ylabel("% of explained decisions"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "taskB_strategies.png"), dpi=170); plt.close()
print("figures written to", FIG)
