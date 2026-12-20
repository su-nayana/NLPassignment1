"""
Flask backend for the Intelligent Explainable Spell Checker.

    python app.py            ->  http://127.0.0.1:5000

Endpoints
  GET  /                 single-page web interface (static/index.html)
  POST /api/check        {text}                      -> issues, candidates + scores, explanations (strategy 1 & 2)
  POST /api/finalize     {text, choices:{id:word}}   -> final corrected text (original/corrected also printed to TERMINAL)
  POST /api/feedback     {...}                       -> appended to data/feedback.jsonl (user feedback loop, Task B)
"""
import json
import os
import time

from flask import Flask, jsonify, request, send_from_directory

from smartspell.checker import IntelligentSpellChecker
from smartspell.explain import Explainer, confidence_label
from smartspell.lexical import describe_op

ROOT = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(ROOT, "static"), static_url_path="/static")
checker = IntelligentSpellChecker()
explainer = Explainer(checker)
FEEDBACK = os.path.join(ROOT, "data", "feedback.jsonl")


def serialise(issue):
    cands = []
    for r in issue["candidates"]:
        cands.append({"word": r["word"], "source": r["source"], "is_original": r["source"] == "original",
                      "lexical": r["lex"], "contextual": r["ctx"], "prior": r["prior"], "final": r["final"],
                      "edit_count": r["edit_count"], "edit_desc": [describe_op(o) for o in r["edit_ops"]],
                      "S": {"lex": r["S_lex"], "ctx": r["S_ctx"], "prior": r["S_prior"], "total": r["S"]}})
    return {"id": issue["id"], "start": issue["start"], "end": issue["end"], "original": issue["original"],
            "kind": issue["kind"], "status": issue["status"], "recommended": issue["recommended"],
            "confidence": confidence_label(issue), "margin": issue.get("margin"),
            "uncertainty_reasons": issue["uncertainty_reasons"], "candidates": cands,
            "explanations": {"lexical": explainer.explain(issue, 1)["text"],
                             "contextual": explainer.explain(issue, 2)["text"]}}


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.post("/api/check")
def api_check():
    text = (request.get_json(force=True) or {}).get("text", "")[:20000]
    t0 = time.time()
    res = checker.check(text)
    issues = [serialise(i) for i in res["issues"]]
    print("\n" + "=" * 70)
    print("[CHECK] original :", text)
    print("[CHECK] suggested:", res["corrected"], f"  ({len(issues)} issue(s), {time.time()-t0:.2f}s)")
    for i in issues:
        top = i["candidates"][0] if i["candidates"] else None
        print(f"   - {i['original']!r:14} {i['kind']:9} {i['status']:12} -> {i['recommended']!r}"
              + (f"   top={top['word']!r} final={top['final']}" if top else ""))
    return jsonify({"original": text, "corrected": res["corrected"], "issues": issues})


@app.post("/api/finalize")
def api_finalize():
    data = request.get_json(force=True)
    text = data.get("text", "")
    choices = {int(k): v for k, v in (data.get("choices") or {}).items()}
    res = checker.check(text)
    corrected = checker.apply(text, res["issues"], choices)
    print("\n" + "#" * 70)
    print("[FINAL] original :", text)
    print("[FINAL] corrected:", corrected)
    print("#" * 70)
    return jsonify({"original": text, "corrected": corrected})


@app.post("/api/feedback")
def api_feedback():
    d = request.get_json(force=True)
    d["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(FEEDBACK, "a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print("[FEEDBACK]", d)
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
