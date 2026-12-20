"""
Task B experiments:  python experiments/run_taskB.py

 1. Run the Task-A application on the Task-B dataset (28 sentences, 7 categories) and record, for every flagged word:
    original + context, candidates, lexical / contextual / final scores, recommendation, expected/acceptable corrections.
 2. Generate Strategy-1 (lexical) and Strategy-2 (lexical + contextual) explanations from the ACTUAL decision records and
    evaluate them with four criteria (faithfulness, contextual relevance, linguistic correctness, consistency).
 3. Contextual perturbation experiment (8 sentence pairs, same target word, different context).
 4. Mine failure cases (wrong-but-convincing, unfaithful explanation, recommendation without sufficient evidence).
Outputs in results/: taskB_records.csv, taskB_explanations.json, taskB_strategy_comparison.json/.md, taskB_perturbation.json/.md,
                     taskB_failures.json, taskB_metrics.json
"""
import csv, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "experiments"))
from smartspell.checker import IntelligentSpellChecker
from smartspell.baseline import EditDistanceBaseline
from smartspell.explain import Explainer, confidence_label, FACTORS
from smartspell.lexical import apply_ops, edit_ops
from smartspell.resources import load_resources
from metrics import load, evaluate

RES = os.path.join(ROOT, "results")
TIE = 0.05   # |lex(top1) - lex(top2)| <= TIE  => "similar lexical similarity"


def fmt_c(r):
    return f"{r['word']}:{r['lex']:.2f}/{r['ctx']:.2f}/{r['final']:.2f}" if r["final"] is not None else f"{r['word']}:{r['lex']:.2f}/{r['ctx']:.2f}/-"


# ------------------------------------------------------------------ verification of explanation claims
def verify(chk, issue, expl, sentence):
    cl, text = expl["claims"], expl["text"]
    words = {t["text"].lower() for t in chk.tokenize(sentence)}
    res = {}
    # linguistic correctness: edit script really turns the original into the candidate; phonetic claim re-derived
    edit_ok = phon_ok = True
    for e in cl["edit_claims"]:
        edit_ok &= apply_ops(e["from"], e["ops"]) == e["to"] and len(e["ops"]) == edit_ops(e["from"], e["to"])[1].__len__()
        sim, kind = chk.phon.similarity(e["from"], e["to"])
        phon_ok &= (kind == e["phon_kind"]) and abs(sim - e["phon_sim"]) < 1e-3
    res["linguistic_correct"] = bool(edit_ok and phon_ok)
    # claim verification: every quoted corpus count equals the independently recomputed count
    count_ok = True
    for c in cl["count_claims"]:
        ng = tuple(c["ngram"])
        true = chk.lm.count_uni(ng[0]) if len(ng) == 1 else chk.lm.count_bi(*ng) if len(ng) == 2 else chk.lm.count_tri(*ng)
        count_ok &= (true == c["count"]) and (str(c["count"]) in text)
    res["claims_verified"] = bool(count_ok)
    # contextual relevance: cites real neighbouring words of the sentence together with corpus evidence
    nb = cl["neighbor_words_cited"]
    res["contextual_relevance"] = bool(nb and cl["count_claims"] and all(w in words for w in nb) and any(w in text for w in nb))
    # faithfulness (necessity): the factor the explanation names as primary must be the one that really decides
    alts = [r for r in issue["candidates"] if r["source"] != "original"]
    if len(alts) >= 2:
        contrib = {f: alts[0]["S_" + f] - alts[1]["S_" + f] for f in FACTORS}
        decisive = max(contrib, key=contrib.get)
        cited = cl["primary_factor"]
        res["faithful_primary"] = cited == decisive
        # ablation: remove the cited factor and re-rank with the real model; the decision should be affected
        flipped = chk.rerank_without(issue, cited)[0][1] != alts[0]["word"]
        res["ablation_flips_decision"] = bool(flipped)
        res["decisive_factor"] = decisive
        res["cited_factor"] = cited
        # strategy-1 only: does the recommended word really have the best lexical score?
        res["recommended_is_lexically_best"] = alts[0]["lex"] >= max(r["lex"] for r in alts) - 1e-9
    else:
        res["faithful_primary"] = True   # single candidate: spelling is the only possible reason
        res["ablation_flips_decision"] = None
        res["decisive_factor"] = res["cited_factor"] = "lex"
        res["recommended_is_lexically_best"] = True
    # consistency with the decision actually taken
    cons = cl["recommended"] == issue["recommended"]
    cons &= (cl["top_candidate"] is None) or cl["top_candidate"] == (alts[0]["word"] if alts else None)
    if issue["status"] != "auto_correct":
        cons &= cl["states_uncertainty"]
    res["consistent"] = bool(cons)
    return res


def lex_tie(issue):
    alts = [r for r in issue["candidates"] if r["source"] != "original"]
    return len(alts) >= 2 and abs(alts[0]["lex"] - alts[1]["lex"]) <= TIE


def pct(xs):
    xs = [x for x in xs if x is not None]
    return round(100 * sum(1 for x in xs if x) / len(xs), 1) if xs else None


def main():
    res = load_resources()
    chk = IntelligentSpellChecker(resources=res)
    ex = Explainer(chk)
    B = load("eval_taskB.json")
    A = load("eval_taskA.json")

    # ============================================================ 1. records
    records, decisions = [], []
    for item in B + A:
        out = chk.check(item["text"])
        by = {i["token_index"]: i for i in out["issues"]}
        err = {e["token_index"]: e for e in item["errors"]}
        toks = chk.tokenize(item["text"])
        for ti, iss in by.items():
            e = err.get(ti)
            rec = {"id": item["id"], "category": item["category"], "sentence": item["text"], "original": iss["original"],
                   "context": " ".join(iss["context"]["left"]) + " [" + iss["original"] + "] " + " ".join(iss["context"]["right"]),
                   "kind": iss["kind"], "status": iss["status"],
                   "candidates": " | ".join(fmt_c(r) for r in iss["candidates"][:5]),
                   "recommended": iss["recommended"], "top_candidate": iss.get("top_candidate", ""),
                   "expected": "/".join(e["acceptable"]) if e else "(no change)",
                   "expected_behavior": item["expected_behavior"],
                   "is_true_error": bool(e)}
            if e:
                if item["expected_behavior"] == "abstain":
                    rec["outcome"] = "appropriate abstention" if iss["recommended"].lower() == iss["original"].lower() else "OVERCONFIDENT correction"
                else:
                    rec["outcome"] = "correct" if iss["recommended"].lower() in e["acceptable"] else (
                        "right suggestion, not applied" if iss.get("top_candidate", "").lower() in e["acceptable"] and iss["status"] != "auto_correct"
                        else "wrong")
            else:
                rec["outcome"] = "FALSE ALARM (flagged correct word)" + (" and changed" if iss["recommended"].lower() != iss["original"].lower() else " but kept")
            records.append(rec)
            alts = [r for r in iss["candidates"] if r["source"] != "original"]
            if alts:
                d = {"item": item, "issue": iss, "err": e, "rec": rec}
                for k in (1, 2):
                    d[f"expl{k}"] = ex.explain(iss, k)
                    d[f"ver{k}"] = verify(chk, iss, d[f"expl{k}"], item["text"])
                decisions.append(d)
        for ti, e in err.items():
            if ti not in by:
                records.append({"id": item["id"], "category": item["category"], "sentence": item["text"], "original": e["original"],
                                "context": "", "kind": "-", "status": "NOT DETECTED", "candidates": "", "recommended": e["original"],
                                "top_candidate": "", "expected": "/".join(e["acceptable"]), "expected_behavior": item["expected_behavior"],
                                "is_true_error": True, "outcome": "MISSED error"})
    cols = list(records[0].keys())
    with open(os.path.join(RES, "taskB_records.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(records)

    # ---- performance of proposed vs baseline on the Task-B set
    base = EditDistanceBaseline(res)
    perf = {"proposed": evaluate(chk, B), "baseline": evaluate(base, B)}

    # ============================================================ 2. explanation strategies
    summary = {}
    for scope, subset in (("Task B set (28 sentences)", [d for d in decisions if d["item"]["id"].startswith("B")]),
                          ("Pooled Task A + B (76 sentences)", decisions)):
        scope_res = {}
        for k in (1, 2):
            v = [d[f"ver{k}"] for d in subset]
            ties = [d for d in subset if lex_tie(d["issue"])]
            tv = [d[f"ver{k}"] for d in ties]
            scope_res[f"strategy{k}"] = {
                "n_decisions": len(v), "n_lexical_ties": len(ties),
                "faithfulness_primary_factor_%": pct([x["faithful_primary"] for x in v]),
                "faithfulness_ablation_flip_%": pct([x["ablation_flips_decision"] for x in v]),
                "recommended_is_lexically_best_%": pct([x["recommended_is_lexically_best"] for x in v]),
                "claims_verified_%": pct([x["claims_verified"] for x in v]),
                "contextual_relevance_%": pct([x["contextual_relevance"] for x in v]),
                "linguistic_correctness_%": pct([x["linguistic_correct"] for x in v]),
                "consistency_with_decision_%": pct([x["consistent"] for x in v]),
                "discriminates_competing_candidates_%": pct([d[f"expl{k}"]["claims"]["discriminates"] for d in subset]),
                "TIES_discriminates_%": pct([d[f"expl{k}"]["claims"]["discriminates"] for d in ties]),
                "TIES_faithfulness_primary_%": pct([x["faithful_primary"] for x in tv]),
                "mean_explanation_words": round(sum(len(d[f"expl{k}"]["text"].split()) for d in subset) / max(1, len(subset)), 1),
            }
        summary[scope] = scope_res
    json.dump(summary, open(os.path.join(RES, "taskB_strategy_comparison.json"), "w"), indent=1)
    expl_dump = [{"id": d["item"]["id"], "category": d["item"]["category"], "sentence": d["item"]["text"],
                  "word": d["issue"]["original"], "status": d["issue"]["status"], "recommended": d["issue"]["recommended"],
                  "expected": d["rec"]["expected"], "outcome": d["rec"]["outcome"],
                  "decisive_factor": d["ver2"]["decisive_factor"],
                  "explanation_lexical": d["expl1"]["text"], "explanation_contextual": d["expl2"]["text"],
                  "verification_s1": d["ver1"], "verification_s2": d["ver2"]} for d in decisions]
    json.dump(expl_dump, open(os.path.join(RES, "taskB_explanations.json"), "w"), indent=1)

    # ============================================================ 3. perturbation
    pairs = json.load(open(os.path.join(ROOT, "data", "perturbation_pairs.json")))
    pert = []

    def analyse(sentence, target, expected):
        out = chk.check(sentence)
        toks = chk.tokenize(sentence)
        ti = next(i for i, t in enumerate(toks) if t["text"].lower() == target.lower())
        iss = next((i for i in out["issues"] if i["token_index"] == ti), None)
        r = {"sentence": sentence, "expected": expected}
        if iss is None:
            r.update(flagged=False, status="not flagged", applied=toks[ti]["text"], top=None, cands=[], explanation="(no issue reported: word kept)")
        else:
            alts = [c for c in iss["candidates"] if c["source"] != "original"]
            r.update(flagged=True, status=iss["status"], applied=iss["recommended"], top=iss.get("top_candidate"),
                     cands=[fmt_c(c) for c in alts[:4]], confidence=confidence_label(iss),
                     explanation=ex.explain(iss, 2)["text"], claims=ex.explain(iss, 2)["claims"],
                     detection_gain=iss["detection"].get("context_gain"))
            r["_alts"] = {c["word"]: c for c in alts}
        r["applied_ok"] = r["applied"].lower() == expected.lower()
        r["top_ok"] = (r["top"] or r["applied"]).lower() == expected.lower()
        return r

    for p in pairs:
        a = analyse(p["sentence_a"], p["target"], p["expected_a"])
        b = analyse(p["sentence_b"], p["target"], p["expected_b"])
        ctx_shift = None
        if a.get("_alts") and b.get("_alts"):
            common = set(a["_alts"]) & set(b["_alts"])
            ctx_shift = {w: [a["_alts"][w]["ctx"], b["_alts"][w]["ctx"]] for w in sorted(common)
                         if w in (p["expected_a"].lower(), p["expected_b"].lower(), (a["top"] or "").lower(), (b["top"] or "").lower())}
        na = set((a.get("claims") or {}).get("neighbor_words_cited", [])); nb = set((b.get("claims") or {}).get("neighbor_words_cited", []))
        pert.append({"id": p["id"], "target": p["target"], "A": {k: v for k, v in a.items() if k != "_alts"},
                     "B": {k: v for k, v in b.items() if k != "_alts"}, "ctx_score_shift": ctx_shift,
                     "expected_changes": p["expected_a"].lower() != p["expected_b"].lower(),
                     "recommendation_changed": a["applied"].lower() != b["applied"].lower() or (a["top"] != b["top"]),
                     "explanation_neighbours_A": sorted(na), "explanation_neighbours_B": sorted(nb),
                     "explanation_changed": a["explanation"] != b["explanation"] and na != nb})
    json.dump(pert, open(os.path.join(RES, "taskB_perturbation.json"), "w"), indent=1)

    # ============================================================ 4. failure mining
    failures = {"wrong_but_convincing": [], "explanation_not_faithful": [], "recommendation_with_insufficient_evidence": []}
    for d in decisions:
        i, rec = d["issue"], d["rec"]
        e = d["err"]
        alts = [r for r in i["candidates"] if r["source"] != "original"]
        base_info = {"id": d["item"]["id"], "category": d["item"]["category"], "sentence": d["item"]["text"], "word": i["original"],
                     "recommended": i["recommended"], "status": i["status"], "expected": rec["expected"],
                     "candidates": rec["candidates"], "confidence": confidence_label(i)}
        wrong = (e is None and i["recommended"].lower() != i["original"].lower()) or \
                (e is not None and d["item"]["expected_behavior"] != "abstain" and i["status"] == "auto_correct"
                 and i["recommended"].lower() not in e["acceptable"])
        if wrong:
            failures["wrong_but_convincing"].append({**base_info, "explanation_contextual": d["expl2"]["text"],
                                                     "verification": d["ver2"]})
        for k in (1, 2):
            v = d[f"ver{k}"]
            if (not v["faithful_primary"]) or (not v["claims_verified"]) or (k == 1 and not v["recommended_is_lexically_best"]):
                failures["explanation_not_faithful"].append({**base_info, "strategy": k, "cited_factor": v["cited_factor"],
                                                             "decisive_factor": v["decisive_factor"],
                                                             "recommended_is_lexically_best": v["recommended_is_lexically_best"],
                                                             "explanation": d[f"expl{k}"]["text"]})
        top = alts[0]
        spread = max(r["ctx_logp"] for r in alts) - min(r["ctx_logp"] for r in alts)
        weak = i["status"] == "auto_correct" and (top["ctx_support"] <= 2 or (lex_tie(i) and spread < 2.0) or d["item"]["expected_behavior"] == "abstain")
        if weak:
            failures["recommendation_with_insufficient_evidence"].append({**base_info, "top_ctx_support": top["ctx_support"],
                                                                        "ctx_logp_spread": round(spread, 2), "lexical_tie": lex_tie(i),
                                                                        "explanation_contextual": d["expl2"]["text"]})
    json.dump(failures, open(os.path.join(RES, "taskB_failures.json"), "w"), indent=1)

    # ============================================================ metrics summary + markdown tables
    json.dump({"performance_taskB": perf, "strategy_comparison": summary}, open(os.path.join(RES, "taskB_metrics.json"), "w"), indent=1)
    md = []
    for scope, r in summary.items():
        md.append(f"### {scope}\n\n| Criterion | Strategy 1 (lexical) | Strategy 2 (lexical + contextual) |\n|---|---|---|")
        for key in r["strategy1"]:
            md.append(f"| {key} | {r['strategy1'][key]} | {r['strategy2'][key]} |")
        md.append("")
    md.append("### Contextual perturbation (Strategy-2 output)\n\n| Pair | Target | Sentence | Status | Applied | Top suggestion | Expected | Top-3 candidates (word:lex/ctx/final) |\n|---|---|---|---|---|---|---|---|")
    for p in pert:
        for tag in ("A", "B"):
            s = p[tag]
            md.append(f"| {p['id']}{tag} | {p['target']} | {s['sentence']} | {s['status']} | {s['applied']} | {s['top']} | {s['expected']} | {'; '.join(s['cands'][:3])} |")
    open(os.path.join(RES, "taskB_tables.md"), "w").write("\n".join(md))

    # ---------------- console summary
    from collections import Counter
    print("Task-B performance  proposed:", {k: perf['proposed']['ALL'][k] for k in ('precision', 'recall', 'f1', 'correction_accuracy', 'false_correction_rate', 'abstention_rate')})
    print("Task-B performance  baseline:", {k: perf['baseline']['ALL'][k] for k in ('precision', 'recall', 'f1', 'correction_accuracy', 'false_correction_rate')})
    print("Outcomes:", Counter(r["outcome"] for r in records if r["id"].startswith("B")))
    for scope, r in summary.items():
        print("\n", scope)
        for key in r["strategy1"]:
            print(f"  {key:42s} S1={r['strategy1'][key]!s:7} S2={r['strategy2'][key]!s:7}")
    print("\nPerturbation:")
    for p in pert:
        print(f" {p['id']} {p['target']:6s} A:{p['A']['status']:12s}{p['A']['applied']:8s}(top {p['A']['top']}, exp {p['A']['expected']}) | "
              f"B:{p['B']['status']:12s}{p['B']['applied']:8s}(top {p['B']['top']}, exp {p['B']['expected']}) expl_changed={p['explanation_changed']}")
    print("\nFailure counts:", {k: len(v) for k, v in failures.items()})


if __name__ == "__main__":
    main()
