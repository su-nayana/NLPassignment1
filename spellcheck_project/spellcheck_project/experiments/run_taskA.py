"""
Task A evaluation:  python experiments/run_taskA.py
 * proposed system vs. (1) dictionary+edit-distance baseline, (2) pyspellchecker library
 * per-category results, ablations (what each component contributes), per-token prediction log
Outputs: results/taskA_summary.csv, taskA_by_category.csv, taskA_ablation.csv, taskA_predictions.csv, taskA_results.json
"""
import csv, json, os, sys
from dataclasses import replace
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "experiments"))
from smartspell.checker import IntelligentSpellChecker, CheckerParams
from smartspell.baseline import EditDistanceBaseline, PySpellCheckerBaseline
from smartspell.resources import load_resources
from metrics import load, evaluate

RES = os.path.join(ROOT, "results")
COLS = ["precision", "recall", "f1", "correction_accuracy", "false_correction_rate", "false_alarm_rate",
        "sentence_preservation", "TP", "FP", "FN"]


def write_csv(name, header, rows):
    with open(os.path.join(RES, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def main():
    res = load_resources()
    data = load("eval_taskA.json")
    proposed = IntelligentSpellChecker(resources=res); proposed.name = "Proposed: context-aware hybrid"
    systems = [EditDistanceBaseline(res), PySpellCheckerBaseline(), proposed]
    out, rows, cat_rows = {}, [], []
    for s in systems:
        r, det = evaluate(s, data, keep_details=True)
        out[s.name] = r
        rows.append([s.name] + [r["ALL"][c] for c in COLS])
        for cat, v in r.items():
            if cat != "ALL":
                cat_rows.append([s.name, cat, v["sentences"], v["error_tokens"], v["precision"], v["recall"], v["f1"],
                                 v["correction_accuracy"], v["false_correction_rate"]])
        if s is proposed:
            write_csv("taskA_predictions.csv", ["id", "category", "sentence", "token", "is_error", "expected", "flagged",
                                                "status", "final_output", "kind"],
                      [[d["id"], d["category"], d["text"], d["token"], d["is_error"],
                        "|".join(d["expected"] or []), d["flagged"], d["status"], d["final"], d["kind"]] for d in det])
    write_csv("taskA_summary.csv", ["system"] + COLS, rows)
    write_csv("taskA_by_category.csv", ["system", "category", "sentences", "error_tokens", "precision", "recall", "f1",
                                        "correction_accuracy", "false_correction_rate"], cat_rows)
    # ---- ablations of the proposed system
    base = CheckerParams.tuned()
    variants = {
        "Full system": base,
        "- contextual evidence (ctx_scale=0, no real-word detection)": replace(base, ctx_scale=0.0, enable_real_word=False),
        "- real-word detection": replace(base, enable_real_word=False),
        "- abstention (always correct: theta=0, delta=0)": replace(base, theta_min=0.0, delta=0.0, proper_noun_extra=0.0),
        "- phonetic similarity (alpha_edit=1)": replace(base, alpha_edit=1.0),
    }
    abl = []
    for name, p in variants.items():
        chk = IntelligentSpellChecker(p, resources=res)
        r = evaluate(chk, data)["ALL"]
        abl.append([name] + [r[c] for c in COLS])
    chk = IntelligentSpellChecker(base, resources=res); chk.domain = set()
    r = evaluate(chk, data)["ALL"]
    abl.append(["- domain lexicon"] + [r[c] for c in COLS])
    write_csv("taskA_ablation.csv", ["variant"] + COLS, abl)
    json.dump({"systems": out, "ablation": {a[0]: dict(zip(COLS, a[1:])) for a in abl},
               "params": base.__dict__}, open(os.path.join(RES, "taskA_results.json"), "w"), indent=1)
    print("\n== Overall (Task A, %d sentences) ==" % len(data))
    for r in rows:
        print(f"{r[0]:40s} P={r[1]:.3f} R={r[2]:.3f} F1={r[3]:.3f} CorrAcc={r[4]:.3f} FCR={r[5]:.4f}")
    print("\n== Ablation ==")
    for a in abl:
        print(f"{a[0]:62s} F1={a[3]:.3f} CorrAcc={a[4]:.3f} FCR={a[5]:.4f}")
    print("\n== By category (proposed vs baseline edit-distance) ==")
    for row in cat_rows:
        if row[0] in (proposed.name, systems[0].name):
            print(f"{row[0][:22]:22s} {row[1]:28s} F1={row[6]:.2f} acc={row[7]} FCR={row[8]}")


if __name__ == "__main__":
    main()
