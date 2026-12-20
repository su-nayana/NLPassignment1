"""
Parameter tuning on the DEVELOPMENT set only (data/dev_set.json, disjoint from both evaluation sets).
Coordinate descent over the ranking weights and decision thresholds.
The grid keeps the contextual component influential (ctx_scale >= 0.3): an earlier, unconstrained search with a
linear score mixture on this very small dev set drove the context weight to its minimum, i.e. it "tuned the context
away", which contradicts the design goal of the system (documented in the report).

objective = 0.35 * detection-F1 + 0.65 * correction-accuracy - 4 * false-correction-rate + 0.25 * abstention-rate
(correcting wrongly a correct word is considered much worse than missing an error)

Run:  python experiments/tune_params.py      -> writes data/tuned_params.json and results/tuning_log.json
"""
import json, os, sys, time
from dataclasses import asdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "experiments"))
from smartspell.checker import IntelligentSpellChecker, CheckerParams
from smartspell.resources import load_resources
from metrics import load, evaluate

GRID = {
    "lex_scale": [4.0, 6.0, 8.0, 10.0, 14.0], "ctx_scale": [0.3, 0.45, 0.6, 0.8, 1.0], "prior_scale": [0.0, 0.5, 1.0, 2.0],
    "edit_power": [1.0, 2.0, 3.0], "alpha_edit": [0.5, 0.7, 0.85],
    "theta_min": [0.3, 0.4, 0.5, 0.6, 0.7], "delta": [0.05, 0.1, 0.15, 0.2, 0.3],
    "rw_tau": [2.5, 3.0, 3.5, 4.5, 6.0], "rw_tau_auto": [4.0, 5.0, 6.0, 8.0, 10.0],
    "rw_min_support": [2, 3, 5, 10], "rw_auto_support": [5, 10, 20, 40],
}


def objective(res):
    r = res["ALL"]
    return (0.35 * r["f1"] + 0.65 * (r["correction_accuracy"] or 0) - 4 * (r["false_correction_rate"] or 0)
            + 0.25 * (r["abstention_rate"] or 0))


def main():
    res = load_resources()
    dev = load("dev_set.json")
    cur = CheckerParams()
    log = []

    def score(p):
        chk = IntelligentSpellChecker(p, resources=res)
        r = evaluate(chk, dev)
        return objective(r), r["ALL"]

    best, info = score(cur)
    print("start", round(best, 4), info["f1"], info["correction_accuracy"], info["false_correction_rate"])
    for rnd in range(2):
        improved = False
        for name, values in GRID.items():
            for v in values:
                if v == getattr(cur, name):
                    continue
                cand = CheckerParams(**{**asdict(cur), name: v})
                sc, inf = score(cand)
                log.append({"round": rnd, "param": name, "value": v, "objective": round(sc, 4),
                            "f1": inf["f1"], "corr_acc": inf["correction_accuracy"], "fcr": inf["false_correction_rate"]})
                if sc > best + 1e-9:
                    best, cur, improved = sc, cand, True
                    print(f"round {rnd}: {name}={v} -> objective {sc:.4f} (F1 {inf['f1']}, acc {inf['correction_accuracy']}, FCR {inf['false_correction_rate']})")
        if not improved:
            break
    json.dump(asdict(cur), open(os.path.join(ROOT, "data", "tuned_params.json"), "w"), indent=1)
    json.dump({"final_objective": best, "params": asdict(cur), "trace": log},
              open(os.path.join(ROOT, "results", "tuning_log.json"), "w"), indent=1)
    print("\nbest params:", json.dumps(asdict(cur)))


if __name__ == "__main__":
    t = time.time(); main(); print(f"done in {time.time()-t:.0f}s")
