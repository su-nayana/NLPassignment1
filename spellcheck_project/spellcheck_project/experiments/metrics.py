"""
Evaluation metrics (token level).  Definitions (also reproduced in the report):

 For every alphabetic token t of the evaluation sentences:
   t is an ERROR token  if the gold sentence has a different word at that position, otherwise a CORRECT token.
   t is FLAGGED         if the system reports an issue for it (even if it only *suggests* and keeps the word).
   t is CHANGED         if the final output word differs from the original (after case-folding).

   Detection TP = |flagged ∩ error|,  FP = |flagged ∩ correct|,  FN = |error \\ flagged|
   Detection Precision = TP / (TP+FP)      Recall = TP / (TP+FN)      F1 = 2PR/(P+R)
   Correction accuracy = |{correctable error tokens whose final output ∈ acceptable corrections}| / |correctable error tokens|
   Abstention rate     = (undeterminable-intent error tokens left unchanged) / (all such tokens)  [Task B only]
   False correction rate (FCR) = |{correct tokens that were CHANGED}| / |correct tokens|
   False alarm rate (FAR)      = |{correct tokens that were FLAGGED}| / |correct tokens|
   Sentence-level preservation = fraction of already-correct sentences left byte-identical.
"""
import json
import os
from collections import defaultdict

from smartspell.checker import IntelligentSpellChecker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    return json.load(open(os.path.join(ROOT, "data", name), encoding="utf-8"))


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def evaluate(system, dataset, keep_details=False):
    """system.check(text) -> {'issues': [{token_index, recommended, status, ...}]}"""
    counts = defaultdict(lambda: defaultdict(int))
    details = []
    for item in dataset:
        out = system.check(item["text"])
        by_tok = {iss["token_index"]: iss for iss in out["issues"]}
        toks = IntelligentSpellChecker.tokenize(item["text"])
        err = {e["token_index"]: e for e in item["errors"]}
        sent_changed = False
        for i, t in enumerate(toks):
            if not t["text"][0].isalpha():
                continue
            iss = by_tok.get(i)
            flagged = iss is not None
            final = iss["recommended"] if iss else t["text"]
            changed = final.lower() != t["text"].lower()
            sent_changed |= changed
            for key in ("ALL", item["category"]):
                c = counts[key]
                if i in err:
                    c["tp"] += flagged
                    c["fn"] += (not flagged)
                    if item["expected_behavior"] == "abstain":
                        # intended meaning cannot be determined: the right behaviour is to flag but NOT change
                        c["abst_n"] += 1
                        c["abst_flagged"] += flagged
                        c["abst_kept"] += (not changed)
                    else:
                        c["err"] += 1
                        c["corr_ok"] += final.lower() in err[i]["acceptable"]
                        c["err_changed"] += changed
                else:
                    c["ok_tokens"] += 1
                    c["fp"] += flagged
                    c["false_corr"] += changed
            if keep_details and (i in err or flagged):
                details.append({"id": item["id"], "category": item["category"], "text": item["text"],
                                "token": t["text"], "is_error": i in err,
                                "expected": err[i]["acceptable"] if i in err else None, "flagged": flagged,
                                "status": iss["status"] if iss else None, "final": final,
                                "kind": iss["kind"] if iss else None})
        for key in ("ALL", item["category"]):
            c = counts[key]
            c["sentences"] += 1
            if item["expected_behavior"] == "unchanged":
                c["clean_sent"] += 1
                c["clean_preserved"] += (not sent_changed)
    results = {}
    for key, c in counts.items():
        p, r, f = _prf(c["tp"], c["fp"], c["fn"])
        results[key] = {
            "sentences": c["sentences"], "error_tokens": c["err"] + c["abst_n"], "correct_tokens": c["ok_tokens"],
            "TP": c["tp"], "FP": c["fp"], "FN": c["fn"],
            "correctable_error_tokens": c["err"],
            "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
            "correction_accuracy": round(c["corr_ok"] / c["err"], 3) if c["err"] else None,
            "false_correction_rate": round(c["false_corr"] / c["ok_tokens"], 4) if c["ok_tokens"] else None,
            "false_alarm_rate": round(c["fp"] / c["ok_tokens"], 4) if c["ok_tokens"] else None,
            "abstain_cases": c["abst_n"],
            "abstention_rate": round(c["abst_kept"] / c["abst_n"], 3) if c["abst_n"] else None,
            "sentence_preservation": round(c["clean_preserved"] / c["clean_sent"], 3) if c["clean_sent"] else None,
        }
    return (results, details) if keep_details else results
