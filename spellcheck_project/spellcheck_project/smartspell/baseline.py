"""
Baseline spell checkers used for comparison (Task A, part 4).

1. EditDistanceBaseline  - the conventional dictionary + edit-distance approach (Norvig 2007):
      * a word is an error iff it is not in the dictionary (same vocabulary as the proposed system, for a fair test)
      * candidates = dictionary words within edit distance 1 (else 2); choose the most frequent one
      * no context, no real-word detection, no proper-noun/domain protection, always corrects (no abstention)
2. PySpellCheckerBaseline - the off-the-shelf `pyspellchecker` library (Levenshtein <= 2 + word frequency),
      used ONLY as an external reference point; it is not part of the proposed system.
"""
from .checker import IntelligentSpellChecker, TOKEN_RE, ALPHA_LETTERS
from .resources import load_resources


class EditDistanceBaseline:
    name = "Baseline: dictionary + edit distance"

    def __init__(self, resources=None):
        res = resources or load_resources()
        self.vocab = res["vocab"]

    def check(self, text):
        issues = []
        toks = IntelligentSpellChecker.tokenize(text)
        for i, t in enumerate(toks):
            w = t["text"]
            if not w[0].isalpha():
                continue
            low = w.replace("’", "'").lower()
            if low in self.vocab:
                continue
            e1 = {x for x in IntelligentSpellChecker._edits1(low) if x in self.vocab}
            cands = e1
            if not cands:
                cands = {y for x in IntelligentSpellChecker._edits1(low) for y in IntelligentSpellChecker._edits1(x)
                         if y in self.vocab}
            if cands:
                best = max(cands, key=lambda c: self.vocab[c])
                rec = IntelligentSpellChecker._match_case(w, best)
                issues.append({"token_index": i, "start": t["start"], "end": t["end"], "original": w,
                               "kind": "non-word", "status": "auto_correct", "recommended": rec,
                               "candidates": [{"word": c, "final": self.vocab[c]} for c in sorted(cands, key=lambda c: -self.vocab[c])[:5]]})
            else:
                issues.append({"token_index": i, "start": t["start"], "end": t["end"], "original": w,
                               "kind": "non-word", "status": "uncertain", "recommended": w, "candidates": []})
        return {"original": text, "issues": issues}


class PySpellCheckerBaseline:
    name = "External: pyspellchecker library"

    def __init__(self):
        from spellchecker import SpellChecker  # the PyPI package `pyspellchecker`
        self.sp = SpellChecker()

    def check(self, text):
        issues = []
        toks = IntelligentSpellChecker.tokenize(text)
        for i, t in enumerate(toks):
            w = t["text"]
            if not w[0].isalpha():
                continue
            low = w.replace("’", "'").lower()
            if low in self.sp:
                continue
            corr = self.sp.correction(low)
            if corr and corr != low:
                rec = IntelligentSpellChecker._match_case(w, corr)
                issues.append({"token_index": i, "start": t["start"], "end": t["end"], "original": w,
                               "kind": "non-word", "status": "auto_correct", "recommended": rec, "candidates": []})
            else:
                issues.append({"token_index": i, "start": t["start"], "end": t["end"], "original": w,
                               "kind": "non-word", "status": "uncertain", "recommended": w, "candidates": []})
        return {"original": text, "issues": issues}
