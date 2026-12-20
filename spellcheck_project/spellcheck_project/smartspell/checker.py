"""
IntelligentSpellChecker - hybrid, context-aware, explainable spell checker.

Pipeline (see report, Section 3):
  1. Tokenisation + sentence segmentation
  2. Token classification  : skip / abbreviation / camelCase / domain term / proper noun / known word / non-word
  3. Detection             : (a) non-word errors  = token not in vocabulary and not protected
                             (b) real-word errors = valid word whose context strongly prefers a confusable alternative
  4. Candidate generation  : Damerau edit-distance (<=2, all four error types), phonetic (CMU / metaphone),
                             homophones and curated confusion sets
  5. Ranking               : log-linear noisy channel  S = a*lex + b*log P(window|c) + c*prior ; final = softmax(S)
                              lex   = 0.7 * weighted-edit-similarity + 0.3 * phonetic similarity
                              ctx   = softmax over candidates of the n-gram log-likelihood lift of the window
                              prior = scaled Zipf frequency of the candidate
  6. Decision              : auto-correct only with sufficient score AND margin AND (real-words) corpus support;
                             otherwise RETAIN the original word and report 'uncertain' with the candidates.
All numbers used for the decision are stored in the returned decision records so that the explanation
module (smartspell.explain) explains the *actual* mechanism.
"""
import json
import math
import os
import re
from dataclasses import dataclass, asdict, field

from .context import NGramLM, BOS, EOS, NUM
from .lexical import (align, edit_ops, edit_similarity, Phonetics, metaphone)
from wordfreq import zipf_frequency
from .resources import load_resources

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|\d+(?:[.,]\d+)*|[^\sA-Za-z\d]")
ALPHA_LETTERS = "abcdefghijklmnopqrstuvwxyz'"


@dataclass
class CheckerParams:
    # log-linear ranking model:  S(c) = lex_scale*lex + ctx_scale*log P(window | c) + prior_scale*prior
    # final score = softmax_c S(c)  (posterior over the candidate set); tuned on the dev set
    lex_scale: float = 8.0
    ctx_scale: float = 0.6
    prior_scale: float = 0.5
    alpha_edit: float = 0.70          # share of edit similarity inside the lexical score
    edit_power: float = 2.0           # es = (1 - cost/maxlen) ** edit_power
    # non-word decision (on the posterior)
    theta_min: float = 0.50           # minimum posterior of the top candidate to auto-correct
    delta: float = 0.15               # minimum posterior margin between top-1 and top-2
    max_edit_cost: float = 2.4        # discard candidates costlier than this
    k_candidates: int = 10
    proper_noun_extra: float = 0.15   # extra evidence demanded for capitalised OOV words at sentence start
    # real-word decision
    rw_tau: float = 3.5               # min log-lift gain (nats) of an alternative over the original to flag
    rw_tau_auto: float = 6.0          # gain needed to auto-correct
    rw_min_support: int = 5           # min corpus count of alt's context n-grams to flag
    rw_auto_support: int = 20         # support needed to auto-correct
    rw_alt_min_zipf: float = 3.3
    rw_edit1_min_zipf: float = 4.0
    enable_real_word: bool = True

    @classmethod
    def tuned(cls):
        """Parameters selected on the development set (data/tuned_params.json), falling back to the defaults."""
        path = os.path.join(ROOT, "data", "tuned_params.json")
        if os.path.exists(path):
            return cls(**json.load(open(path)))
        return cls()


class IntelligentSpellChecker:
    def __init__(self, params=None, resources=None, domain_file=None, confusion_file=None):
        self.params = params or CheckerParams.tuned()
        self._cand_cache = {}
        res = resources or load_resources()
        self.vocab = res["vocab"]
        self.lm = NGramLM(res["c1"], res["c2"], res["c3"], res["ntok"])
        self.phon = Phonetics(res["cmu"])
        self.names = res["names"]
        self.blocklist = self._load_blocklist(os.path.join(ROOT, "data", "known_misspellings.txt"))
        self.domain = self._load_domain(domain_file or os.path.join(ROOT, "data", "domain_terms.txt"))
        self.confusion = self._load_confusion(confusion_file or os.path.join(ROOT, "data", "confusion_sets.json"))
        # metaphone index of the vocabulary (phonetic candidate generation)
        self.meta_index = {}
        for w in self.vocab:
            self.meta_index.setdefault(metaphone(w), []).append(w)

    # ------------------------------------------------------------------ resources
    @staticmethod
    def _load_blocklist(path):
        out = set()
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                if not line.startswith("#"):
                    out |= set(line.split())
        return out

    @staticmethod
    def _load_domain(path):
        terms = set()
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                if line.startswith("#"):
                    continue
                terms |= {t.lower() for t in line.split()}
        return terms

    def _load_confusion(self, path):
        conf = {}
        if os.path.exists(path):
            for group in json.load(open(path, encoding="utf-8")):
                for w in group:
                    conf.setdefault(w, set()).update(x for x in group if x != w)
        return conf

    def add_domain_terms(self, terms):
        self.domain |= {t.lower() for t in terms}

    # ------------------------------------------------------------------ tokenisation
    @staticmethod
    def tokenize(text):
        toks = []
        for m in TOKEN_RE.finditer(text):
            toks.append({"text": m.group(), "start": m.start(), "end": m.end()})
        return toks

    @staticmethod
    def _norm(t):
        return t.replace("’", "'").lower()

    def _morph_known(self, low):
        """Light morphological analysis: accept regular inflections / derivations of frequent known stems
        (plural -s/-es, -ed/-d, -ing, -ly, -er/-est, y->ies/ied, consonant doubling) and possessives.
        Deliberately conservative so that typical misspellings (runing, visitting) are NOT accepted."""
        v = self.vocab
        if low in self.blocklist:
            return None
        if (low.endswith("'s") and low[:-2] in v) or (low.endswith("s'") and low[:-2] in v):
            return "possessive"
        # an inflected form must additionally be ATTESTED (word-frequency list / corpus); this rejects
        # typos that merely look like stem+suffix ("submited" = submit+ed without doubling, "realy")
        if not (zipf_frequency(low, "en") >= 3.0 or (zipf_frequency(low, "en") >= 2.0 and self.lm.count_uni(low) >= 2)):
            return None
        cvc = re.compile(r"[^aeiou][aeiou][^aeiouwxy]")
        for suf, strip, add in (("ies", 3, "y"), ("ied", 3, "y"), ("es", 2, ""), ("s", 1, ""), ("ed", 2, ""),
                                ("ed", 2, "e"), ("d", 1, ""), ("ing", 3, ""), ("ing", 3, "e"), ("ly", 2, ""),
                                ("er", 2, ""), ("er", 2, "e"), ("est", 3, ""), ("ily", 3, "y")):
            if not low.endswith(suf) or len(low) - strip < 3:
                continue
            stem = low[:-strip] + add
            need = 4.0 if add == "e" and suf in ("ing", "ed", "er") else 3.0   # e-drop parses are rarely intended
            if stem in v and v[stem] >= need:
                # a short CVC stem must double its final consonant (run -> running), so "runing" is an error
                if suf in ("ed", "ing", "er", "est") and add == "" and len(stem) == 3 and cvc.fullmatch(stem):
                    continue
                return "inflection"
            # consonant doubling is only legitimate for short CVC bases: wag->wagged, run->running
            if suf in ("ed", "ing", "er", "est") and add == "" and len(stem) == 4 and stem[-1] == stem[-2] \
                    and stem[-1] not in "aeiou":
                base = stem[:-1]
                if base in v and v[base] >= 3.0 and cvc.fullmatch(base):
                    return "inflection"
        return None

    def classify(self, tok, sent_start):
        t = tok["text"]
        if not t[0].isalpha():
            return "skip"
        low = self._norm(t)
        if len(t) >= 2 and t.isupper():
            return "abbreviation"
        if any(c.isupper() for c in t[1:]):
            return "camelcase"
        if low in self.domain or (low.endswith("s") and low[:-1] in self.domain):
            return "domain_term"
        if low in self.vocab:
            if t[0].isupper() and not sent_start:
                return "proper_noun"          # capitalised valid word mid-sentence: leave alone
            return "known"
        if t[0].isupper() and not sent_start:
            return "proper_noun"
        if t[0].isupper() and low in self.names:
            return "proper_noun"
        if self._morph_known(low):
            return "inflected"             # valid inflection of a known stem (not checked for real-word errors)
        return "nonword"

    # ------------------------------------------------------------------ candidate generation
    @staticmethod
    def _edits1(w):
        splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
        deletes = [a + b[1:] for a, b in splits if b]
        transposes = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
        replaces = [a + c + b[1:] for a, b in splits if b for c in ALPHA_LETTERS]
        inserts = [a + c + b for a, b in splits for c in ALPHA_LETTERS]
        return set(deletes + transposes + replaces + inserts)

    def generate_candidates(self, word, nonword=True):
        """Union of edit-distance-1/2 neighbours (insertion, deletion, substitution, transposition),
        same-metaphone words and (for valid words) homophones / curated confusion sets."""
        w = word.lower()
        key = (w, nonword)
        if key in self._cand_cache:
            return dict(self._cand_cache[key])
        found = {}
        e1 = self._edits1(w)
        for x in e1:
            if x in self.vocab and x != w:
                found[x] = "edit-1"
        if nonword and len(w) >= 3:
            for x in e1:
                for y in self._edits1(x):
                    if y in self.vocab and y != w and y not in found:
                        found[y] = "edit-2"
        if not nonword:  # valid word: curated confusion sets and homophones take precedence as the source label
            for x in self.confusion.get(w, ()):
                if x in self.vocab or "'" in x:
                    found[x] = "confusion-set"
            for x in self.phon.homophones(w):
                if x in self.vocab:
                    found.setdefault(x, "homophone")
        for x in self.meta_index.get(metaphone(w), []):
            if x != w and abs(len(x) - len(w)) <= 3 and x not in found:
                found[x] = "phonetic"
        self._cand_cache[key] = dict(found)
        return found

    # ------------------------------------------------------------------ scoring
    def _prior(self, w):
        z = self.vocab.get(w, 2.3)
        return min(1.0, max(0.0, (z - 2.3) / (7.5 - 2.3)))

    def _lex(self, orig, cand):
        p = self.params
        cost, ops = edit_ops(orig, cand)
        es = max(0.0, 1.0 - cost / max(len(orig), len(cand))) ** p.edit_power
        ps, pkind = self.phon.similarity(orig, cand)
        lex = p.alpha_edit * es + (1 - p.alpha_edit) * ps
        return {"edit_cost": round(cost, 3), "edit_count": len(ops), "edit_ops": ops,
                "edit_sim": round(es, 4), "phon_sim": round(ps, 4), "phon_kind": pkind, "lex": round(lex, 4)}

    def _context_lists(self, ctx_words, i):
        """left/right neighbours (alphabetic tokens of the same sentence); '<unk>' for unknown words."""
        left, right = ctx_words[i]["left"], ctx_words[i]["right"]
        return left, right

    def score_candidates(self, orig, cands, left, right, include_original=False):
        """Return list of candidate dicts sorted by final score."""
        p = self.params
        rows = []
        for c, src in cands.items():
            lx = self._lex(orig, c)
            if lx["edit_cost"] > p.max_edit_cost and src not in ("homophone", "confusion-set"):
                continue
            rows.append({"word": c, "source": src, **lx})
        if include_original:
            rows.append({"word": orig, "source": "original", "edit_cost": 0.0, "edit_count": 0, "edit_ops": [],
                         "edit_sim": 1.0, "phon_sim": 1.0, "phon_kind": "identity", "lex": 1.0})
        # shortlist by lexical+prior before the (more expensive) contextual scoring
        for r in rows:
            r["prior"] = round(self._prior(r["word"].lower()), 4)
        non_orig = [r for r in rows if r["source"] != "original"]
        non_orig.sort(key=lambda r: -(r["lex"] + 0.3 * r["prior"]))
        keep = non_orig[: p.k_candidates]
        rows = keep + [r for r in rows if r["source"] == "original"]
        # contextual evidence
        for r in rows:
            w = r["word"].lower()
            lift, parts = self.lm.lift(w, left, right)
            ev = self.lm.evidence(w, left, right)
            r["ctx_lift"] = round(lift, 4)
            # full window log-probability = lift + log P(w): the language-model term of the noisy channel
            r["ctx_logp"] = round(lift + math.log(self.lm.p_uni(w)), 4)
            r["ctx_parts"] = {k: round(v, 4) for k, v in parts.items()}
            r["ctx_evidence"] = {k: {"ngram": list(v["ngram"]), "count": v["count"]} for k, v in ev.items()}
            r["ctx_support"] = self.lm.total_support(ev)
        for r in rows:
            r["S_lex"] = round(p.lex_scale * r["lex"], 4)
            r["S_ctx"] = round(p.ctx_scale * r["ctx_logp"], 4)
            r["S_prior"] = round(p.prior_scale * r["prior"], 4)
            r["S"] = round(r["S_lex"] + r["S_ctx"] + r["S_prior"], 4)
        if rows:
            def softmax(vals):
                m = max(vals)
                e = [math.exp(v - m) for v in vals]
                z = sum(e)
                return [x / z for x in e]
            # contextual relevance = posterior if ONLY the language model were used; final = full posterior
            for r, c_, f_ in zip(rows, softmax([r["S_ctx"] for r in rows]), softmax([r["S"] for r in rows])):
                r["ctx"] = round(c_, 4)
                r["final"] = round(f_, 4)
        rows.sort(key=lambda r: -r["final"])
        return rows

    # ------------------------------------------------------------------ main API
    def check(self, text, mode="conservative"):
        """Analyse `text`. Returns dict(issues=[...], tokens=[...], corrected=str, ...)."""
        toks = self.tokenize(text)
        # sentence segmentation and token classes
        sent_id, sent_start_flags, sid, at_start = [], [], 0, True
        for t in toks:
            if t["text"] in ".!?":
                sent_id.append(sid)
                sid += 1
                at_start = True
                sent_start_flags.append(False)
                continue
            sent_id.append(sid)
            if t["text"][0].isalpha():
                sent_start_flags.append(at_start)
                at_start = False
            else:
                sent_start_flags.append(False)
        classes = [self.classify(t, s) for t, s in zip(toks, sent_start_flags)]

        # ----- pass 1: non-word errors using raw context (unknown neighbours are neutral)
        words = []
        for t, c in zip(toks, classes):
            if t["text"][0].isalpha():
                words.append(self._norm(t["text"]))
            elif t["text"][0].isdigit():
                words.append(NUM)
            else:
                words.append(None)

        def context(i, repl):
            """left/right alpha neighbours in same sentence, using `repl` (idx->word) for fixed misspellings."""
            L, R = [], []
            j = i - 1
            while j >= 0 and sent_id[j] == sent_id[i] and len(L) < 2:
                if words[j] is not None:
                    L.append(repl.get(j, words[j] if self.lm.known(words[j]) else "<unk>"))
                j -= 1
            j = i + 1
            while j < len(toks) and sent_id[j] == sent_id[i] and len(R) < 2:
                if words[j] is not None:
                    R.append(repl.get(j, words[j] if self.lm.known(words[j]) else "<unk>"))
                j += 1
            L = ([BOS, BOS] + L[::-1])[-2:]
            R = (R + [EOS, EOS])[:2]
            return L, R

        nonword_idx = [i for i, c in enumerate(classes) if c == "nonword"]
        pass1 = {}
        for i in nonword_idx:
            low = self._norm(toks[i]["text"])
            L, R = context(i, {})
            rows = self.score_candidates(low, self.generate_candidates(low, nonword=True), L, R)
            if rows:
                pass1[i] = rows[0]["word"]

        # ----- pass 2: final analysis
        issues = []
        for i, (t, c) in enumerate(zip(toks, classes)):
            if c == "nonword":
                issue = self._decide_nonword(i, t, context(i, {k: v for k, v in pass1.items() if k != i}),
                                             sent_start_flags[i])
                if issue is None:
                    classes[i] = "proper_noun"
                else:
                    issues.append(issue)
            elif c == "known" and self.params.enable_real_word:
                low = self._norm(t["text"])
                if len(low) < 2 or sent_start_flags[i] and False:
                    continue
                L, R = context(i, {k: v for k, v in pass1.items()})
                issue = self._decide_realword(i, t, L, R)
                if issue:
                    issues.append(issue)
        for n, iss in enumerate(issues):
            iss["id"] = n
        out = {"original": text, "tokens": [{**t, "class": c} for t, c in zip(toks, classes)], "issues": issues}
        out["corrected"] = self.apply(text, issues)
        return out

    # ------------------------------------------------------------------ decisions
    @staticmethod
    def _match_case(src, new):
        if src.isupper() and len(src) > 1:
            return new.upper()
        if src[:1].isupper():
            return new[:1].upper() + new[1:]
        return new

    def _decide_nonword(self, i, tok, ctx, sentence_initial):
        p = self.params
        orig = tok["text"]
        low = self._norm(orig)
        L, R = ctx
        rows = self.score_candidates(low, self.generate_candidates(low, nonword=True), L, R)
        issue = {"token_index": i, "start": tok["start"], "end": tok["end"], "original": orig, "kind": "non-word",
                 "context": {"left": [w for w in L if w != BOS], "right": [w for w in R if w != EOS]},
                 "detection": {"reason": "not_in_vocabulary", "in_vocab": False, "in_domain_lexicon": False,
                               "capitalised_sentence_initial": bool(sentence_initial and orig[0].isupper())},
                 "candidates": rows, "thresholds": {"theta_min": p.theta_min, "delta": p.delta}}
        cap_start = issue["detection"]["capitalised_sentence_initial"]
        if cap_start and (not rows or min(r["edit_count"] for r in rows) > 1):
            return None  # capitalised unknown word with no 1-edit neighbour at sentence start: probably a name
        if not rows:
            issue.update(status="uncertain", recommended=orig, margin=None, confidence=0.0,
                         uncertainty_reasons=["no_candidate"])
            return issue
        top = rows[0]
        second = rows[1] if len(rows) > 1 else None
        margin = top["final"] - second["final"] if second else top["final"]
        theta = p.theta_min + (p.proper_noun_extra if issue["detection"]["capitalised_sentence_initial"] else 0)
        reasons = []
        if top["final"] < theta:
            reasons.append("low_score")
        if second is not None and margin < p.delta:
            reasons.append("small_margin")
        if issue["detection"]["capitalised_sentence_initial"] and top["edit_count"] > 1:
            reasons.append("possible_proper_noun")
        spread = max(r["ctx_logp"] for r in rows) - min(r["ctx_logp"] for r in rows)
        if top["ctx_support"] == 0 and spread < 1.0:
            reasons.append("no_contextual_evidence")
        auto = not [r for r in reasons if r in ("low_score", "small_margin", "possible_proper_noun")]
        issue.update(status="auto_correct" if auto else "uncertain",
                     recommended=self._match_case(orig, top["word"]) if auto else orig,
                     top_candidate=self._match_case(orig, top["word"]),
                     margin=round(margin, 4), confidence=top["final"], uncertainty_reasons=reasons)
        return issue

    def _decide_realword(self, i, tok, L, R):
        p = self.params
        orig = tok["text"]
        low = self._norm(orig)
        cands = {c: s for c, s in self.generate_candidates(low, nonword=False).items()
                 if s in ("confusion-set", "homophone", "edit-1")}
        keep = {}
        for c, s in cands.items():
            z = self.vocab.get(c, 3.5 if "'" in c else 0)
            if s == "edit-1" and (z < p.rw_edit1_min_zipf or len(c) < 3 or len(low) < 3):
                continue
            if z < p.rw_alt_min_zipf:
                continue
            keep[c] = s
        if not keep:
            return None
        rows = self.score_candidates(low, keep, L, R, include_original=True)
        orig_row = next(r for r in rows if r["source"] == "original")
        alts = [r for r in rows if r["source"] != "original"]
        if not alts:
            return None
        # the keep-vs-change decision is made with the context gain below; among the ALTERNATIVES the posterior is
        # renormalised so that confidence/margin describe the choice between corrections only
        m = max(r["S"] for r in alts)
        z = sum(math.exp(r["S"] - m) for r in alts)
        orig_row["final_with_original"] = orig_row["final"]
        for r in alts:
            r["final_with_original"] = r["final"]
            r["final"] = round(math.exp(r["S"] - m) / z, 4)
        orig_row["final"] = None
        alts.sort(key=lambda r: -r["final"])
        rows = alts + [orig_row]
        best = alts[0]
        gain = best["ctx_lift"] - orig_row["ctx_lift"]
        # the alternative with the largest contextual gain is the strongest *evidence* of an error
        strongest = max(alts, key=lambda r: r["ctx_logp"])
        gain = strongest["ctx_logp"] - orig_row["ctx_logp"]
        if gain < p.rw_tau or strongest["ctx_support"] < p.rw_min_support:
            return None
        auto = gain >= p.rw_tau_auto and strongest["ctx_support"] >= p.rw_auto_support
        ranked_alts = alts
        top = ranked_alts[0]
        second = ranked_alts[1] if len(ranked_alts) > 1 else None
        margin = top["final"] - second["final"] if second else top["final"]
        reasons = []
        if not auto:
            reasons.append("weak_contextual_evidence")
        if second is not None and margin < p.delta:
            reasons.append("small_margin")
            auto = False
        if top["word"] != strongest["word"]:
            reasons.append("lexical_vs_context_disagreement")
        return {"token_index": i, "start": tok["start"], "end": tok["end"], "original": orig, "kind": "real-word",
                "context": {"left": [w for w in L if w != BOS], "right": [w for w in R if w != EOS]},
                "detection": {"reason": "context_prefers_alternative", "in_vocab": True, "in_domain_lexicon": False,
                              "context_gain": round(gain, 3), "original_logp": orig_row["ctx_logp"],
                              "original_support": orig_row["ctx_support"], "strongest_alternative": strongest["word"]},
                "candidates": rows, "original_row": orig_row,
                "thresholds": {"rw_tau": p.rw_tau, "rw_tau_auto": p.rw_tau_auto,
                               "rw_min_support": p.rw_min_support, "rw_auto_support": p.rw_auto_support,
                               "delta": p.delta},
                "status": "auto_correct" if auto else "uncertain",
                "recommended": self._match_case(orig, top["word"]) if auto else orig,
                "top_candidate": self._match_case(orig, top["word"]),
                "margin": round(margin, 4), "confidence": top["final"], "uncertainty_reasons": reasons}

    # ------------------------------------------------------------------ output helpers
    @staticmethod
    def apply(text, issues, choices=None):
        """Apply corrections. `choices` maps issue id -> replacement text (user decisions);
        by default the system's own recommendation is applied."""
        out, pos = [], 0
        for iss in sorted(issues, key=lambda x: x["start"]):
            rep = (choices or {}).get(iss["id"], iss["recommended"])
            out.append(text[pos:iss["start"]])
            out.append(rep)
            pos = iss["end"]
        out.append(text[pos:])
        return "".join(out)

    def rerank_without(self, issue, drop):
        """Ablation / counterfactual helper: re-rank the stored candidates with factor(s) 'lex'|'ctx'|'prior' removed.
        Returns [(score S, word)] best first (S is the log-odds score of the log-linear model)."""
        drops = [drop] if isinstance(drop, str) else list(drop)
        rows = [r for r in issue["candidates"] if r["source"] != "original"]
        scored = sorted(((sum(r["S_" + f] for f in ("lex", "ctx", "prior") if f not in drops), r["word"])
                         for r in rows), reverse=True)
        return scored
