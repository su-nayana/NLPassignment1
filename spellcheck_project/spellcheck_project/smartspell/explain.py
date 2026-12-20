"""
Explanation generation (Task B).  Explanations are NOT templates with fixed content: every sentence is
filled from the evidence stored in the decision record produced by the checker (edit scripts, phonetic
similarity, corpus n-gram counts, the additive log-odds decomposition S = S_lex + S_ctx + S_prior, thresholds
and uncertainty reasons).  Each explanation also returns machine-checkable `claims`, which the evaluation
(experiments/run_taskB.py) verifies against the real mechanism (faithfulness test).

Strategy 1 - LEXICAL      : explains with spelling evidence only (edit operations, edit distance, phonetics).
Strategy 2 - LEXICAL+CONTEXT : adds contextual evidence (n-gram counts with the actual neighbouring words), the
                               additive contribution of every ranking factor, a counterfactual ("spelling alone
                               would pick ...") and a calibrated uncertainty statement.
"""
from .lexical import describe_op

FACTORS = ("lex", "ctx", "prior")
FACTOR_NAME = {"lex": "spelling/phonetic similarity", "ctx": "sentence context", "prior": "word frequency"}


def _fmt_ops(ops):
    return "; ".join(describe_op(o) for o in ops) if ops else "no change"


def _ngram(ev, key):
    e = ev[key]
    return " ".join(w for w in e["ngram"] if w not in ("<s>", "</s>")) or "(sentence boundary)", e["count"]


def confidence_label(issue):
    if issue["status"] != "auto_correct":
        return "low"
    top = issue["candidates"][0]
    return "high" if top["final"] >= 0.8 and (issue.get("margin") or 0) >= 0.4 else "medium"


class Explainer:
    def __init__(self, checker):
        self.chk = checker

    # ---------------------------------------------------------------- shared helpers
    @staticmethod
    def alternatives(issue):
        return [r for r in issue["candidates"] if r["source"] != "original"]

    def contributions(self, issue):
        """Additive contribution (log-odds) of each factor to the margin of top-1 over top-2."""
        alts = self.alternatives(issue)
        if len(alts) < 2:
            return None
        t, r = alts[0], alts[1]
        return {f: round(t["S_" + f] - r["S_" + f], 4) for f in FACTORS}

    def decisive_factor(self, issue):
        c = self.contributions(issue)
        if not c:
            return "lex"
        return max(c, key=c.get)

    def _why_flagged(self, issue):
        o = issue["original"]
        d = issue["detection"]
        if issue["kind"] == "non-word":
            s = (f"'{o}' is not in the {len(self.chk.vocab):,}-word dictionary and is not a recognised abbreviation, "
                 f"domain term or proper noun, so it is treated as a non-word spelling error.")
            if d.get("capitalised_sentence_initial"):
                s += " It is capitalised at the start of a sentence, so it could be a name; stronger evidence was required."
            return s
        alt = d["strongest_alternative"]
        orow = issue["original_row"]
        return (f"'{o}' is a valid English word, but in this sentence the language model finds '{alt}' "
                f"{d['context_gain']:.1f} log-units more likely than '{o}' (threshold {issue['thresholds']['rw_tau']}); "
                f"'{alt}' is supported by {self._support(issue, alt)} corpus occurrences of its neighbouring n-grams, "
                f"'{o}' by {orow['ctx_support']}.")

    @staticmethod
    def _support(issue, word):
        for r in issue["candidates"]:
            if r["word"] == word:
                return r["ctx_support"]
        return 0

    # ---------------------------------------------------------------- strategy 1
    def explain_lexical(self, issue):
        alts = self.alternatives(issue)
        claims = {"strategy": 1, "recommended": issue["recommended"], "top_candidate": None, "status": issue["status"],
                  "primary_factor": "lex", "edit_claims": [], "count_claims": [], "neighbor_words_cited": [],
                  "states_uncertainty": False, "discriminates": False}
        parts = [self._why_flagged(issue)]
        if not alts:
            parts.append("No dictionary word within the allowed edit distance was found, so the word is kept unchanged.")
            claims["states_uncertainty"] = True
            return {"text": " ".join(parts), "claims": claims}
        top = alts[0]
        claims["top_candidate"] = top["word"]
        claims["edit_claims"].append({"from": issue["original"].lower(), "to": top["word"], "ops": top["edit_ops"],
                                      "phon_sim": top["phon_sim"], "phon_kind": top["phon_kind"]})
        verb = "suggested" if issue["status"] == "auto_correct" else "the closest match"
        parts.append(f"'{top['word']}' is {verb}: it is {top['edit_count']} edit(s) away ({_fmt_ops(top['edit_ops'])}), "
                     f"spelling similarity {top['lex']:.2f}"
                     + (", and it sounds identical." if top["phon_kind"] == "homophone" else
                        f", phonetic similarity {top['phon_sim']:.2f}."))
        ties = [r for r in alts[1:] if abs(r["lex"] - top["lex"]) <= 0.05]
        if ties:
            names = ", ".join(f"'{r['word']}' ({r['lex']:.2f})" for r in ties[:3])
            parts.append(f"Other candidates are equally close in spelling: {names}; spelling alone cannot separate them.")
            claims["states_uncertainty"] = True
        else:
            claims["discriminates"] = True
            if len(alts) > 1:
                r = alts[1]
                parts.append(f"The next best, '{r['word']}', is less similar ({r['lex']:.2f}).")
        if issue["status"] != "auto_correct":
            parts.append("The original word was kept because the system is not confident enough to change it.")
            claims["states_uncertainty"] = True
        return {"text": " ".join(parts), "claims": claims}

    # ---------------------------------------------------------------- strategy 2
    def explain_contextual(self, issue):
        alts = self.alternatives(issue)
        claims = {"strategy": 2, "recommended": issue["recommended"], "top_candidate": None, "status": issue["status"],
                  "primary_factor": None, "edit_claims": [], "count_claims": [], "neighbor_words_cited": [],
                  "states_uncertainty": False, "discriminates": False}
        parts = [self._why_flagged(issue)]
        if not alts:
            parts.append("No candidate was found, so the word is kept; this may be a technical term or a name. "
                         "Confidence: low.")
            claims["states_uncertainty"] = True
            claims["primary_factor"] = "lex"
            return {"text": " ".join(parts), "claims": claims}
        top = alts[0]
        runner = alts[1] if len(alts) > 1 else None
        claims["top_candidate"] = top["word"]
        claims["edit_claims"].append({"from": issue["original"].lower(), "to": top["word"], "ops": top["edit_ops"],
                                      "phon_sim": top["phon_sim"], "phon_kind": top["phon_kind"]})
        ev = top["ctx_evidence"]
        left, right = issue["context"]["left"], issue["context"]["right"]
        # --- linguistic / contextual evidence for the top candidate
        evid = []
        for key in ("bigram_left", "bigram_right"):
            txt, n = _ngram(ev, key)
            evid.append(f"\u2018{txt}\u2019 occurs {n} times")
            claims["count_claims"].append({"ngram": ev[key]["ngram"], "count": n})
        for w in (left[-1:] + right[:1]):
            if w and w not in ("<unk>",):
                claims["neighbor_words_cited"].append(w)
        parts.append(f"Spelling: '{top['word']}' is {top['edit_count']} edit(s) from '{issue['original']}' "
                     f"({_fmt_ops(top['edit_ops'])}; similarity {top['lex']:.2f}). "
                     f"Context: in the reference corpus " + " and ".join(evid) + f" (context score {top['ctx']:.2f}).")
        contrib = self.contributions(issue)
        if runner and contrib:
            primary = self.decisive_factor(issue)
            claims["primary_factor"] = primary
            rev = runner["ctx_evidence"]
            rtxt = []
            for key in ("bigram_left", "bigram_right"):
                txt, n = _ngram(rev, key)
                rtxt.append(f"\u2018{txt}\u2019 {n}\u00d7")
                claims["count_claims"].append({"ngram": rev[key]["ngram"], "count": n})
            parts.append(f"Versus '{runner['word']}' (spelling {runner['lex']:.2f}, context {runner['ctx']:.2f}; "
                         + ", ".join(rtxt) + f"): the ranking score favours '{top['word']}' by "
                         f"{top['S'] - runner['S']:.2f} log-odds, of which "
                         + ", ".join(f"{FACTOR_NAME[f]} {contrib[f]:+.2f}" for f in FACTORS)
                         + f". The deciding factor is {FACTOR_NAME[primary]}.")
            lex_only = self.chk.rerank_without(issue, ["ctx"])[0][1]
            ctx_only = self.chk.rerank_without(issue, ["lex", "prior"])[0][1]
            if lex_only != top["word"]:
                parts.append(f"Counterfactual: if only spelling and frequency were used, '{lex_only}' would be chosen instead; "
                             f"the context changes the decision.")
            elif abs(top["lex"] - runner["lex"]) <= 0.05:
                parts.append(f"'{top['word']}' and '{runner['word']}' are equally close in spelling "
                             f"({top['lex']:.2f} vs {runner['lex']:.2f}); only the context separates them.")
            if ctx_only != top["word"]:
                parts.append(f"Context alone would prefer '{ctx_only}', so spelling similarity was needed to choose.")
            claims["discriminates"] = abs(contrib["ctx"]) > 0.3 or abs(contrib["lex"]) > 0.3
            claims["counterfactual_lex_only"] = lex_only
            claims["counterfactual_ctx_only"] = ctx_only
        else:
            claims["primary_factor"] = "lex"
            claims["discriminates"] = True
            parts.append(f"'{top['word']}' is the only candidate within the allowed edit distance.")
        # --- uncertainty / retention
        conf = confidence_label(issue)
        if issue["status"] == "auto_correct":
            parts.append(f"Confidence: {conf} (posterior {top['final']:.2f}, margin {issue.get('margin')}).")
        else:
            claims["states_uncertainty"] = True
            why = {"low_score": "the best candidate's posterior is below the threshold "
                                f"({issue['thresholds'].get('theta_min')})",
                   "small_margin": "the best two candidates are too close "
                                   f"(margin {issue.get('margin')} < {issue['thresholds'].get('delta')})",
                   "no_contextual_evidence": "the sentence gives no usable contextual evidence",
                   "weak_contextual_evidence": "the contextual evidence is weaker than the auto-correction threshold",
                   "possible_proper_noun": "the word may be a proper noun",
                   "lexical_vs_context_disagreement": "spelling and context point to different words",
                   "no_candidate": "no candidate was found"}
            rs = "; ".join(why.get(r, r) for r in issue["uncertainty_reasons"]) or "evidence is insufficient"
            parts.append(f"The original word was KEPT and '{top['word']}' is only a suggestion because {rs}. "
                         f"Confidence: {conf}. Please check the intended meaning.")
        return {"text": " ".join(parts), "claims": claims}

    def explain(self, issue, strategy=2):
        return self.explain_contextual(issue) if strategy == 2 else self.explain_lexical(issue)
