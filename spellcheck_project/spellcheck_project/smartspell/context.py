"""
Contextual model: interpolated trigram/bigram/unigram language model over ~4.6M words.

Contextual evidence for a candidate word w placed at a position with neighbours (l2 l1 _ r1 r2) is the
**log-likelihood lift** of the window:

    lift(w) =  [log P(w | l2,l1)  - log P(w)]            (how much the left context favours w)
             + [log P(r1 | l1,w)  - log P(r1)]            (how much w favours the next word)
             + [log P(r2 | w,r1)  - log P(r2)]

Subtracting log P(.) (the unigram prior) makes the score purely *contextual* (no double counting with
the separate frequency-prior feature) and makes it degrade gracefully: if the neighbourhood was never
observed, every candidate gets the same (back-off) lift, so context does not influence the ranking.
Neighbours that are out-of-vocabulary (e.g. another misspelling) are skipped instead of penalising
the candidates unfairly.
"""
import math

BOS, EOS, NUM = "<s>", "</s>", "<num>"


class NGramLM:
    def __init__(self, c1, c2, c3, ntok, lambdas=(0.15, 0.35, 0.50)):
        self.c1, self.c2, self.c3 = c1, c2, c3
        self.N = ntok
        self.V = len(c1)
        self.l1, self.l2, self.l3 = lambdas
        self.starts = max(1, sum(v for (a, b), v in c2.items() if a == BOS))

    # ---- raw counts (used by the explanation module as verifiable evidence) ----
    def count_uni(self, w):
        return self.c1.get(w, 0)

    def count_bi(self, a, b):
        return self.c2.get((a, b), 0)

    def count_tri(self, a, b, c):
        return self.c3.get((a, b, c), 0)

    def known(self, w):
        return w in self.c1 or w in (BOS, EOS)

    # ---- probabilities ----
    def p_uni(self, w):
        return (self.c1.get(w, 0) + 0.5) / (self.N + 0.5 * self.V)

    def p(self, w, h2, h1):
        """Interpolated P(w | h2, h1) = (l1*P1 + l2*P2 + l3*P3) / (sum of the weights of the orders whose
        context was actually observed).  Unseen higher-order contexts therefore back off gracefully."""
        p = self.l1 * self.p_uni(w)
        wsum = self.l1
        ctx1 = self.starts if h1 == BOS else self.c1.get(h1, 0)
        if ctx1 > 0:
            p += self.l2 * self.c2.get((h1, w), 0) / ctx1
            wsum += self.l2
        ctx2 = self.starts if (h2 == BOS and h1 == BOS) else self.c2.get((h2, h1), 0)
        if ctx2 > 0:
            p += self.l3 * self.c3.get((h2, h1, w), 0) / ctx2
            wsum += self.l3
        return p / wsum

    # ---- window lift ----
    def lift(self, w, left, right):
        """left = tokens before the target (nearest last); right = tokens after (nearest first)."""
        l1 = left[-1] if left else BOS
        l2 = left[-2] if len(left) > 1 else BOS
        r1 = right[0] if right else EOS
        r2 = right[1] if len(right) > 1 else EOS
        parts = {"left": math.log(self.p(w, l2, l1)) - math.log(self.p_uni(w)), "right1": 0.0, "right2": 0.0}
        if r1 == EOS or self.known(r1):
            parts["right1"] = math.log(self.p(r1, l1, w)) - math.log(self._base(r1))
            if r1 != EOS and (r2 == EOS or self.known(r2)):
                parts["right2"] = math.log(self.p(r2, w, r1)) - math.log(self._base(r2))
        return sum(parts.values()), parts

    def _base(self, w):
        return self._eos_p() if w == EOS else self.p_uni(w)

    def _eos_p(self):
        return self.c1.get(EOS, 1) / self.N

    def evidence(self, w, left, right):
        """Observed corpus counts of the bigrams/trigrams that connect `w` with its neighbours."""
        l1 = left[-1] if left else BOS
        l2 = left[-2] if len(left) > 1 else BOS
        r1 = right[0] if right else EOS
        r2 = right[1] if len(right) > 1 else EOS
        return {
            "bigram_left": {"ngram": (l1, w), "count": self.count_bi(l1, w)},
            "bigram_right": {"ngram": (w, r1), "count": self.count_bi(w, r1)},
            "trigram_left": {"ngram": (l2, l1, w), "count": self.count_tri(l2, l1, w)},
            "trigram_mid": {"ngram": (l1, w, r1), "count": self.count_tri(l1, w, r1)},
            "trigram_right": {"ngram": (w, r1, r2), "count": self.count_tri(w, r1, r2)},
            "unigram": {"ngram": (w,), "count": self.count_uni(w)},
        }

    @staticmethod
    def total_support(ev):
        """Number of corpus occurrences of the n-grams that link the word to its context (excl. unigram)."""
        return sum(v["count"] for k, v in ev.items() if k != "unigram")
