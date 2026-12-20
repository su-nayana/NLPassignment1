"""
Lexical (spelling-level) similarity.

* Weighted Damerau-Levenshtein (optimal string alignment) with a back-trace, so every distance
  comes with the explicit edit operations (insertion / deletion / substitution / transposition).
  The operations are re-used verbatim by the explanation module.
* Cost model (justified in the report):
    insertion = deletion = 1.0
    substitution = 1.0, but 0.7 for QWERTY-adjacent keys (slips of the finger) and 0.8 for vowel<->vowel
                   (typical "cognitive" vowel confusions: e/i, a/e ...)
    transposition of adjacent letters = 0.5  (a very frequent typing error - 'teh', 'recieve' - far cheaper than 2 edits)
* Phonetic similarity: identical CMU pronunciation (true homophones) = 1.0, otherwise a normalised
  Levenshtein similarity between Double-Metaphone-like keys (jellyfish.metaphone).
"""
from functools import lru_cache
import jellyfish

INS = DEL = 1.0
SUB = 1.0
SUB_ADJ = 0.7
SUB_VOWEL = 0.8
TRANS = 0.5

_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_POS = {c: (r, i) for r, row in enumerate(_ROWS) for i, c in enumerate(row)}
VOWELS = set("aeiou")


def keyboard_adjacent(a, b):
    if a not in _POS or b not in _POS:
        return False
    (r1, c1), (r2, c2) = _POS[a], _POS[b]
    return abs(r1 - r2) <= 1 and abs(c1 - c2) <= 1


def sub_cost(a, b):
    if keyboard_adjacent(a, b):
        return SUB_ADJ
    if a in VOWELS and b in VOWELS:
        return SUB_VOWEL
    return SUB


@lru_cache(maxsize=200000)
def align(a, b):
    """Return (weighted_cost, ops). ops is a tuple of dicts:
       {'op': 'insert'|'delete'|'substitute'|'transpose', 'pos': index in `a`, 'from': str, 'to': str}"""
    n, m = len(a), len(b)
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0], B[i][0] = i * DEL, "del"
    for j in range(1, m + 1):
        D[0][j], B[0][j] = j * INS, "ins"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                best, how = D[i - 1][j - 1], "match"
            else:
                best, how = D[i - 1][j - 1] + sub_cost(a[i - 1], b[j - 1]), "sub"
            c = D[i - 1][j] + DEL
            if c < best:
                best, how = c, "del"
            c = D[i][j - 1] + INS
            if c < best:
                best, how = c, "ins"
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1] and a[i - 1] != b[j - 1]:
                c = D[i - 2][j - 2] + TRANS
                if c < best:
                    best, how = c, "trans"
            D[i][j], B[i][j] = best, how
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        how = B[i][j]
        if how == "match":
            i, j = i - 1, j - 1
        elif how == "sub":
            ops.append({"op": "substitute", "pos": i - 1, "from": a[i - 1], "to": b[j - 1]})
            i, j = i - 1, j - 1
        elif how == "del":
            ops.append({"op": "delete", "pos": i - 1, "from": a[i - 1], "to": ""})
            i -= 1
        elif how == "ins":
            ops.append({"op": "insert", "pos": i, "from": "", "to": b[j - 1]})
            j -= 1
        elif how == "trans":
            ops.append({"op": "transpose", "pos": i - 2, "from": a[i - 2:i], "to": b[j - 2:j]})
            i, j = i - 2, j - 2
    ops.reverse()
    return D[n][m], tuple(tuple(sorted(o.items())) for o in ops)


def edit_ops(a, b):
    cost, ops = align(a, b)
    return cost, [dict(o) for o in ops]


def apply_ops(a, ops):
    """Apply an edit script (from `edit_ops`) to `a`; used by the explanation verifier."""
    s = list(a)
    # apply from right to left so indexes stay valid
    for o in sorted(ops, key=lambda o: (o["pos"], 0), reverse=True):
        p = o["pos"]
        if o["op"] == "substitute":
            s[p] = o["to"]
        elif o["op"] == "delete":
            del s[p]
        elif o["op"] == "insert":
            s.insert(p, o["to"])
        elif o["op"] == "transpose":
            s[p:p + 2] = list(o["to"])
    return "".join(s)


def edit_similarity(a, b):
    cost, _ = align(a, b)
    return max(0.0, 1.0 - cost / max(len(a), len(b)))


def describe_op(o, a=None):
    if o["op"] == "substitute":
        return f"substitute '{o['from']}' with '{o['to']}'"
    if o["op"] == "delete":
        return f"delete '{o['from']}'"
    if o["op"] == "insert":
        return f"insert '{o['to']}'"
    return f"swap the adjacent letters '{o['from']}' -> '{o['to']}'"


@lru_cache(maxsize=100000)
def metaphone(w):
    try:
        return jellyfish.metaphone(w)
    except Exception:
        return w


class Phonetics:
    def __init__(self, cmu):
        self.cmu = cmu
        self.by_pron = {}
        for w, prons in cmu.items():
            for p in prons:
                self.by_pron.setdefault(p, set()).add(w)

    def homophones(self, w):
        out = set()
        for p in self.cmu.get(w, []):
            out |= self.by_pron.get(p, set())
        out.discard(w)
        return out

    def similarity(self, a, b):
        """1.0 for identical CMU pronunciation, else normalised metaphone-key Levenshtein similarity."""
        pa, pb = self.cmu.get(a), self.cmu.get(b)
        if pa and pb and set(pa) & set(pb):
            return 1.0, "homophone"
        ma, mb = metaphone(a), metaphone(b)
        if ma == mb:
            return 1.0, "same_metaphone"
        d = jellyfish.levenshtein_distance(ma, mb)
        return max(0.0, 1.0 - d / max(len(ma), len(mb), 1)), "metaphone_sim"
