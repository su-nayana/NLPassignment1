"""
Language resources: vocabulary, unigram/bigram/trigram counts, CMU pronunciations.

Everything is built ONCE by `python build_resources.py` and cached in cache/resources.pkl.

Resources used (all free, see README / report references):
  * NLTK corpora  : brown, reuters, webtext, movie_reviews, inaugural, state_union  -> n-gram LM
  * NLTK words    : Webster-style word list                                          -> vocabulary filter
  * NLTK names    : first-name gazetteer                                             -> proper-noun check
  * NLTK cmudict  : CMU Pronouncing Dictionary                                       -> phonetic / homophone info
  * wordfreq      : Zipf word frequencies                                            -> unigram prior + vocab filter
"""
import os
import pickle
import re
from collections import Counter

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache", "resources.pkl")
ALPHA = re.compile(r"^[a-z]+$")

# Very short words are a major source of junk in frequency lists ("ur", "ab", "tx"),
# so for length <= 2 we use an explicit whitelist of genuine English words.
SHORT_WORDS = set("""a i am an as at be by do go he if in is it me my no of oh on or so to up us we ox ok
ah ha hi yo ye pa ma id ad""".split())
CONTRACTIONS = set("""don't doesn't didn't isn't aren't wasn't weren't won't wouldn't couldn't shouldn't can't
cannot haven't hasn't hadn't i'm i've i'll i'd you're you've you'll you'd he's she's it's we're we've we'll
they're they've they'll that's there's here's what's who's let's o'clock ma'am y'all""".split())


def _corpus_sentences():
    """Yield lists of lower-cased word tokens, one list per sentence."""
    from nltk.corpus import brown, reuters, webtext, movie_reviews, inaugural, state_union
    for corp in (brown, reuters, webtext, movie_reviews, inaugural, state_union):
        for sent in corp.sents():
            toks = []
            for t in sent:
                t = t.lower()
                if ALPHA.match(t):
                    toks.append(t)
                elif re.match(r"^[a-z]+'[a-z]+$", t):
                    toks.append(t)
                elif re.match(r"^\d+([.,]\d+)*$", t):
                    toks.append("<num>")
                # all other punctuation is dropped (commas etc.); sentence ends are implicit
            if len(toks) >= 2:
                yield toks


def build_resources(verbose=True):
    import nltk
    from wordfreq import zipf_frequency, top_n_list
    for pkg in ("punkt_tab", "brown", "reuters", "webtext", "movie_reviews", "inaugural", "state_union",
                "words", "names", "cmudict"):
        nltk.download(pkg, quiet=True)
    from nltk.corpus import words as nltk_words, names as nltk_names, cmudict

    c1, c2, c3 = Counter(), Counter(), Counter()
    ntok = 0
    for toks in _corpus_sentences():
        seq = ["<s>", "<s>"] + toks + ["</s>"]
        ntok += len(toks)
        for i in range(2, len(seq)):
            c1[seq[i]] += 1
            c2[(seq[i - 1], seq[i])] += 1
            c3[(seq[i - 2], seq[i - 1], seq[i])] += 1
        c2[("<s>", toks[0])] += 0  # (bigram with <s> handled above through seq)
    if verbose:
        print(f"corpus tokens: {ntok:,}  unigrams: {len(c1):,} bigrams: {len(c2):,} trigrams: {len(c3):,}")
    # prune singleton trigrams to keep the cache small (their contribution is mostly noise)
    c3 = Counter({k: v for k, v in c3.items() if v >= 2})
    # bigram prefix sums are needed for conditional probabilities; c1 serves as the bigram context count
    # (every token is followed by another token or </s>), the trigram context is the bigram count.

    nw = {w.lower() for w in nltk_words.words()}
    vocab = {}
    for w in top_n_list("en", 150000):
        if not ALPHA.match(w):
            continue
        z = zipf_frequency(w, "en")
        if z < 2.3:
            continue
        if len(w) <= 2:
            if w in SHORT_WORDS:
                vocab[w] = z
            continue
        # accept if (a) reasonably frequent AND attested in a clean word list / the corpora
        # (inflections such as "running" are attested in the corpora), or (b) rarer but well attested in corpora
        if (z >= 3.0 and (w in nw or c1.get(w, 0) >= 3)) or (z >= 2.5 and c1.get(w, 0) >= 15):
            vocab[w] = z
    for w in SHORT_WORDS | CONTRACTIONS:
        vocab[w] = max(zipf_frequency(w.replace("'", ""), "en"), 3.5)

    # purge notorious misspellings that leaked in from noisy web-text corpora
    bl_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "known_misspellings.txt")
    if os.path.exists(bl_path):
        for line in open(bl_path):
            if line.startswith("#"):
                continue
            for w in line.split():
                vocab.pop(w, None)

    cmu = {}
    for w, prons in cmudict.dict().items():
        cmu[w] = [tuple(re.sub(r"\d", "", p) for p in pr) for pr in prons]

    names = {n.lower() for n in nltk_names.words()}
    res = {"c1": dict(c1), "c2": dict(c2), "c3": dict(c3), "ntok": ntok,
           "vocab": vocab, "cmu": cmu, "names": names}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    if verbose:
        print(f"vocabulary: {len(vocab):,} words; cached to {CACHE}")
    return res


def load_resources():
    if not os.path.exists(CACHE):
        return build_resources()
    with open(CACHE, "rb") as f:
        return pickle.load(f)
