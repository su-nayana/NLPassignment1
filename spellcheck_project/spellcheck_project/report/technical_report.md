---
title: "Intelligent Spell Checker with Explainable Correction Mechanism"
subtitle: "NLP Applications – Assignment 1 – Problem Statement 3 (Task A and Task B) – Technical Report"
---

> **Items to complete before submission.** Two things could not be produced in the build environment and are marked in the text as *[TO COMPLETE]*: (i) browser screenshots (Section 9, guide in `screenshots/SCREENSHOTS.md`) and (ii) the test of two existing writing-assistance products (Section 6.4, protocol and template in `results/external_products_template.csv`). Everything else, including every number below, was produced by the scripts in `experiments/` and can be regenerated (README, Section 2).

# 1. Introduction and scope

Dictionary-based spell checkers flag unknown strings and replace them with the most frequent nearby word. They cannot (a) detect *real-word* errors such as *"I will sea you"*, (b) choose between equally close candidates such as *wether → weather / whether*, (c) recognise names and technical terms, or (d) say *why* a correction was chosen or *how sure* they are. This work builds a web-based checker that addresses (a)–(c) (Task A) and adds an evidence-based explanation and uncertainty layer (d) together with an experimental study of its limits and a proposed enhanced architecture (Task B).

**Contributions.** (1) A hybrid detector/ranker combining Damerau edit distance, phonetic similarity, an n-gram language model and a frequency prior in a *log-linear noisy-channel* score, with an explicit abstention rule. (2) An explanation component whose every statement is generated from the real score record and is machine-verifiable. (3) Labelled datasets (48 + 28 + 34 development sentences, 8 perturbation pairs), metrics, baselines and ablations. (4) A failure analysis that exposes where the system, and its explanations, can mislead, and an enhanced architecture that responds to those findings.

# 2. System overview and reproducibility

![Implemented system: browser (HTML/JS), Flask API, spell-checking core, resources and explainer.](figures/system.png){width=95%}

* **Frontend** (`static/`): HTML + JavaScript. Multi-sentence input; highlighted errors; click a word to see candidates with *lexical*, *contextual*, *prior* and *final* scores; accept, reject or pick an alternative; original and corrected text side by side; explanation strategy toggle; thumbs up/down on explanations.
* **Backend** (`app.py`): Flask; `/api/check`, `/api/finalize` (prints *original* and *corrected* text in the terminal), `/api/feedback` (writes `data/feedback.jsonl`).
* **Core** (`smartspell/`): `checker.py`, `lexical.py`, `context.py`, `resources.py`, `baseline.py`, `explain.py`.
* **Virtual-lab execution.** `pip install -r requirements.txt`, `python build_resources.py` (one-time: downloads NLTK corpora and builds the cache), `python app.py`. Every experiment is a script (README §2). Typical latency: 0.1–0.2 s for a short paragraph on CPU.

**Resources and libraries.** NLTK corpora (Brown, Reuters, Webtext, Movie Reviews, Inaugural, State of the Union; 4.61 M tokens), NLTK *words*, *names* and the CMU Pronouncing Dictionary, `wordfreq` (Zipf frequencies), `jellyfish` (Metaphone), Flask, NumPy/pandas/matplotlib. `pyspellchecker` is used **only** as an external comparison baseline; it is not part of the proposed system, and no existing spell-checking application is invoked for detection, candidate generation or ranking.

# 3. Task A – Methodology

## 3.1 Pipeline

1. **Tokenisation and sentence segmentation** (regex; apostrophes kept inside words; `. ! ?` end sentences).
2. **Token classification**: *skip* (punctuation, numbers), *abbreviation* (ALL-CAPS, e.g. NLP, ECG), *camelCase* (PyTorch, TensorFlow), *domain term* (`data/domain_terms.txt`, 118 entries incl. titles such as "Dr"), *proper noun* (capitalised and not sentence-initial, or in the NLTK names list when capitalised), *inflection/possessive* (light morphology, see below), *known word* (vocabulary of 25,960 words) and *non-word*.
3. **Detection**
   * *Non-words*: not in the vocabulary and not protected by step 2. The vocabulary combines `wordfreq` (Zipf ≥ 3.0, or ≥ 2.5 with ≥ 15 corpus occurrences) with attestation in a clean word list or the corpora, a whitelist for 1–2-letter words and a list of notorious misspellings purged from the web-text corpora.
   * *Real-words*: every known word that has confusable alternatives (curated confusion sets, CMU homophones, or very frequent edit-1 neighbours) is re-scored in its context. It is flagged only if an alternative's window log-probability exceeds the original's by at least τ = 6.0 nats **and** the alternative's context n-grams occur ≥ 2 times in the corpus.
4. **Candidate generation** (`generate_candidates`): all dictionary words within Damerau–Levenshtein distance 1 (insertion, deletion, substitution, transposition) and, for non-words, distance 2; words sharing the Metaphone key; for real-words also homophones and confusion-set members. Candidates costlier than 2.4 edit units are dropped; the 10 best by lexical score are kept.
5. **Ranking** (3.2) and **decision** (3.3).
6. **Two-pass contexts.** In sentences with several errors the first pass fixes each non-word to its best candidate; the second pass scores every word with the *repaired* neighbours, so one error does not corrupt the context of the next (neighbours that remain unknown are skipped instead of penalising candidates).

**Light morphology.** Regular inflections and possessives of known stems (*friend's, wagged, studies*) are accepted, but only if the inflected form is attested in the frequency data, short CVC stems must double (*runing* is rejected, *running* accepted) and e-drop parses need a frequent stem. This prevents typical typos (*submited, realy*) from being waved through as "valid inflections" – a failure observed and fixed during development.

## 3.2 Candidate ranking: log-linear noisy-channel model

For a flagged word *w* with candidate set *C* and sentence window (two words left, two right):

$$S(c)=a\cdot \text{lex}(w,c)+b\cdot \log P(\text{window}\mid c)+g\cdot \text{prior}(c),\qquad \text{final}(c)=\frac{e^{S(c)}}{\sum_{c'\in C}e^{S(c')}}$$

* **Lexical similarity** $\text{lex}=0.7\,\text{es}+0.3\,\text{ps}$. $\text{es}=(1-\text{cost}/\max(|w|,|c|))^2$ with *cost* from a **weighted Damerau–Levenshtein** alignment: insertion = deletion = 1, substitution = 1 (0.7 for QWERTY-adjacent keys, 0.8 vowel↔vowel), **transposition = 0.5**. The back-trace returns the explicit edit script (so *teh→the* is "swap the adjacent letters", *wether→weather* is "insert a"). $\text{ps}$ = 1 for identical CMU pronunciation (true homophones) or identical Metaphone key, otherwise a normalised Levenshtein similarity of the Metaphone keys.
* **Contextual score** $\log P(\text{window}\mid c)=\log P(c\mid l_2,l_1)+\log P(r_1\mid l_1,c)+\log P(r_2\mid c,r_1)$ from an interpolated trigram/bigram/unigram model ($\lambda=0.5/0.35/0.15$, weight of unseen orders redistributed). The per-candidate "**contextual relevance**" shown to the user is the softmax of $b\cdot\log P$ alone.
* **Prior** = scaled Zipf frequency of the candidate.
* Because the model is log-linear, each factor contributes an **additive amount of log-odds** to the margin between two candidates. This is what makes the explanation in Section 5 exact rather than approximate.

## 3.3 Decision rule and abstention (retaining the original word)

*Non-words*: auto-correct only if the top candidate's posterior ≥ 0.5 **and** it leads the runner-up by ≥ 0.2; for a capitalised unknown word at the start of a sentence the threshold is raised by 0.15 and it must be 1 edit away (otherwise it is treated as a probable name and left alone). *Real-words*: a word is flagged if the best alternative's context gain is ≥ 6.0 nats and its n-grams occur ≥ 2 times; it is changed automatically only if the support is additionally ≥ 20 occurrences and the winner leads the runner-up alternative by ≥ 0.2 posterior, otherwise it is flagged *uncertain* and kept. Otherwise the **original is retained** and the candidates are listed as suggestions with the reasons (`low_score`, `small_margin`, `possible_proper_noun`, `weak_contextual_evidence`, `no_candidate`, …).

## 3.4 Justification of techniques, representations and parameters

| Design choice | Why |
|---|---|
| Damerau edit distance with keyboard/vowel/transposition weights | Covers all four required error types and is the standard error model (Damerau 1964; Kernighan et al. 1990). Weighting makes *teh→the* beat *teh→ten*; the unweighted version chose *ten* in development. |
| Phonetic similarity (CMU + Metaphone) | Cognitive errors (*bord, wiet, threw*) are not close in edit distance but sound identical; also provides homophones for real-word errors. |
| Interpolated trigram LM on 4.6 M words | Needs no internet or GPU, is fast, and – decisive for Task B – its evidence (n-gram counts with the actual neighbouring words) is *verifiable* by anyone. Contextual neural models (BERT masked LM) give better semantics but are harder to explain faithfully and cannot be downloaded in many labs; they are discussed as an extension (Section 6.2). |
| Log-linear (noisy-channel) combination | The first design, a *linear mix of 0–1 scores* with a softmax-normalised context score, was dominated by word frequency (*for* beat *before*, *the* beat *their*) and reached only 0.55–0.65 correction accuracy on the dev set. Adding log-scores in a noisy-channel model raised dev accuracy to 0.84 and makes contributions additive. |
| Prior weight g = 0 | $\log P(\text{window}\mid c)$ already contains the unigram term; a separate prior double-counts frequency (the tuner confirmed this). The feature is kept in the record and in the explanation (always +0.00). |
| Abstention thresholds | Protects "retain the original word when evidence is insufficient"; evaluated on undeterminable-intent sentences (Section 6). |

**Parameter selection.** Parameters were tuned by coordinate descent on a **separate development set** (34 sentences, disjoint from both evaluation sets) with objective $0.35\,F_1+0.65\,\text{CorrAcc}-4\,\text{FCR}+0.25\,\text{AbstentionRate}$ (a wrong change is penalised far more than a missed error). An earlier unconstrained search with the linear score drove the context weight to its minimum, i.e. it tuned the context away on a very small set; the grid was therefore constrained to keep context influential. Final values: $a=14$, $b=0.3$, $g=0$, α(edit share)=0.7, edit power 2, θ=0.5, δ=0.2, real-word τ=6.0 / auto 6.0, minimum support 2 / auto 20, K=10, max cost 2.4 (full log in `results/tuning_log.json`). Dev-set result: $F_1$ 0.957, correction accuracy 0.839, FCR 0.

# 4. Task A – Evaluation

## 4.1 Dataset and metrics

`data/eval_taskA.json`: **48 sentences, 48 erroneous tokens, 313 correct tokens**, 8 sentences in each of six categories: non-word errors (insertion, deletion, substitution, transposition), real-word contextual errors, multiple errors per sentence (21 error tokens), ambiguous candidates, proper nouns/domain terms, and correct sentences. Each item stores the input, the gold sentence, the error tokens and the acceptable corrections (e.g. *ther → their/her*).

Metrics (token level, exactly as implemented in `experiments/metrics.py`). An *error token* differs from the gold token; a token is *flagged* if the system reports it (even if it only suggests); *changed* if the output differs from the input.

* Detection precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2PR/(P+R), where TP = flagged error tokens, FP = flagged correct tokens, FN = unflagged error tokens.
* **Correction accuracy** = error tokens whose *final output* is an acceptable correction / error tokens.
* **False correction rate (FCR)** = correct tokens that were *changed* / correct tokens. **False-alarm rate** = correct tokens flagged / correct tokens.
* Sentence preservation = share of correct sentences returned unchanged.

**Compared systems.** (1) *Dictionary + edit distance* (Norvig-style, same vocabulary): non-word if absent from the dictionary, distance-1 else distance-2 candidates, most frequent wins, always corrects, no context, no name/term protection. (2) *pyspellchecker* library. (3) The proposed system.

## 4.2 Results

![Task A: detection F1, correction accuracy and false-correction rate.](figures/taskA_comparison.png){width=95%}

| System | Precision | Recall | F1 | Correction acc. | False-correction rate | False-alarm rate | Sentence preservation |
|---|---|---|---|---|---|---|---|
| Dictionary + edit distance | 0.755 | 0.771 | 0.763 | 0.646 | 0.0192 | 0.0383 | 0.846 |
| pyspellchecker (library) | 0.822 | 0.771 | 0.796 | 0.604 | 0.0192 | 0.0256 | 0.846 |
| **Proposed** | **0.956** | **0.896** | **0.925** | **0.771** | **0.0000** | **0.0064** | **1.000** |

Counts (proposed): TP 43, FP 2, FN 5 (baseline: TP 37, FP 12, FN 11).

**By category (proposed vs. dictionary + edit-distance baseline).**

| Category | Error tokens | Baseline F1 / corr. acc. | Proposed F1 / corr. acc. |
|---|---|---|---|
| Non-word errors | 8 | 1.00 / 1.00 | 1.00 / 1.00 |
| Real-word errors | 8 | 0.00 / 0.00 | 0.67 / 0.50 |
| Multiple errors | 21 | 0.98 / 0.95 | 1.00 / 0.86 |
| Ambiguous candidates | 8 | 0.86 / 0.13 | 1.00 / 0.75 |
| Proper nouns / domain terms | 3 | 0.33 / 0.67 (FCR 10.7 %) | 0.57 / 0.33 (FCR 0) |
| Correct sentences | 0 | flags/changes none | flags none |

**Reading the results.** Isolated non-words are easy and the baseline is equally good there; the gains come from (i) *context for ambiguous candidates* (corr. accuracy 0.13 → 0.75: the baseline always picks the most frequent word, so *wether* becomes *weather* even in *"know wether he will come"*), (ii) *real-word detection* (0 → 4 of 8 recovered), and (iii) *not touching correct words* (FCR 1.9 % → 0 %; names and terms such as *Hyderabad, PyTorch, paracetamol* survive). The proposed system's lower correction accuracy on the multi-error and proper-noun categories comes from deliberate abstention (see ablation).

**Ablation of the proposed system** (same data):

| Variant | F1 | Corr. acc. | FCR |
|---|---|---|---|
| Full system | 0.925 | 0.771 | 0.000 |
| − contextual evidence (no context ranking, no real-word detection) | 0.837 | 0.500 | 0.000 |
| − real-word detection | 0.837 | 0.625 | 0.000 |
| − abstention (always correct) | 0.925 | 0.833 | 0.000 |
| − phonetic similarity | 0.925 | 0.771 | 0.000 |
| − domain lexicon | 0.878 | 0.771 | 0.000 |

Context is the largest single contributor (−0.27 accuracy without it). Switching abstention off *increases* accuracy on this set (+0.06) without any false correction here; abstention is therefore a deliberate safety/accuracy trade-off, justified by Task B where it is what prevents unjustified corrections on undeterminable inputs. Phonetic similarity has no measurable effect on Task A (the edit-distance evidence already identifies the correct word); it matters for the phonetic categories of Task B (*bord, wiet*). The domain lexicon matters for precision (F1 +0.047).

## 4.3 Failure analysis (Task A)

1. **Real-word errors missed because the language model prefers the wrong word** (*except→accept, principle, blue→blew*: context gain ≤ 0). The 4.6 M-word corpus has seen *"except my"* more often than *"accept my"*. Misses with a positive but sub-threshold gain: *to→too* (0.5 nats), *advise→advice* (2.7), *Their→They're* (3.0), *from→form* (2.1). *hear→here* is detected but the strongest alternative is *year* (gain 4.2), not *here*, and is blocked below τ = 6. Cause: sparse n-gram statistics and a deliberately high τ that buys zero false corrections.
2. **Wrong correction with high apparent support** (*inflamation → information*, auto-corrected). The right word, *inflammation*, has **0** context occurrences in the corpus, while *"the information"* has 87; the language model outweighs the better spelling (0.89 vs 0.76). Cause: out-of-corpus vocabulary is systematically disadvantaged by a count-based LM (a data-sparsity bias).
3. **Domain term typo missed** (*Kubernets → Kubernetes*). Capitalised mid-sentence words are treated as proper nouns and skipped; a misspelt capitalised technical term is therefore invisible. Cause: the proper-noun rule has no way to tell a name from a typo without a gazetteer or character-level evidence.
4. **Unnecessary flags** (*Priya, Sharma*): unknown names at a sentence start are flagged *uncertain* (original kept, so no false correction), because 1-edit candidates exist (*prima, price*). Cause: no name gazetteer beyond NLTK's first names; the system fails safe.
5. **Over-cautious abstention** (*Teh, flowrs, resuls, bote, wod* kept): correct candidates led by less than δ = 0.2 or fell below θ. For *Teh* the sentence-initial capital adds the name guard. This is the price of the abstention rule (ablation above).

# 5. Task B – Experimental investigation and explanation generation

## 5.1 Dataset and execution records

`data/eval_taskB.json`: **28 sentences (7 categories × 4)**: single obvious correction; multiple plausible candidates; correctly spelled word in an inappropriate context; phonetically similar words; domain terms and proper nouns (must not change); *undeterminable intent* (the system should flag but not change); correct sentences. Executing the Task-A application on it gives (full per-word table in `results/taskB_records.csv`, which lists original word and context, all candidates with *lexical / contextual / final* scores, recommendation and expected/acceptable corrections):

| Outcome (Task B set, 16 correctable errors + 4 undeterminable + 3 false alarms) | Count |
|---|---|
| Correct correction applied | 8 |
| Right suggestion shown, original kept (*wiet→wait, bord→board, weight→wait*) | 3 |
| Wrong correction applied (*your→you*, *threw→three*) | 2 |
| Error not detected (*principle, hear, blue* and the ambiguous *bil, ben*) | 5 |
| Appropriate abstention on undeterminable words (*pne, ses*) | 2 of 2 detected |
| False alarm: correct word flagged but kept (*Sundar, node*) | 2 |
| False alarm: correct word flagged **and changed** (*hand→and*) | 1 |

Aggregate: precision 0.833, recall 0.750, F1 0.789, correction accuracy 0.500, FCR 0.006; baseline: F1 0.526, correction accuracy 0.312, FCR 0.031. Selected records (word | candidates as *word:lexical/contextual/final* | recommendation | expected):

| Word and context | Top candidates | Recommended | Expected |
|---|---|---|---|
| *wiet* in "I need to [wiet] for the bus" | wait .55/.44/.28, wet .69/.05/.22, wit .69/.03/.15 | *wiet* (kept, uncertain) | wait |
| *wering* in "She was [wering] a red dress" | wearing .81/.54/.93, wiring .83/.01/.02 | wearing | wearing |
| *bord* in "The [bord] was covered with notes" | board .75/.18/.32, bird .78/.08/.22 | *bord* (kept, uncertain) | board |
| *threw* (real-word) in "We went [threw] the tunnel" | three .82/.09/.64, throw .79/.07/.32, through .45/.76/.03 | **three** | through |
| *your* (real-word) in "I hope [your] feeling better" | you .54/.62/.54, hour .63/.04/.10, our .54/.12/.10 (*you're* .61/.02/.06) | **you** | you're |

(The five best candidates of every flagged word, with lexical / contextual / final scores, are in the CSV; the table above shows the first three.)

## 5.2 Explanation-generation component (`smartspell/explain.py`)

The explainer receives the **decision record** produced by the checker (edit scripts, phonetic similarity, corpus n-gram counts with the neighbouring words, the additive S-decomposition, thresholds, uncertainty reasons) and fills sentences from it – there are no fixed explanation texts. It answers the five required questions:

1. *Why was the word flagged?* – non-word: not in the 25,960-word dictionary and not an abbreviation/term/name; real-word: "the language model finds *see* 11.8 log-units more likely than *sea* (threshold 6.0), supported by 123 corpus occurrences vs 1".
2. *What evidence supports the correction?* – the edit operations ("insert 'h'"), phonetic relation ("sounds identical"), and the corpus counts of the bigrams that join the candidate to its real neighbours (*"know whether" 24×, "whether he" 48×*).
3. *Why this candidate over the competitors?* – the runner-up's scores and counts, and the additive decomposition of the margin ("favours *whether* by 3.04 log-odds: spelling +0.00, context +3.04, frequency +0.00").
4. *Which factors drove the ranking?* – the largest contribution is named as *deciding factor*; a **counterfactual** is added by genuinely re-ranking without a factor ("if only spelling and frequency were used, *wither* would be chosen").
5. *When is the system uncertain?* – confidence label from posterior and margin; for retained words the original-kept sentence lists the reasons that actually triggered abstention.

**Example (Strategy 2, `wether` in "I do not know wether he will come"):** *'wether' is not in the dictionary … Spelling: 'whether' is 1 edit from 'wether' (insert 'h'; similarity 0.81). Context: 'know whether' occurs 24 times and 'whether he' 48 times (context score 0.68). Versus 'weather' (spelling 0.81, context 0.03; 'know weather' 0×, 'weather he' 2×): the ranking score favours 'whether' by 3.04 log-odds, of which spelling +0.00, context +3.04, frequency +0.00. The deciding factor is sentence context. Counterfactual: if only spelling and frequency were used, 'wither' would be chosen instead. Confidence: high.*

## 5.3 Strategy 1 (lexical) vs Strategy 2 (lexical + contextual)

**Strategy 1** explains with edit operations, edit distance, spelling/phonetic similarity and notes lexical ties. **Strategy 2** adds contextual n-gram evidence, factor contributions, the counterfactual and the uncertainty statement. Both explain the *same* final decision. To obtain enough decisions the comparison uses every explained decision in the Task B set (18) and in the pooled Task A + B sets (63 decisions, 18 of them *lexical ties*, i.e. the top-2 candidates differ by ≤ 0.05 lexical similarity).

**Evaluation criteria** (all computed automatically by `run_taskB.py::verify`):

* **Faithfulness** (two tests). *(a) Primary-factor test:* the factor the explanation names as primary must be the factor that contributes most to the margin of the winner. *(b) Ablation test:* removing the named factor and re-ranking with the real model must change the winner (a stricter necessity test). Additionally, *claim verification*: every quoted corpus count is recomputed independently from the language model and must match the text.
* **Contextual relevance**: the explanation cites corpus evidence involving real neighbouring words of that sentence.
* **Linguistic correctness**: the stated edit script, applied to the original word, really yields the candidate; the stated phonetic relation is re-derived from the CMU dictionary/Metaphone.
* **Consistency with the decision**: the named recommendation equals the system's output, and an *uncertain* decision is explicitly communicated as uncertain.
* **Discrimination in lexical ties**: when two candidates are equally close in spelling, does the explanation give a decisive reason?

![Explanation strategies compared on the pooled decisions (n = 63).](figures/taskB_strategies.png){width=90%}

| Criterion (pooled, n = 63; ties n = 18) | Strategy 1 | Strategy 2 |
|---|---|---|
| Faithfulness – primary factor is the true decisive factor | 47.6 % | 100 % |
| Faithfulness – ablating the named factor changes the winner | 33.3 % | 59.3 % |
| Claim verification (counts recomputed) | 100 % | 100 % |
| Contextual relevance | 0 % | 87.3 % |
| Linguistic correctness (edit script, phonetics) | 100 % | 100 % |
| Consistency with the decision | 100 % | 100 % |
| Discriminates competing candidates | 58.7 % | 96.8 % |
| **In lexical ties:** gives a decisive reason | **0 %** | **88.9 %** |
| **In lexical ties:** primary factor correct | **11.1 %** | **100 %** |
| Mean length (words) | 62 | 119 |

Task B set alone (n = 18; ties n = 7): primary-factor faithfulness 22.2 % vs 100 %, ablation 31.2 % vs 62.5 %, contextual relevance 0 % vs 94.4 %, ties discriminated 0 % vs 71.4 %.

**Interpretation.**

* Strategy 2 is clearly more informative and more faithful, *particularly when candidates have similar lexical scores*: in lexical ties Strategy 1 can only state that spelling cannot separate the candidates (0 % decisive), while in 16 of the 18 ties the winner was in fact chosen by context; its named factor is right in only 11 % of ties (2 of 18).
* **Strategy 1 is often misleading rather than merely incomplete.** In 33 % of decisions (pooled) the recommended word is *not* the lexically closest candidate (e.g. *wether*: *wither* 0.83 is lexically closer than the recommended *whether* 0.81; *bord*: *bird* 0.78 is closer than *board* 0.75), so a spelling-only explanation attributes the choice to a factor that did not make it.
* **Caveat on the 100 % figure for Strategy 2.** The primary factor is read off an exactly additive model, so agreement with the decisive factor is partly guaranteed by construction. The two independent tests are the **claim verification** (100 % of quoted counts reproduced) and the **ablation test**, where Strategy 2 reaches only 59 %: in four out of ten decisions several factors all favour the winner, so removing the *named* factor does not by itself flip the outcome. Explanation faithfulness here therefore means *faithful to this scoring model*, not a proof that the model reflects the writer's intent (see failure case 3 below).
* The price of Strategy 2 is length (119 vs 62 words), which the UI addresses by showing the table first and the text on demand.
* Limitations of the evaluation: automated criteria rather than a human rater study; the datasets are small and were written by the system's author.

## 5.4 Contextual perturbation experiment (8 sentence pairs)

Each pair keeps the *same target word* and changes only the surrounding context (`data/perturbation_pairs.json`). Strategy-2 output, scores as *lexical / contextual / final*:

| Pair | Sentence | Result | Expected | Top candidates |
|---|---|---|---|---|
| P1a | The **wether** is lovely today. | auto → *weather* | weather | weather .81/.16/.70, whether .81/.04/.16 |
| P1b | I wonder **wether** it will rain. | auto → *whether* | whether | whether .81/.71/.95, weather .81/.02/.03 |
| P2a | **Ther** is a cat on the mat. | auto → *There* | there | there .75/.43/.85, their .75/.04/.07 |
| P2b | We visited **ther** house yesterday. | auto → *their* | their | their .75/.16/.60, there .75/.05/.20 |
| P3a | I will **sea** you tomorrow. | auto → *see* (gain 11.8) | see | see .68/.78/.98 |
| P3b | We swam in the **sea** yesterday. | not flagged | keep | – |
| P4a | He is taller **then** me. | auto → *than* (gain 9.1) | than | than .75/.61/.94 |
| P4b | First we ate, **then** we left. | not flagged | keep | – |
| P5a | **Their** going to the party tonight. | **not flagged (miss)** | They're | – |
| P5b | **Their** house is very big. | not flagged | keep | – |
| P6a | The drug had a strong **affect** on him. | auto → *effect* (gain 6.6) | effect | effect .83/.78/.95 |
| P6b | The weather will **affect** the match. | not flagged | keep | – |
| P7a | Please fill in the **from** before Friday. | **not flagged (miss)** | form | – |
| P7b | I come **from** a small village. | not flagged | keep | – |
| P8a | The **bord** was full of notes. | uncertain, kept | board | board .75/.26/.48, bird .78/.07/.19 |
| P8b | He felt **bord** all day. | **uncertain, kept; top suggestion *board*** | bored | board .75/.18/.32, bored .75/.08/.22 |

* **Recommendation changes appropriately** in 5 of 8 pairs (P1, P2, P3, P4, P6): both sentences are handled correctly and the *recommended word, scores and explanation change with the context* – e.g. for *wether* the contextual score of *weather* falls from 0.16 to 0.02 while that of *whether* rises from 0.04 to 0.71, and the explanation cites different n-grams (*"the weather"* vs *"wonder whether"*; *"will see"/"see you"* vs none for P3b).
* **Failures:** P5a and P7a are missed because the context gain (3.0 and 2.1 nats) is below τ = 6. **P8b is a context-insensitivity failure with a misleading explanation:** the context *"felt … all day"* should favour *bored*, but the corpus has no evidence for any candidate (*"felt board"* 0×, *"board all"* 0×), so the ranking barely changes and *board* stays on top. The system correctly refuses to apply it (uncertain), **but the generated text still says "the deciding factor is sentence context" (+0.80 log-odds)**: that contribution does not come from matching n-grams but from the unigram frequency inside the language-model term, which is part of the "context" score. The explanation is therefore faithful to the arithmetic but misleading about its nature.
* In every pair in which a decision was explained, the explanation text changed with the context and cited different neighbouring words (e.g. P1: *"is/the weather"* vs *"wonder whether"*; P8: *the/was* vs *felt/all*); the recommendation, the scores and the explanation changed *appropriately* in P1–P4 and P6 (5 of 8 pairs).

## 5.5 Failure cases of the explanation layer

**Failure 1 – wrong correction with a convincing explanation (4 instances, e.g. *threw → three*, *your → you*, *inflamation → information*, *hand → and*).** For *"We went threw the tunnel"* the explanation states the right *detection* evidence ("language model finds *through* 9.4 log-units more likely than *threw*, supported by 1,045 occurrences") but then recommends and justifies **three** (1 edit, "sounds" close, similarity 0.82). Every sentence is true and verifiable, yet the user is told to change *threw* into the wrong word and rated *medium* confidence. Underlying reasons: (i) the ranking weights spelling (a = 14) over context, so the lexically close *three* beats *through* (context .76, final .03); (ii) the real-word rule flagged on the context gain *for through* but the winner was chosen by a different criterion – the checker does record `lexical_vs_context_disagreement` but does not use it to block auto-correction; (iii) the confidence label ignores that disagreement. *Your → you* has a different cause: *you're* is in the candidate list (lexical 0.61) but has **0** supporting n-gram occurrences – the corpora tokenise contractions inconsistently – so *you* (86 occurrences of *"hope you"*, *"you feeling"*) wins on context although the intended word is *you're*.

**Failure 2 – the explanation does not reflect the actual ranking mechanism.** *(a) Strategy 1 (35 flagged explanations, all Strategy 1).* In 52 % of pooled decisions it names spelling as the reason although another factor decided (*wering → wearing*: *wiring* 0.83 and *wearing* 0.81 are lexically tied, context 0.54 vs 0.01 decides). In 33 % the recommended word is not even the lexically closest candidate, so "closest in spelling" is simply not what happened. *(b) Strategy 2.* It passes the primary-factor and count-verification tests, but P8b (Section 5.4) shows a subtler failure: the factor called *sentence context* contains the unigram frequency back-off, so with **zero** supporting n-grams it can still be named the "deciding factor". In the 54 explained decisions with ≥ 2 candidates of the Task A + B sets this never happened (all 33 context-decided cases had n-gram support), but it is exactly the kind of case in which a convincing explanation misrepresents weak evidence. The ablation test (59 %) also shows that naming one factor can over-attribute when several favour the winner.

**Failure 3 – a correction is recommended although the evidence is insufficient (6 instances).** *accomodation → accommodation*, *excelent → excellent*, *assignmnet → assignment*, *thier → their*, *submited → submitted* were auto-corrected with **high** confidence although the top candidate has 0–1 corpus occurrences in this context (spelling alone was decisive). Here the outcome is right, but the label "high confidence" suggests contextual verification that did not take place. A genuinely dangerous case is *hand → and* in *"Can you hand me the pne?"*: a correct word was changed because *"you and me"* is far more frequent than the verb *"hand me"* (240 vs 0 supporting occurrences), explained with *medium* confidence.

Together the failures show that (a) *faithful-to-the-model* is not *right for the user*, (b) the confidence label must be computed from **evidence sufficiency** (context support, lexical-vs-context agreement), not only from the posterior, and (c) detection evidence and ranking evidence must be mutually consistent. These findings drive Section 6.

# 6. Task B – Technical design and critical evaluation

## 6.1 Proposed enhanced architecture

![Proposed explainable architecture and feedback loop.](figures/architecture.png){width=75%}

The workflow keeps the implemented stages (preprocessing → detection → candidate generation → contextual ranking) and adds four components motivated by the failures above: an **uncertainty assessment** module that precedes explanation, an evidence-bound **explanation generator**, a **faithfulness verifier** that can veto or down-grade an explanation, and a **feedback loop** that updates lexicon, thresholds and calibration.

## 6.2 How the architecture answers the eight required challenges

| Challenge | Mechanism | Supporting observation |
|---|---|---|
| **Why is a correctly spelled word contextually inappropriate?** | Show the *window log-probability gain* of the best alternative over the written word, the corpus counts of both n-gram sets, and (new) a contextual-LM *masked-word probability* of the written word vs the alternative; POS tags give a rule-based reason ("after a modal verb a base-form verb is expected": *sea → see*). Phrase it as "unusual here", not "wrong". | Implemented: *sea → see*, gain 11.8 nats, 123 vs 1 occurrences. |
| **Why choose one candidate when edit distances are similar?** | Additive factor decomposition (already implemented), the counterfactual "without context *X* would be chosen", and n-gram evidence for the winner and runner-up; if the contexts do not separate them the system must say so and abstain. | Lexical ties: Strategy 1 decisive in 0 %, Strategy 2 in 89 %. |
| **How can embeddings, contextual LMs, n-grams, POS or morphology contribute?** | *n-grams*: verifiable counts (implemented). *Masked LM (e.g. BERT)*: semantic plausibility where n-gram counts are 0 (would have helped *inflamation*, *bord/bored*); explained via the probability of each candidate in the mask and by **counterfactual context edits**, not by attention. *Word embeddings*: similarity between candidate and context words ("felt … all day" ↔ *bored*) – gives an interpretable "topical fit" score. *POS*: grammatical-category agreement (*then/than*, *affect/effect*) as a rule-based reason. *Morphology*: stem/affix evidence ("*wagged* = *wag* + -ed") to explain why a word was **not** flagged. | Sparse-LM failures: *inflamation*, P8b. |
| **Real explanation vs merely convincing explanation?** | Every claim must be a *checkable statement about the score record*; the **verifier** recomputes counts, re-applies the edit script and runs an **ablation re-rank** for the claimed primary factor. Explanations with unverifiable claims are replaced by the generic "scores only" view. Report faithfulness to the log in monitoring. The context term is **split** into (i) word-frequency back-off and (ii) matching n-gram/LM evidence, and "context" may be named as the reason only if (ii) is non-zero (fix for P8b). | 100 % claims verified; ablation 59 % shows where over-attribution occurs. |
| **How to communicate uncertainty when intent is unclear?** | Three-level confidence from *evidence sufficiency*: posterior, margin, contextual support (> 0 occurrences), lexical/contextual agreement and word-level LM entropy. Low confidence → keep the original, list ≥ 2 candidates "equally plausible", ask the user to choose. | *pne, ses* retained; 6 over-confident labels found. |
| **How to explain keeping a potentially wrong word?** | A dedicated *retention* explanation listing the failing criterion ("margin 0.08 < 0.2", "no contextual evidence", "may be a proper noun") plus the best suggestion. | Implemented (`uncertainty_reasons`). |
| **How to avoid misleading explanations when the correction itself is wrong?** | (i) Block auto-correction when detection and ranking disagree (*threw → three*); (ii) cap confidence when context support is 0; (iii) show competing candidates *and* the rejected original with their scores so the user can challenge; (iv) phrase explanations as evidence, never as facts about intent. | Failure 1 and 3. |
| **How to use feedback on rejections and bad explanations?** | Log (word, context, shown candidates, choice, explanation rating). Offline: add accepted-then-rejected terms to the domain lexicon, add confusion pairs seen in rejections, re-tune weights and *re-calibrate* confidence (isotonic regression of posterior vs acceptance rate), and review explanations rated inaccurate by the verifier. Feedback never changes the system online without review. | `/api/feedback` already stores it. |

## 6.3 Comparison of explanation-generation approaches

| Criterion | Rule-based linguistic | **Feature-based (ranking scores)** | Contextual-LM based (attention / token attribution) | Counterfactual (context edits) | **Hybrid (selected)** |
|---|---|---|---|---|---|
| Faithfulness to the real decision | Low – rules need not be what ranked the candidates | **High** – read from the score record (verified: 100 % claims, 59 % ablation) | Medium/low – attention ≠ causal importance | High – re-runs the model | **High** – feature evidence + verifier |
| Interpretability | High | High (numbers + n-grams) | Low | Medium–high | High |
| Contextual understanding | Limited to coded rules | Limited to the model's context (n-gram) | High | Depends on the model | High (LM added as a feature) |
| Computation | Very low | Very low | High (GPU) | Medium (extra model calls) | Low–medium |
| Usability | Fluent but can mislead | Good with a table, verbose in text | Hard to present | Intuitive ("if the next word were…") | Good, layered (summary → details) |

*Experimental support.* Strategy 1 (lexical-only) is the minimal version of the feature-based family and fails the faithfulness test in 52 % of decisions; Strategy 2 (feature-based with counterfactuals) fixes most of this. The remaining failures are not about format but about *evidence* (sparse LM, missing agreement check). The **hybrid** is therefore selected: feature-based contributions as the faithful core, rule-based POS/morphology sentences as readable wording attached *only when the corresponding feature is part of the score*, counterfactual re-ranking for ties, a contextual LM as an additional scoring feature (so its contribution can be reported like the others), and the verifier. It remains cheap, auditable and addresses the observed failures.

## 6.4 Existing writing-assistance products *[TO COMPLETE]*

This could not be run in the build environment (the products are proprietary/online and require interactive accounts). **Protocol:** take the 8 sentences listed in `results/external_products_template.csv` (a subset of the Task B set covering single obvious, multiple-candidate, wrong-context, phonetic, protected-term and undeterminable categories), run them in at least two products (e.g. Google Docs/Gmail spelling-and-grammar suggestions and Microsoft Word Editor, or Grammarly free), and record for each: the correction offered; whether any explanation is shown; whether uncertainty is communicated (e.g. "possible error" vs definite); whether alternatives are listed and distinguished; and which features are unavailable in the free tier or cannot be tested. Typical points to examine and report honestly: whether *threw/through*, *your/you're* and *weight/wait* are handled; whether *Sundar Pichai* and *TensorFlow* are left alone; whether the undeterminable words (*bil, ben*) trigger a confident replacement.

| Product | Version/date tested | Explains corrections? | Communicates uncertainty? | Distinguishes competing candidates? | Not testable / unavailable |
|---|---|---|---|---|---|
| *[TO COMPLETE – product 1]* | | | | | |
| *[TO COMPLETE – product 2]* | | | | | |

## 6.5 Application scenarios – effect of misleading explanations

* **Language learning.** A learner sees "*three* is one letter from *threw* and sounds similar" and concludes that *threw/through* are interchangeable by sound – a wrong rule that is internalised *because* the explanation is plausible (Failure 1). Learners cannot challenge the system, so uncertainty must be shown ("two or more words fit; choose by meaning") and homophone explanations must state the grammatical function (*through* = preposition, *threw* = past of *throw*).
* **Healthcare communication.** *inflamation → information* (observed) in a clinical note changes the meaning of a diagnosis while the explanation shows 87 supporting corpus occurrences; *hypotension/hypertension*-type pairs are single-edit apart and both valid words. A clinician accepting a convincing but wrong correction can cause a documentation error; domain terms must be protected, medical text must never be auto-corrected, and "retained, please verify" is the safe default.
* **Technical documentation.** *Kubernets* (missed) and the opposite risk – a tool changing identifiers, flags or product names (*node → note*, *pods → pots*) – break instructions silently; an explanation such as "*node* is rare in this context" encourages users to accept the change. Here protected-term lists and code-aware tokenisation matter more than fluency.
* **Professional communication.** A name changed to a common word (*Sundar → sundae*) or a wrong "your/you're" fix in a customer email is embarrassing and, with a confident explanation, is less likely to be noticed.

# 7. Threats to validity and limitations

* The evaluation sets (48, 28 sentences) are small and were written by the system's author; the curated confusion sets and the domain lexicon overlap with test pairs (*their/there, affect/effect, Kubernetes-type terms*). Absolute numbers are therefore optimistic and should not be generalised; the *relative* comparisons (same data, same vocabulary) and the failure analyses are the main result. Dev and test sets are disjoint, but only dev was used for tuning.
* The language model is trained on 4.6 M tokens (news, fiction-like, movie reviews, speeches); rare in-domain words have zero counts, and contractions are sparse.
* The explanation criteria are automatic; no human rating study was performed. Faithfulness is measured *with respect to the scoring model*.
* Out-of-scope: missing/extra spaces (*alot*), grammar errors, non-English text, run-on words, multi-token corrections.

# 8. Deliverables checklist

| # | Deliverable | Location |
|---|---|---|
| 1 | Documented Python source and frontend | `app.py`, `smartspell/`, `static/` |
| 2 | Dependencies and lab instructions | `requirements.txt`, `README.md` |
| 3 | Labelled datasets | `data/eval_taskA.json`, `data/eval_taskB.json`, `data/dev_set.json`, `data/perturbation_pairs.json` (generator: `data/build_datasets.py`) |
| 4 | Baseline vs proposed | Section 4; `results/taskA_*.csv` |
| 5 | Explanation component | `smartspell/explain.py` |
| 6 | Lexical vs contextual explanation results | Section 5.3; `results/taskB_strategy_comparison.json`, `taskB_explanations.json` |
| 7 | Perturbation results | Section 5.4; `results/taskB_perturbation.json` |
| 8 | Technical report | this document |
| 9 | Screenshots | *[TO COMPLETE]* `screenshots/` (guide: `SCREENSHOTS.md`); terminal evidence: `results/logs/` |
| 10 | References | Section 10 |

# 9. Screenshots *[TO COMPLETE]*

Insert here the screenshots listed in `screenshots/SCREENSHOTS.md`: *[Screenshot 1]* start-up; *[2]* home page; *[3]* highlighted errors and corrected text; *[4–5]* candidate tables for *wether* in two contexts; *[6]* Strategy 1 vs 2; *[7]* real-word error; *[8]* uncertain – original kept; *[9]* accept/reject/select; *[10]* terminal output; *[11]* failure cases.

# 10. References

* Damerau, F. J. (1964). A technique for computer detection and correction of spelling errors. *Communications of the ACM*, 7(3).
* Levenshtein, V. I. (1966). Binary codes capable of correcting deletions, insertions and reversals. *Soviet Physics Doklady*.
* Kernighan, M., Church, K., Gale, W. (1990). A spelling correction program based on a noisy channel model. *COLING*.
* Mays, E., Damerau, F., Mercer, R. (1991). Context based spelling correction. *Information Processing & Management*, 27(5).
* Norvig, P. (2007). How to write a spelling corrector. https://norvig.com/spell-correct.html
* Jurafsky, D., Martin, J. H. *Speech and Language Processing* (3rd ed. draft), chap. 3 (N-gram language models) and appendix B (spelling correction).
* Ribeiro, M. T., Singh, S., Guestrin, C. (2016). "Why should I trust you?" *KDD*. · Jacovi, A., Goldberg, Y. (2020). Towards faithfully interpretable NLP systems. *ACL*. · Wachter, S., Mittelstadt, B., Russell, C. (2018). Counterfactual explanations without opening the black box. *Harvard J. Law & Technology*.
* Resources: NLTK (Bird, Klein, Loper 2009) – Brown, Reuters, Webtext, Movie Reviews, Inaugural, State of the Union corpora, *words*, *names*, CMU Pronouncing Dictionary; `wordfreq` (Speer 2022, Zenodo); `jellyfish` (Metaphone); `pyspellchecker` (comparison baseline only); Flask.
* Datasets: all evaluation, development and perturbation sentences were written for this assignment (`data/build_datasets.py`).
