# Intelligent Spell Checker with Explainable Correction Mechanism
NLP Applications – Assignment 1 – Problem Statement 3 (Task A + Task B)

A Flask web application that detects **non-word** and **real-word** spelling errors, generates correction candidates
(edit distance, phonetics, homophones), ranks them with a **log-linear noisy-channel model** (lexical similarity +
n-gram contextual evidence + frequency prior), **retains the original word when evidence is insufficient**, and produces
**evidence-bound explanations** (lexical vs. lexical + contextual) generated from the real ranking scores.

## 1. Reproducible setup in the virtual lab (Linux, Python ≥ 3.9)

```bash
cd spellcheck_project
python3 -m venv venv && source venv/bin/activate          # optional but recommended
pip install -r requirements.txt                            # flask, nltk, wordfreq, jellyfish, numpy, pandas, matplotlib, pyspellchecker
python build_resources.py                                  # ONE-TIME (~1 min): downloads NLTK corpora, builds vocabulary + n-gram LM cache
python app.py                                              # starts the web app on http://127.0.0.1:5000  (PORT=8000 python app.py to change)
```
Open the URL in a browser (in a remote lab use the forwarded port / `http://<lab-ip>:5000`).
Original and corrected text are also printed in the **terminal** running `app.py` (on every check and on *Finalize*).

Internet access is needed only once, for `pip install` and the NLTK downloads (brown, reuters, webtext, movie_reviews,
inaugural, state_union, words, names, cmudict, punkt_tab). The cache is written to `cache/resources.pkl`.

## 2. Re-running every experiment (all numbers in the report come from these scripts)

```bash
python data/build_datasets.py          # (re)creates the labelled datasets in data/*.json and validates token alignment
python experiments/tune_params.py      # tunes ranking weights/thresholds on the DEV set only  -> data/tuned_params.json
python experiments/run_taskA.py        # Task A: proposed vs baselines, per-category, ablations   -> results/taskA_*.csv/json
python experiments/run_taskB.py        # Task B: records, explanation strategies, perturbation, failure mining -> results/taskB_*
python experiments/make_figures.py     # architecture diagram + charts -> report/figures/
```

## 3. Project layout

| Path | Content |
|---|---|
| `app.py`, `static/` | Flask backend (`/api/check`, `/api/finalize`, `/api/feedback`) and HTML/JS/CSS frontend |
| `smartspell/checker.py` | detection, candidate generation, log-linear ranking, abstention rule (**core of Task A**) |
| `smartspell/lexical.py` | weighted Damerau–Levenshtein with back-trace (ins/del/sub/transposition), phonetic similarity |
| `smartspell/context.py` | interpolated trigram language model, corpus-count evidence |
| `smartspell/resources.py` | vocabulary / n-gram / CMU dictionary construction |
| `smartspell/baseline.py` | baselines: dictionary + edit distance; `pyspellchecker` (comparison only) |
| `smartspell/explain.py` | **explanation generation component (Task B)**: Strategy 1 (lexical), Strategy 2 (lexical + contextual) |
| `data/` | `eval_taskA.json` (48 sent.), `eval_taskB.json` (28), `dev_set.json` (34, tuning only), `perturbation_pairs.json` (8 pairs), `domain_terms.txt`, `confusion_sets.json`, `tuned_params.json` |
| `experiments/` | metrics, tuning, Task A/B experiment drivers, figure generation |
| `results/` | all CSV/JSON/Markdown outputs and logs (`results/logs/`) |
| `report/` | technical report (`technical_report.docx` / `.md`) and figures |
| `screenshots/` | `SCREENSHOTS.md` – what to capture and how (see note below) |

## 4. Using the interface
1. Type/paste several sentences and press **Check spelling**.
2. Errors are highlighted (red = non-word, orange = real-word, purple dashed = *uncertain – original kept*).
3. Click a highlighted word → candidate table with **lexical, contextual, prior and final scores**, edit operations,
   confidence, and the explanation (toggle **Strategy 1 / Strategy 2**).
4. **use** = pick a candidate, **Reject** = keep the original, **Accept all / Reject all** = bulk actions.
   The right-hand panel shows the corrected text live; **Finalize** prints original + corrected text in the terminal.
5. 👍/👎 on an explanation and every accept/reject are appended to `data/feedback.jsonl` (feedback loop of Task B).

## 5. Adding domain terms
Append words to `data/domain_terms.txt` (one per line) and restart the app; they are never flagged.

## 6. Notes
* The vocabulary (~26k words) is deliberately conservative; unusual but valid words not in `domain_terms.txt` can be flagged
  (as *uncertain*, original kept) – this is a documented limitation.
* Screenshots and the external-product comparison (Task B part 2) require a browser / third-party products and therefore
  have to be produced by the student; see `screenshots/SCREENSHOTS.md` and `results/external_products_template.csv`.
