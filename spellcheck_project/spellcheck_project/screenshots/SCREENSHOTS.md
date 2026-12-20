# Screenshots to capture (Deliverable 9)

I could not capture browser screenshots in my build environment (no browser), so take these in the virtual lab while
`python app.py` is running. Save as PNG in this folder and insert them in the report where the placeholders `[Screenshot n]` are.

| # | What to show | How |
|---|---|---|
| 1 | Application start-up in the terminal + `build_resources.py` finished | terminal |
| 2 | Home page with the default text, before checking | browser |
| 3 | After **Check spelling**: highlighted errors (red / orange / purple) and the corrected text panel | click *Check spelling* |
| 4 | Candidate table with lexical / contextual / final scores for `wether` in "I do not know wether he will come." | click the word |
| 5 | Same word `wether` in the *other* sentence ("The wether is nice…") showing a different recommendation | click the word |
| 6 | Explanation **Strategy 1** vs **Strategy 2** for the same word (two screenshots) | toggle buttons |
| 7 | A real-word error (`sea` → `see`, `then` → `than`) with its explanation | example text |
| 8 | An *uncertain – original kept* case (`Teh`, `bote`, `wod`) showing the retention explanation | click the word |
| 9 | User actions: select an alternative, reject (keep original), Accept all; corrected text updates | buttons |
| 10 | **Terminal** showing `[CHECK] original / suggested` and `[FINAL] original / corrected` lines | terminal |
| 11 | Failure cases: `inflamation → information` (wrong but convincing), `threw → three`, `your → you` | example text |
| 12 | Output of `python experiments/run_taskA.py` and `run_taskB.py` | terminal |

Terminal evidence that I captured myself (API-level run of the app) is in `results/logs/flask_terminal_demo.txt`.
