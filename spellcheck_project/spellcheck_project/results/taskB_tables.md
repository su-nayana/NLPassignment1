### Task B set (28 sentences)

| Criterion | Strategy 1 (lexical) | Strategy 2 (lexical + contextual) |
|---|---|---|
| n_decisions | 18 | 18 |
| n_lexical_ties | 7 | 7 |
| faithfulness_primary_factor_% | 22.2 | 100.0 |
| faithfulness_ablation_flip_% | 31.2 | 62.5 |
| recommended_is_lexically_best_% | 50.0 | 50.0 |
| claims_verified_% | 100.0 | 100.0 |
| contextual_relevance_% | 0.0 | 94.4 |
| linguistic_correctness_% | 100.0 | 100.0 |
| consistency_with_decision_% | 100.0 | 100.0 |
| discriminates_competing_candidates_% | 44.4 | 88.9 |
| TIES_discriminates_% | 0.0 | 71.4 |
| TIES_faithfulness_primary_% | 0.0 | 100.0 |
| mean_explanation_words | 68.9 | 131.1 |

### Pooled Task A + B (76 sentences)

| Criterion | Strategy 1 (lexical) | Strategy 2 (lexical + contextual) |
|---|---|---|
| n_decisions | 63 | 63 |
| n_lexical_ties | 18 | 18 |
| faithfulness_primary_factor_% | 47.6 | 100.0 |
| faithfulness_ablation_flip_% | 33.3 | 59.3 |
| recommended_is_lexically_best_% | 66.7 | 66.7 |
| claims_verified_% | 100.0 | 100.0 |
| contextual_relevance_% | 0.0 | 87.3 |
| linguistic_correctness_% | 100.0 | 100.0 |
| consistency_with_decision_% | 100.0 | 100.0 |
| discriminates_competing_candidates_% | 58.7 | 96.8 |
| TIES_discriminates_% | 0.0 | 88.9 |
| TIES_faithfulness_primary_% | 11.1 | 100.0 |
| mean_explanation_words | 62.3 | 119.4 |

### Contextual perturbation (Strategy-2 output)

| Pair | Target | Sentence | Status | Applied | Top suggestion | Expected | Top-3 candidates (word:lex/ctx/final) |
|---|---|---|---|---|---|---|---|
| P1A | wether | The wether is lovely today. | auto_correct | weather | weather | weather | weather:0.81/0.16/0.70; whether:0.81/0.04/0.16; wither:0.83/0.01/0.05 |
| P1B | wether | I wonder wether it will rain. | auto_correct | whether | whether | whether | whether:0.81/0.71/0.95; weather:0.81/0.02/0.03; wither:0.83/0.01/0.01 |
| P2A | ther | Ther is a cat on the mat. | auto_correct | There | There | there | there:0.75/0.43/0.85; their:0.75/0.04/0.07; other:0.65/0.06/0.03 |
| P2B | ther | We visited ther house yesterday. | auto_correct | their | their | their | their:0.75/0.16/0.60; there:0.75/0.05/0.20; the:0.54/0.39/0.08 |
| P3A | sea | I will sea you tomorrow. | auto_correct | see | see | see | see:0.68/0.78/0.98; set:0.46/0.07/0.00; seat:0.54/0.02/0.00 |
| P3B | sea | We swam in the sea yesterday. | not flagged | sea | None | sea |  |
| P4A | then | He is taller then me. | auto_correct | than | than | than | than:0.75/0.61/0.94; thin:0.75/0.02/0.03; them:0.63/0.04/0.01 |
| P4B | then | First we ate, then we left. | not flagged | then | None | then |  |
| P5A | Their | Their going to the party tonight. | not flagged | Their | None | They're |  |
| P5B | Their | Their house is very big. | not flagged | Their | None | Their |  |
| P6A | affect | The drug had a strong affect on him. | auto_correct | effect | effect | effect | effect:0.83/0.78/0.95; affects:0.75/0.11/0.05 |
| P6B | affect | The weather will affect the match. | not flagged | affect | None | affect |  |
| P7A | from | Please fill in the from before Friday. | not flagged | from | None | form |  |
| P7B | from | I come from a small village. | not flagged | from | None | from |  |
| P8A | bord | The bord was full of notes. | uncertain | bord | board | board | board:0.75/0.26/0.48; bird:0.78/0.07/0.19; bard:0.75/0.04/0.08 |
| P8B | bord | He felt bord all day. | uncertain | bord | board | bored | board:0.75/0.18/0.32; bird:0.78/0.08/0.22; bored:0.75/0.08/0.15 |