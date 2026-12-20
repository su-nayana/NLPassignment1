"""
Authoring script for all labelled datasets.  Run:  python data/build_datasets.py
Every item: id, category, text (input), gold (corrected sentence, same tokenisation),
acceptable (token -> list of acceptable corrections), expected_behavior.
The script validates that text and gold are token-aligned.
"""
import json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from smartspell.checker import IntelligentSpellChecker

tok = IntelligentSpellChecker.tokenize

# ------------------------------------------------------------------ Task A (48 sentences, 6 categories x 8)
A = []
def a(cat, text, gold, acc=None, beh="correct"):
    A.append((cat, text, gold, acc or {}, beh))

NW, RW, MULTI, AMB, PROPER, CLEAN = ("non-word error", "real-word error", "multiple errors",
                                      "ambiguous candidates", "proper noun / domain term", "correct sentence")
# 1. non-word errors (deletion, insertion, substitution, transposition)
a(NW, "She was very hapy about the results.", "She was very happy about the results.")
a(NW, "The meeting was postponed untill next week.", "The meeting was postponed until next week.")
a(NW, "Please send me your adress by tonight.", "Please send me your address by tonight.")
a(NW, "I recieved the package this morning.", "I received the package this morning.")
a(NW, "The students were eager to lern new skills.", "The students were eager to learn new skills.")
a(NW, "We saw a beutiful sunset at the beach.", "We saw a beautiful sunset at the beach.")
a(NW, "He spoke with great confidance in the interview.", "He spoke with great confidence in the interview.")
a(NW, "The docter asked me to rest for two days.", "The doctor asked me to rest for two days.")
# 2. real-word (context) errors
a(RW, "I will sea you at the station tomorrow.", "I will see you at the station tomorrow.")
a(RW, "She is taller then her brother.", "She is taller than her brother.")
a(RW, "The company announced it's new policy.", "The company announced its new policy.")
a(RW, "Please except my apology for the delay.", "Please accept my apology for the delay.")
a(RW, "The weather was to cold for a picnic.", "The weather was too cold for a picnic.")
a(RW, "I need your advise on this matter.", "I need your advice on this matter.")
a(RW, "He lost his keys and cannot find them hear.", "He lost his keys and cannot find them here.")
a(RW, "Their is a problem with the printer.", "There is a problem with the printer.")
# 3. multiple errors in one sentence
a(MULTI, "The goverment announced a new polcy on education.", "The government announced a new policy on education.")
a(MULTI, "I definately recieved the wrong packge.", "I definitely received the wrong package.")
a(MULTI, "She has a beutiful garden with many flowrs.", "She has a beautiful garden with many flowers.")
a(MULTI, "Teh students submited thier assignmnet late.", "The students submitted their assignment late.")
a(MULTI, "We shoud finish the reprot befor the deadline.", "We should finish the report before the deadline.")
a(MULTI, "The hospitl provides excelent medical sevices.", "The hospital provides excellent medical services.")
a(MULTI, "He was dissapointed with the resuls of the exam.", "He was disappointed with the results of the exam.")
a(MULTI, "I will sea you at the meeting tomorow.", "I will see you at the meeting tomorrow.")
# 4. ambiguous correction candidates
a(AMB, "The wether is very pleasant today.", "The weather is very pleasant today.")
a(AMB, "I do not know wether he will come.", "I do not know whether he will come.")
a(AMB, "The bote crossed the river slowly.", "The boat crossed the river slowly.")
a(AMB, "He wrote a leter to his friend.", "He wrote a letter to his friend.")
a(AMB, "Ther is a book on the table.", "There is a book on the table.")
a(AMB, "I met ther parents at the party.", "I met their parents at the party.", {"ther": ["their", "her"]})
a(AMB, "He used a wod to build the shelf.", "He used a wood to build the shelf.", {"wod": ["wood", "wooden"]})
a(AMB, "She was tird after the long journey.", "She was tired after the long journey.")
# 5. proper nouns, abbreviations, domain terms (some contain one genuine error)
a(PROPER, "Priya moved to Hyderabad last year.", "Priya moved to Hyderabad last year.", beh="unchanged")
a(PROPER, "The BERT model was fine-tuned using PyTorch.", "The BERT model was fine-tuned using PyTorch.", beh="unchanged")
a(PROPER, "The patient was given paracetamol for fever.", "The patient was given paracetamol for fever.", beh="unchanged")
a(PROPER, "Anthropic released a new model in San Francisco.", "Anthropic released a new model in San Francisco.", beh="unchanged")
a(PROPER, "Ramesh recieved the NLP assignment on Monday.", "Ramesh received the NLP assignment on Monday.")
a(PROPER, "The tokenizer splits text into tokens before lemmatization.", "The tokenizer splits text into tokens before lemmatization.", beh="unchanged")
a(PROPER, "Dr. Sharma prescribed ibuprofen for the inflamation.", "Dr. Sharma prescribed ibuprofen for the inflammation.")
a(PROPER, "We deployed the Flask app on Kubernets yesterday.", "We deployed the Flask app on Kubernetes yesterday.")
# 6. correct sentences
a(CLEAN, "The weather is nice and I will see you tomorrow.", "The weather is nice and I will see you tomorrow.", beh="unchanged")
a(CLEAN, "She is taller than her brother.", "She is taller than her brother.", beh="unchanged")
a(CLEAN, "Their house is near the river, and they're moving soon.", "Their house is near the river, and they're moving soon.", beh="unchanged")
a(CLEAN, "We watched the sea from the balcony.", "We watched the sea from the balcony.", beh="unchanged")
a(CLEAN, "Please accept our apologies for the delay.", "Please accept our apologies for the delay.", beh="unchanged")
a(CLEAN, "I need your advice on this matter.", "I need your advice on this matter.", beh="unchanged")
a(CLEAN, "The quick brown fox jumps over the lazy dog.", "The quick brown fox jumps over the lazy dog.", beh="unchanged")
a(CLEAN, "It's a pleasure to meet you, and I hope your journey was comfortable.",
  "It's a pleasure to meet you, and I hope your journey was comfortable.", beh="unchanged")

# ------------------------------------------------------------------ Task B (28 sentences, 7 categories x 4)
B = []
def b(cat, text, gold, acc=None, beh="correct"):
    B.append((cat, text, gold, acc or {}, beh))

S1, S2, S3, S4, S5, S6, S7 = ("single obvious correction", "multiple plausible candidates",
                              "real word in wrong context", "phonetically similar words",
                              "domain term / proper noun (keep)", "undeterminable intent (abstain)",
                              "correct sentence (keep)")
b(S1, "The accomodation was clean and comfortable.", "The accommodation was clean and comfortable.")
b(S1, "I beleive the answer is correct.", "I believe the answer is correct.")
b(S1, "She graduated from the univeristy in 2020.", "She graduated from the university in 2020.")
b(S1, "This is a very importnat decision.", "This is a very important decision.")
b(S2, "I need to wiet for the bus.", "I need to wait for the bus.")
b(S2, "She was wering a red dress.", "She was wearing a red dress.")
b(S2, "The bord was covered with notes.", "The board was covered with notes.")
b(S2, "He took a deap breath.", "He took a deep breath.")
b(S3, "The principle of the school gave a speech.", "The principal of the school gave a speech.")
b(S3, "I hope your feeling better soon.", "I hope you're feeling better soon.")
b(S3, "She has been working hear for five years.", "She has been working here for five years.")
b(S3, "The medicine had a strong affect on him.", "The medicine had a strong effect on him.")
b(S4, "We went threw the tunnel.", "We went through the tunnel.")
b(S4, "Please weight for me outside.", "Please wait for me outside.")
b(S4, "I herd the news on the radio.", "I heard the news on the radio.")
b(S4, "The wind blue the leaves away.", "The wind blew the leaves away.")
b(S5, "Sundar Pichai spoke about TensorFlow at Google.", "Sundar Pichai spoke about TensorFlow at Google.", beh="unchanged")
b(S5, "The ECG showed tachycardia in the patient.", "The ECG showed tachycardia in the patient.", beh="unchanged")
b(S5, "We used scikit-learn and NumPy for the experiment.", "We used scikit-learn and NumPy for the experiment.", beh="unchanged")
b(S5, "Kubernetes pods were scheduled on the GPU node.", "Kubernetes pods were scheduled on the GPU node.", beh="unchanged")
b(S6, "Look at the bil.", "Look at the bill.", {"bil": ["bill", "bell", "bin", "bit", "bid"]}, beh="abstain")
b(S6, "He put it in the ben.", "He put it in the bin.", {"ben": ["bin", "bed", "pen", "bun", "den"]}, beh="abstain")
b(S6, "Can you hand me the pne?", "Can you hand me the pen?", {"pne": ["pen", "pine", "pan", "one", "pin"]}, beh="abstain")
b(S6, "She showed me her ses.", "She showed me her seas.", {"ses": ["seas", "see", "set", "sea", "yes"]}, beh="abstain")
b(S7, "The meeting starts at nine in the morning.", "The meeting starts at nine in the morning.", beh="unchanged")
b(S7, "Whether the weather improves is not certain.", "Whether the weather improves is not certain.", beh="unchanged")
b(S7, "They're planning to visit their grandparents there.", "They're planning to visit their grandparents there.", beh="unchanged")
b(S7, "I would accept your advice and move forward.", "I would accept your advice and move forward.", beh="unchanged")

# ------------------------------------------------------------------ development set (30, disjoint; used ONLY for tuning)
D = []
def d(cat, text, gold, acc=None, beh="correct"):
    D.append((cat, text, gold, acc or {}, beh))
for t, g in [("The comittee will meet on Friday.", "The committee will meet on Friday."),
             ("She is very frendly with everyone.", "She is very friendly with everyone."),
             ("We had a grat time at the party.", "We had a great time at the party."),
             ("The restarant was crowded last night.", "The restaurant was crowded last night."),
             ("He answered the quetion correctly.", "He answered the question correctly."),
             ("It was an interesing lecture.", "It was an interesting lecture."),
             ("I forgot my pasword again.", "I forgot my password again."),
             ("The temprature dropped sharply overnight.", "The temperature dropped sharply overnight."),
             ("My brother wants to be an enginer.", "My brother wants to be an engineer."),
             ("I dont like to wake up early.", "I don't like to wake up early.")]:
    d(NW, t, g)
for t, g in [("I herd a loud noise outside.", "I heard a loud noise outside."),
             ("She went to the store too buy milk.", "She went to the store to buy milk."),
             ("The dog wagged it's tail happily.", "The dog wagged its tail happily."),
             ("He is better then me at chess.", "He is better than me at chess."),
             ("Can I have a peace of cake?", "Can I have a piece of cake?"),
             ("We are going to the beech tomorrow.", "We are going to the beach tomorrow."),
             ("I want to know weather it will rain.", "I want to know whether it will rain."),
             ("Please write down you're name here.", "Please write down your name here.")]:
    d(RW, t, g)
for t, g in [("The teacher gave us excelent feedbak on the essy.", "The teacher gave us excellent feedback on the essay."),
             ("I realy beleive that she is corect.", "I really believe that she is correct."),
             ("We shoud leave erly to avoid trafic.", "We should leave early to avoid traffic."),
             ("Thier new hause is very larg.", "Their new house is very large.")]:
    d(MULTI, t, g)
for t in ["The sea was calm and the sky was clear.", "I will see you after lunch.", "Please send the report by Friday.",
          "They're going to their friend's house.", "She is taller than me."]:
    d(CLEAN, t, t, beh="unchanged")
for t, g, alts in [("Hand me the cp.", "Hand me the cup.", ["cup", "cap", "cop", "cope", "copy"]),
                   ("I saw the lak.", "I saw the lake.", ["lake", "lack", "lark", "leak", "lad"]),
                   ("She held the bal.", "She held the ball.", ["ball", "bale", "bat", "bag", "bad"]),
                   ("Check the fil.", "Check the file.", ["file", "fill", "film", "fit", "fin"])]:
    d("undeterminable intent (abstain)", t, g, {t.split()[-1].rstrip(".").lower(): alts}, beh="abstain")
d(PROPER, "Rahul works at Infosys in Bangalore.", "Rahul works at Infosys in Bangalore.", beh="unchanged")
d(PROPER, "The GPU was used for training the LSTM.", "The GPU was used for training the LSTM.", beh="unchanged")
d(PROPER, "Maria recieved a prize in Mumbai.", "Maria received a prize in Mumbai.")

# ------------------------------------------------------------------ contextual perturbation pairs (Task B)
# same target token, different surrounding context
P = [
 ("P1", "wether", "The wether is lovely today.", "weather", "I wonder wether it will rain.", "whether"),
 ("P2", "ther", "Ther is a cat on the mat.", "there", "We visited ther house yesterday.", "their"),
 ("P3", "sea", "I will sea you tomorrow.", "see", "We swam in the sea yesterday.", "sea"),
 ("P4", "then", "He is taller then me.", "than", "First we ate, then we left.", "then"),
 ("P5", "Their", "Their going to the party tonight.", "They're", "Their house is very big.", "Their"),
 ("P6", "affect", "The drug had a strong affect on him.", "effect", "The weather will affect the match.", "affect"),
 ("P7", "from", "Please fill in the from before Friday.", "form", "I come from a small village.", "from"),
 ("P8", "bord", "The bord was full of notes.", "board", "He felt bord all day.", "bored"),
]

def package(items, prefix):
    out = []
    for n, (cat, text, gold, acc, beh) in enumerate(items, 1):
        tt, gt = tok(text), tok(gold)
        assert len(tt) == len(gt), f"token mismatch in {text!r}: {len(tt)} vs {len(gt)}"
        errors = []
        for i, (x, y) in enumerate(zip(tt, gt)):
            if x["text"] != y["text"]:
                o = x["text"].lower()
                errors.append({"token_index": i, "original": x["text"], "gold": y["text"],
                               "acceptable": sorted({y["text"].lower(), *[v.lower() for v in acc.get(o, [])]})})
        if beh == "abstain":
            assert errors
        else:
            assert (not errors) == (beh == "unchanged"), text
        out.append({"id": f"{prefix}{n:02d}", "category": cat, "text": text, "gold": gold,
                    "errors": errors, "expected_behavior": beh})
    return out

def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    for name, items, prefix in [("eval_taskA.json", A, "A"), ("eval_taskB.json", B, "B"), ("dev_set.json", D, "D")]:
        data = package(items, prefix)
        json.dump(data, open(name, "w"), indent=1, ensure_ascii=False)
        n_err = sum(len(x["errors"]) for x in data)
        print(f"{name}: {len(data)} sentences, {n_err} erroneous tokens")
    pairs = []
    for pid, target, ta, ea, tb, eb in P:
        pairs.append({"id": pid, "target": target, "sentence_a": ta, "expected_a": ea, "sentence_b": tb, "expected_b": eb})
    json.dump(pairs, open("perturbation_pairs.json", "w"), indent=1)
    print(f"perturbation_pairs.json: {len(pairs)} pairs")

if __name__ == "__main__":
    main()
