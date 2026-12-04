For this project, we plan to investigate how well machine learning models can detect fake online reviews and how easily they can be fooled by small changes to the reviews. We will use a public dataset of genuine and fake hotel reviews to train two models, Naive Bayes and Logistic Regression. We will then evaluate their performance using accuracy, precision, recall, and false positive and false negative rates. For the second part of our project, we will try to fool the models by making small changes to reviews, such as replacing words with synonyms or adding neutral sentences. We will test whether these changes cause the models to incorrectly classify fake reviews as genuine. Finally, we will compare how well the models perform before and after these attacks and create graphs showing our results. 

Reviewer comment on this plan:
You might also want to consider how various pre-processing and/or training options affect the outcome.

## Status

### Done
**Part 1: baseline models (scripts/models.py)**
- Load and clean data (drop duplicate and conflicting-label reviews), 75/25 stratified split (random_state=42)
- TF-IDF (default settings) + Naive Bayes and Logistic Regression trained
- Evaluated with accuracy, precision, recall, FPR, FNR and confusion matrix
- Graph: results/baseline_comparison.png
- Saved pipelines (saved_models/) and held-out test set (data/test_data.csv)

**Part 2: adversarial attacks (scripts/attacks.py)**
- Synonym replacement attack (WordNet via nltk, 10%/25%/50% of words)
- Neutral-sentence attack (1/2/3 sentences appended)
- Only fake test reviews are attacked; evasion rate = caught fakes now predicted genuine
- Before/after metrics for both models: results/attack_results.csv
- Graphs: results/attack_evasion.png, results/attack_before_after.png

### Left to do
**Part 3: pre-processing and training options (reviewer comment)**

New script scripts/compare_options.py. It retrains both models with one option changed from the baseline, and checks:
(a) normal accuracy and the other metrics on the test set
(b) how easily each version is fooled by the strongest Part 2 attacks

There are three focused comparisons, one per area, each with a hypothesis:

| Setting | Change | Hypothesis |
|---|---|---|
| baseline | TfidfVectorizer() defaults, LR C=1, NB alpha=1 | Reference point (Parts 1-2) |
| Stopwords removed (pre-processing) | stop_words="english" | Deceptive reviews give themselves away through function words like "I", "my", "me" (Ott et al.), so accuracy should drop. The neutral-sentence attack may get stronger, since content words like "hotel" and "floor" carry more weight. |
| Unigrams + bigrams (features) | ngram_range=(1, 2) | Phrases are more specific cues, but one synonym swap breaks a unigram and two bigrams. Are richer features more fragile to the synonym attack? |
| Strong regularization (training) | LR C=0.1, NB alpha=10 | Weight spread over many words instead of a few strong ones. Is the model more robust to small edits, at some cost in accuracy? |

How:
- Rebuild the same train/test split as models.py (same cleaning, random_state=42). Assert that the test set matches data/test_data.csv.
- Reuse get_metrics, attack_fake_reviews, synonym_attack and neutral_attack from scripts/attacks.py.
- Build the attacked test sets once (synonym 50%, neutral 3 sentences, seed 42) and use the same ones for every setting, so the comparison is fair.

Steps:
- [ ] Add compare_options.py: settings, training loop, metrics + evasion rate per setting and model -> results/options_results.csv
- [ ] Graph: results/options_comparison.png (accuracy, synonym evasion, neutral evasion per setting, both models)
- [ ] Add Part 3 to README.md (how to run, outputs, expected results)
