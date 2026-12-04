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

**Part 3: pre-processing and training options, the reviewer comment (scripts/compare_options.py)**
- Retrains both models with one option changed from the baseline, on the same split as Part 1
- Measures accuracy and evasion under the strongest Part 2 attacks (the same attacked reviews as Part 2)
- Results: results/options_results.csv; graph: results/options_comparison.png

| Setting | Change | Hypothesis | Result |
|---|---|---|---|
| Stopwords removed | stop_words="english" | Accuracy drops (Ott et al.: "I", "my" are deception cues) | Mixed: NB 0.850 -> 0.837, LR 0.857 -> 0.875. Synonym attack got stronger for both models (more of the remaining features get swapped) |
| Unigrams + bigrams | ngram_range=(1, 2) | More fragile to synonym swaps | Rejected: synonym evasion went down (NB 0.068 -> 0.010, LR 0.115 -> 0.097), and LR accuracy was best (0.885) |
| Strong regularization | LR C=0.1, NB alpha=10 | More robust, less accurate | Not supported: LR evasion about the same, accuracy down. NB evasion is lower only because it flags most reviews as fake (FPR 0.40) |

### Left to do
- Nothing planned. Parts 1-3 are complete.
