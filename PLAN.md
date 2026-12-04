For this project, we plan to investigate how well machine learning models can detect fake online reviews and how easily they can be fooled by small changes to the reviews. We will use a public dataset of genuine and fake hotel reviews to train two models, Naive Bayes and Logistic Regression. We will then evaluate their performance using accuracy, precision, recall, and false positive and false negative rates. For the second part of our project, we will try to fool the models by making small changes to reviews, such as replacing words with synonyms or adding neutral sentences. We will test whether these changes cause the models to incorrectly classify fake reviews as genuine. Finally, we will compare how well the models perform before and after these attacks and create graphs showing our results. 

Reviewer comment on this plan:
You might also want to consider how various pre-processing and/or training options affect the outcome.

## Status

### Done (models.py)
- Load and clean data (drop duplicate and conflicting-label reviews), 75/25 stratified split (random_state=42)
- TF-IDF (default settings) + Naive Bayes and Logistic Regression trained
- Evaluated with accuracy, precision, recall, FPR, FNR and confusion matrix
- Baseline graph: baseline_comparison.png
- Saved pipelines (naive_bayes.joblib, logistic_regression.joblib) and held-out set (test_data.csv)

### Left to do
1. Adversarial attacks (new script, e.g. attacks.py, that loads the saved .joblib pipelines and test_data.csv)
   - [ ] Synonym replacement attack (e.g. WordNet via nltk; add to requirements.txt)
   - [ ] Neutral-sentence insertion attack
   - [ ] Apply attacks to deceptive (label=1) test reviews; measure evasion rate (fake -> predicted genuine) per model
2. Before/after comparison
   - [ ] Metrics (accuracy, precision, recall, FPR, FNR) on clean vs. attacked test set for both models
   - [ ] Graphs: before/after metrics, attack success rate by model and attack type
3. Pre-processing / training options (reviewer comment)
   - [ ] Pre-processing: lowercasing, stopword removal, stemming/lemmatization
   - [ ] Features: unigrams vs. unigrams+bigrams, TF-IDF vs. raw counts, min_df / max_features
   - [ ] Training: LR regularization (C), NB smoothing (alpha)
   - [ ] Compare baseline metrics, and robustness to the attacks, across these settings; graph results
