For this project, we plan to investigate how well machine learning models can detect fake online reviews and how easily they can be fooled by small changes to the reviews. We will use a public dataset of genuine and fake hotel reviews to train two models, Naive Bayes and Logistic Regression. We will then evaluate their performance using accuracy, precision, recall, and false positive and false negative rates. For the second part of our project, we will try to fool the models by making small changes to reviews, such as replacing words with synonyms or adding neutral sentences. We will test whether these changes cause the models to incorrectly classify fake reviews as genuine. Finally, we will compare how well the models perform before and after these attacks and create graphs showing our results. 

Reviewer comment on this plan:
You might also want to consider how various pre-processing and/or training options affect the outcome.

## Status

### Done (scripts/models.py)
- Load and clean data (drop duplicate and conflicting-label reviews), 75/25 stratified split (random_state=42)
- TF-IDF (default settings) + Naive Bayes and Logistic Regression trained
- Evaluated with accuracy, precision, recall, FPR, FNR and confusion matrix
- Baseline graph: results/baseline_comparison.png
- Saved pipelines (saved_models/naive_bayes.joblib, saved_models/logistic_regression.joblib) and held-out set (data/test_data.csv)

### Left to do
1. Adversarial attacks (scripts/attacks.py, which loads the saved pipelines and data/test_data.csv)
   - [x] Synonym replacement attack (WordNet via nltk, sweep 10%/25%/50% of words)
   - [x] Neutral-sentence insertion attack (sweep 1/2/3 sentences)
   - [x] Apply attacks to deceptive (label=1) test reviews; measure evasion rate (fake -> predicted genuine) per model
2. Before/after comparison
   - [x] Metrics (accuracy, precision, recall, FPR, FNR) on clean vs. attacked test set for both models
   - [x] Graphs: results/attack_evasion.png, results/attack_before_after.png (numbers in results/attack_results.csv)
3. Pre-processing / training options (reviewer comment)
   - [ ] Pre-processing: lowercasing, stopword removal, stemming/lemmatization
   - [ ] Features: unigrams vs. unigrams+bigrams, TF-IDF vs. raw counts, min_df / max_features
   - [ ] Training: LR regularization (C), NB smoothing (alpha)
   - [ ] Compare baseline metrics, and robustness to the attacks, across these settings; graph results
