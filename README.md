# Fake Review Detection and Adversarial Attacks

We train two classifiers (Naive Bayes and Logistic Regression) to detect fake hotel reviews (Part 1). Then we test how easily small edits to fake reviews can fool them (Part 2).

Dataset: `data/deceptive-opinion.csv`, the Deceptive Opinion Spam corpus (Ott et al.). It has 1,600 Chicago hotel reviews, half truthful and half deceptive.

## Project layout

```
scripts/        code: models.py (Part 1), attacks.py (Part 2), compare_options.py (Part 3)
data/           original dataset + held-out test set
saved_models/   trained models from Part 1, loaded by Part 2
results/        graphs and result tables from both parts
```

## Setup

Requires Python 3.14 (tested with 3.14.5).

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run every command below from the project folder with the virtual environment activated. The scripts find the `data/`, `saved_models/` and `results/` folders by themselves, so they also work when run from another folder.

## Part 1: Baseline models

```bash
python scripts/models.py
```

This script:
1. Loads the dataset and removes duplicate reviews and reviews with conflicting labels.
2. Splits the data 75% / 25% into training and testing sets, stratified, with `random_state=42`.
3. Converts the text to TF-IDF features.
4. Trains Multinomial Naive Bayes and Logistic Regression.
5. Prints accuracy, precision, recall, false positive rate (FPR), false negative rate (FNR) and the confusion matrix for each model.

**Outputs:**

| File | Contents |
|---|---|
| `results/baseline_comparison.png` | Bar chart of the 5 metrics for both models |
| `saved_models/naive_bayes.joblib`, `saved_models/logistic_regression.joblib` | Trained TF-IDF + model pipelines |
| `data/test_data.csv` | The held-out test set (399 reviews), used by Part 2 |

**Expected results** (label 1 = fake, so "positive" means "flagged as fake"):

| Model | Accuracy | Precision | Recall | FPR | FNR |
|---|---|---|---|---|---|
| Naive Bayes | 0.850 | 0.787 | 0.960 | 0.261 | 0.040 |
| Logistic Regression | 0.857 | 0.849 | 0.870 | 0.156 | 0.130 |

## Part 2: Adversarial attacks

Part 2 uses the models and test set saved by Part 1, so run `scripts/models.py` first. The finished outputs are already included in the repo.

```bash
python scripts/attacks.py
```

It takes about 15 seconds. The first run downloads the WordNet synonym dictionary through `nltk`, which needs an internet connection.

**What it does:** only the 200 **fake** test reviews are edited, the way a real attacker would edit their own fake reviews. Genuine reviews are left unchanged. There are two attacks, each at three strengths:

- **Synonym replacement:** each word that isn't a common word like "the" or "and" is replaced with a random WordNet synonym, with probability 10%, 25% or 50%.
- **Neutral sentences:** 1, 2 or 3 bland, factual sentences are added to the end of the review (e.g. "We stayed for two nights.").

Both models are scored on the full test set after each attack. The script also reports the **evasion rate**: of the fake reviews a model caught before the attack, the fraction it now calls genuine.

**Outputs:**

| File | Contents |
|---|---|
| `results/attack_results.csv` | All metrics and the evasion rate for every model × attack × strength |
| `results/attack_evasion.png` | Evasion rate vs. attack strength for both models |
| `results/attack_before_after.png` | Metrics on the original reviews vs. the strongest version of each attack |
| `results/attack_accuracy_recall.png` | Accuracy and recall before and after the strongest version of each attack |

**Expected results (strongest settings):**

| Model | Attack | Accuracy | Recall | FNR | Evasion rate |
|---|---|---|---|---|---|
| Naive Bayes | none | 0.850 | 0.960 | 0.040 | — |
| Naive Bayes | synonym (50%) | 0.827 | 0.915 | 0.085 | 0.068 |
| Naive Bayes | neutral (3 sentences) | 0.789 | 0.840 | 0.160 | 0.125 |
| Logistic Regression | none | 0.857 | 0.870 | 0.130 | — |
| Logistic Regression | synonym (50%) | 0.815 | 0.785 | 0.215 | 0.115 |
| Logistic Regression | neutral (3 sentences) | 0.759 | 0.675 | 0.325 | 0.224 |

FPR does not change under any attack, because the genuine reviews are not edited.

## Part 3: Pre-processing and training options

This part answers the reviewer's question: how do pre-processing and training choices affect the results? It takes about 15 seconds. It only needs the dataset, because it retrains its own models on the same train/test split as Part 1.

```bash
python scripts/compare_options.py
```

**What it does:** retrains both models with one option changed at a time, then measures accuracy on the original test reviews and the evasion rate under the strongest Part 2 attacks. The attacked reviews are exactly the same as in Part 2, so every setting faces identical edits.

| Setting | Change from baseline |
|---|---|
| Baseline | Default TF-IDF, LR `C=1`, NB `alpha=1` (same models as Parts 1–2) |
| Stopwords removed | `stop_words="english"` (drops words like "I", "my", "the") |
| Unigrams + bigrams | `ngram_range=(1, 2)` (adds two-word phrases) |
| Strong regularization | LR `C=0.1`, NB `alpha=10` |

**Outputs:**

| File | Contents |
|---|---|
| `results/options_results.csv` | All metrics plus synonym and neutral evasion rates for every setting × model |
| `results/options_comparison.png` | Accuracy, synonym evasion and neutral evasion for each setting |

**Expected results:**

| Setting | Model | Accuracy | FPR | Synonym evasion | Neutral evasion |
|---|---|---|---|---|---|
| Baseline | Naive Bayes | 0.850 | 0.261 | 0.068 | 0.125 |
| Baseline | Logistic Regression | 0.857 | 0.156 | 0.115 | 0.224 |
| Stopwords removed | Naive Bayes | 0.837 | 0.246 | 0.092 | 0.114 |
| Stopwords removed | Logistic Regression | 0.875 | 0.141 | 0.157 | 0.197 |
| Unigrams + bigrams | Naive Bayes | 0.837 | 0.296 | 0.010 | 0.057 |
| Unigrams + bigrams | Logistic Regression | 0.885 | 0.156 | 0.097 | 0.216 |
| Strong regularization | Naive Bayes | 0.784 | 0.402 | 0.021 | 0.057 |
| Strong regularization | Logistic Regression | 0.835 | 0.181 | 0.124 | 0.206 |

**Takeaways:**
- **Stopword removal makes the synonym attack stronger** for both models. The attack only swaps non-stopwords, so once stopwords are removed, a larger share of what the model sees gets changed. Accuracy went down for NB but up for LR.
- **Bigrams gave the best LR accuracy (0.885) and made both models harder to fool with synonyms.** One swapped word breaks only a few bigrams, and the rest of the phrases still carry the signal.
- **Strong regularization did not make LR more robust**, and it lowered accuracy. NB's low evasion here is misleading: its FPR jumps to 0.40, so it flags most reviews as fake, attacked or not.
- With 200 fake test reviews, a difference of 0.01 in evasion is only about 2 reviews. Treat small gaps as noise.

## Reproducibility

- Both scripts use fixed random seeds: `random_state=42` for the split and `np.random.default_rng(42)` for the attacks. Re-running gives identical numbers.
- Running `scripts/models.py` overwrites `saved_models/`, `data/test_data.csv` and `results/baseline_comparison.png`, with the same results.
- Running `scripts/attacks.py` overwrites `results/attack_results.csv` and the three `results/attack_*.png` graphs.
- Running `scripts/compare_options.py` overwrites `results/options_results.csv` and `results/options_comparison.png`.
