from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from attacks import ATTACKS, attack_fake_reviews, get_metrics

# Project folders (paths work no matter where the script is run from)
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# Settings to compare: (TF-IDF options, LR C, NB alpha)
# Each one changes a single option from the baseline
SETTINGS = {
    "Baseline": ({}, 1.0, 1.0),
    "Stopwords removed": ({"stop_words": "english"}, 1.0, 1.0),
    "Unigrams + bigrams": ({"ngram_range": (1, 2)}, 1.0, 1.0),
    "Strong regularization": ({}, 0.1, 10.0),
}


# Rebuild the same cleaned data and train/test split as models.py
df = pd.read_csv(DATA / "deceptive-opinion.csv")
conflicts = df.groupby("text")["deceptive"].nunique()
df = df[~df["text"].isin(conflicts[conflicts > 1].index)]
df = df.drop_duplicates(subset="text").copy()
df["label"] = df["deceptive"].map({"truthful": 0, "deceptive": 1})

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
)
test_data = pd.DataFrame({"text": X_test, "label": y_test}).reset_index(drop=True)

# Check this is the same test set that models.py saved
# (line endings are ignored, since git may convert them on Windows)
saved = pd.read_csv(DATA / "test_data.csv")
assert (saved["label"] == test_data["label"]).all()
assert (saved["text"].str.replace("\r\n", "\n") == test_data["text"]).all()

# Build the attacked test sets once and reuse them for every setting.
# Replaying all strengths in the same order as attacks.py gives exactly
# the same attacked reviews; we keep the strongest one of each attack.
rng = np.random.default_rng(42)
attacked = {}
for attack_name, (attack, strengths) in ATTACKS.items():
    for strength in strengths:
        attacked[attack_name] = attack_fake_reviews(test_data, attack, strength, rng)

results = []
for setting, (tfidf_options, C, alpha) in SETTINGS.items():
    models = {
        "Naive Bayes": MultinomialNB(alpha=alpha),
        "Logistic Regression": LogisticRegression(C=C, max_iter=1000),
    }

    for name, model in models.items():
        # Train TF-IDF + model with this setting
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_options)),
            ("classifier", model),
        ])
        pipeline.fit(X_train, y_train)

        # Metrics on the original test reviews
        preds = pipeline.predict(test_data["text"])
        row = {"setting": setting, "model": name,
               **get_metrics(test_data["label"], preds)}

        # Evasion rate: fake reviews caught before the attack
        # that are now predicted genuine
        caught = (test_data["label"] == 1) & (preds == 1)
        for attack_name, attacked_data in attacked.items():
            attacked_preds = pipeline.predict(attacked_data["text"])
            row[f"{attack_name}_evasion"] = (attacked_preds[caught] == 0).mean()

        results.append(row)

results = pd.DataFrame(results)
print(results.round(3).to_string(index=False))

results.to_csv(RESULTS / "options_results.csv", index=False)
print("\nResults saved as options_results.csv")

# Graph: accuracy and evasion rates for each setting and model
panels = [("accuracy", "Accuracy (original reviews)"),
          ("synonym_evasion", "Evasion: synonym attack (50%)"),
          ("neutral_evasion", "Evasion: neutral attack (3 sentences)")]
x = np.arange(len(SETTINGS))
width = 0.35
labels = [setting.replace(" ", "\n", 1) for setting in SETTINGS]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (column, title) in zip(axes, panels):
    for i, name in enumerate(["Naive Bayes", "Logistic Regression"]):
        values = results[results["model"] == name][column]
        ax.bar(x + (i - 0.5) * width, values, width, label=name)
    ax.set_xticks(x, labels)
    ax.set_title(title)
axes[0].set_ylim(0.5, 1.0)
axes[0].set_ylabel("Score")
axes[0].legend()
for ax in axes[1:]:
    ax.set_ylim(0, 0.25)  # same scale so the two attacks can be compared
    ax.set_ylabel("Evasion rate")

plt.tight_layout()
plt.savefig(RESULTS / "options_comparison.png", dpi=300)
plt.close()

print("Graph saved as options_comparison.png")
