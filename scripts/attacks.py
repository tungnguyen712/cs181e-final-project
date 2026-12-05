import re
from functools import lru_cache
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score, recall_score
)

# Project folders (paths work no matter where the script is run from)
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SAVED_MODELS = ROOT / "saved_models"
RESULTS = ROOT / "results"

# Download WordNet (only downloads the first time)
nltk.download("wordnet", quiet=True)

# Bland, factual sentences that say nothing about review quality
NEUTRAL_SENTENCES = [
    "The hotel is located in downtown Chicago.",
    "We checked in on a Tuesday afternoon.",
    "The room was on the fourth floor.",
    "There is a parking garage next to the building.",
    "We stayed for two nights.",
    "The lobby is on the ground floor.",
    "Our room had a window facing the street.",
    "We arrived by taxi from the airport.",
]


@lru_cache(maxsize=None)  # cache lookups so repeated words are fast
def get_synonyms(word):
    # Collect single-word WordNet synonyms that differ from the word
    synonyms = set()
    for synset in wordnet.synsets(word):
        for lemma in synset.lemma_names():
            if "_" not in lemma and lemma.lower() != word.lower():
                synonyms.add(lemma.lower())
    return sorted(synonyms)


def synonym_attack(text, rate, rng):
    # Split into words and the spaces/punctuation between them
    tokens = re.findall(r"\w+|\W+", text)

    for i, token in enumerate(tokens):
        # Only consider real words that are not stopwords
        if not token.isalpha() or token.lower() in ENGLISH_STOP_WORDS:
            continue

        # Replace the word with probability `rate`
        if rng.random() < rate:
            synonyms = get_synonyms(token)
            if synonyms:
                new_word = rng.choice(synonyms)
                # Keep capitalization of the first letter
                if token[0].isupper():
                    new_word = new_word.capitalize()
                tokens[i] = new_word

    return "".join(tokens)


def neutral_attack(text, n, rng):
    # Append n randomly chosen neutral sentences to the review
    sentences = rng.choice(NEUTRAL_SENTENCES, size=n, replace=False)
    return text.rstrip() + " " + " ".join(sentences)


def get_metrics(y_true, y_pred):
    # Same metrics as models.py
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "fpr": fp / (fp + tn),
        "fnr": fn / (fn + tp),
    }


def attack_fake_reviews(test_data, attack, strength, rng):
    # The attacker only edits fake reviews; genuine reviews stay the same
    attacked = test_data.copy()
    fake = attacked["label"] == 1
    attacked.loc[fake, "text"] = [
        attack(text, strength, rng) for text in attacked.loc[fake, "text"]
    ]
    return attacked


# Attack functions and the strengths to try
ATTACKS = {
    "synonym": (synonym_attack, [0.1, 0.25, 0.5]),  # fraction of words replaced
    "neutral": (neutral_attack, [1, 2, 3]),  # number of sentences added
}


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Load the saved models and testing data from models.py
    models = {
        "Naive Bayes": joblib.load(SAVED_MODELS / "naive_bayes.joblib"),
        "Logistic Regression": joblib.load(SAVED_MODELS / "logistic_regression.joblib"),
    }
    test_data = pd.read_csv(DATA / "test_data.csv")
    y_test = test_data["label"]

    # Predictions on the original reviews
    baseline_preds = {name: m.predict(test_data["text"]) for name, m in models.items()}

    results = []
    for name, preds in baseline_preds.items():
        results.append({"model": name, "attack": "none", "strength": 0,
                        **get_metrics(y_test, preds), "evasion_rate": 0.0})

    for attack_name, (attack, strengths) in ATTACKS.items():
        for strength in strengths:
            # Build one attacked test set and use it for both models
            attacked = attack_fake_reviews(test_data, attack, strength, rng)

            for name, model in models.items():
                preds = model.predict(attacked["text"])

                # Evasion rate: fake reviews caught before the attack
                # that are now predicted genuine
                caught = (y_test == 1) & (baseline_preds[name] == 1)
                evasion_rate = (preds[caught] == 0).mean()

                results.append({"model": name, "attack": attack_name,
                                "strength": strength, **get_metrics(y_test, preds),
                                "evasion_rate": evasion_rate})

    results = pd.DataFrame(results)
    print(results.round(3).to_string(index=False))

    results.to_csv(RESULTS / "attack_results.csv", index=False)
    print("\nResults saved as attack_results.csv")

    # Graph 1: evasion rate vs. attack strength
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    titles = {"synonym": "Synonym Replacement", "neutral": "Neutral Sentences"}
    xlabels = {"synonym": "Fraction of words replaced",
               "neutral": "Number of sentences added"}

    for ax, attack_name in zip(axes, ATTACKS):
        for name in models:
            rows = results[(results["model"] == name)
                           & (results["attack"].isin(["none", attack_name]))]
            ax.plot(rows["strength"], rows["evasion_rate"], marker="o", label=name)
        ax.set_title(titles[attack_name])
        ax.set_xticks([0] + ATTACKS[attack_name][1])
        ax.set_xlabel(xlabels[attack_name])
        ax.legend()
    axes[0].set_ylabel("Evasion rate (fake reviews now predicted genuine)")

    plt.tight_layout()
    plt.savefig(RESULTS / "attack_evasion.png", dpi=300)
    plt.close()

    # Graph 2: metrics before vs. after the strongest attacks
    metrics = ["accuracy", "precision", "recall", "fpr", "fnr"]
    settings = [("none", 0, "Original"),
                ("synonym", 0.5, "Synonym (50% of words)"),
                ("neutral", 3, "Neutral (3 sentences)")]
    x = np.arange(len(metrics))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, name in zip(axes, models):
        for i, (attack_name, strength, label) in enumerate(settings):
            row = results[(results["model"] == name)
                          & (results["attack"] == attack_name)
                          & (results["strength"] == strength)]
            ax.bar(x + (i - 1) * width, row[metrics].values[0], width, label=label)
        ax.set_xticks(x, ["Accuracy", "Precision", "Recall", "FPR", "FNR"])
        ax.set_title(name)
        ax.set_ylim(0, 1.05)
        ax.legend()
    axes[0].set_ylabel("Score")

    plt.tight_layout()
    plt.savefig(RESULTS / "attack_before_after.png", dpi=300)
    plt.close()

    # Graph 3: accuracy and recall before vs. after the strongest attacks
    panels = [("accuracy", "Accuracy"), ("recall", "Recall (fake reviews caught)")]
    x = np.arange(len(settings))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (metric, title) in zip(axes, panels):
        for i, name in enumerate(models):
            values = [results[(results["model"] == name)
                              & (results["attack"] == attack_name)
                              & (results["strength"] == strength)][metric].values[0]
                      for attack_name, strength, _ in settings]
            bars = ax.bar(x + (i - 0.5) * width, values, width, label=name)
            ax.bar_label(bars, fmt="%.3f", fontsize=9)
        ax.set_xticks(x, [label for _, _, label in settings])
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(RESULTS / "attack_accuracy_recall.png", dpi=300)
    plt.close()

    print("Graphs saved as attack_evasion.png, attack_before_after.png "
          "and attack_accuracy_recall.png")
