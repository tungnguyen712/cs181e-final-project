import re
from functools import lru_cache

import joblib
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score, recall_score
)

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
        "Naive Bayes": joblib.load("naive_bayes.joblib"),
        "Logistic Regression": joblib.load("logistic_regression.joblib"),
    }
    test_data = pd.read_csv("test_data.csv")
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

    results.to_csv("attack_results.csv", index=False)
    print("\nResults saved as attack_results.csv")
