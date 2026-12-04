import re

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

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


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Show one fake review before and after each attack
    test_data = pd.read_csv("test_data.csv")
    review = test_data[test_data["label"] == 1]["text"].iloc[0]

    print("Original:\n", review)
    print("\nSynonym attack (rate=0.25):\n", synonym_attack(review, 0.25, rng))
    print("\nNeutral attack (n=2):\n", neutral_attack(review, 2, rng))
