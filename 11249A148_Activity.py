import math
import nltk
from collections import Counter
from nltk.tokenize import word_tokenize

# ---------------------------------------------------
# TRAINING CORPUS
# ---------------------------------------------------

training_text = """
the quick brown fox jumps over the lazy dog
the fox runs in the forest
the dog runs in the park
the fox jumps over the dog
the dog likes the fox
the quick dog runs fast
the brown fox is quick
the fox is very clever
the dog is very friendly
"""

tokens = word_tokenize(training_text.lower())

# Vocabulary
vocabulary = set(tokens)
V = len(vocabulary)
N = len(tokens)

print("Vocabulary size:", V)
print("Total tokens:", N)


# ---------------------------------------------------
# UNIGRAM MODEL
# ---------------------------------------------------

unigram_counts = Counter(tokens)


def unigram_probability(sentence, k=1):
    words = word_tokenize(sentence.lower())

    probability = 1.0

    for word in words:
        count = unigram_counts[word]
        probability *= (count + k) / (N + k * V)

    return probability


# ---------------------------------------------------
# BIGRAM MODEL
# ---------------------------------------------------

bigram_counts = Counter(
    zip(tokens[:-1], tokens[1:])
)


def bigram_probability(sentence, k=1):
    words = word_tokenize(sentence.lower())

    probability = 1.0

    for i in range(len(words) - 1):
        w1 = words[i]
        w2 = words[i + 1]

        bigram_count = bigram_counts[(w1, w2)]
        unigram_count = unigram_counts[w1]

        probability *= (
            (bigram_count + k) /
            (unigram_count + k * V)
        )

    return probability


# ---------------------------------------------------
# TRIGRAM MODEL
# ---------------------------------------------------

trigram_counts = Counter(
    (
        tokens[i],
        tokens[i + 1],
        tokens[i + 2]
    )
    for i in range(len(tokens) - 2)
)


def trigram_probability(sentence, k=1):
    words = word_tokenize(sentence.lower())

    probability = 1.0

    for i in range(len(words) - 2):
        w1 = words[i]
        w2 = words[i + 1]
        w3 = words[i + 2]

        trigram_count = trigram_counts[(w1, w2, w3)]
        bigram_count = bigram_counts[(w1, w2)]

        probability *= (
            (trigram_count + k) /
            (bigram_count + k * V)
        )

    return probability


# ---------------------------------------------------
# PERPLEXITY FUNCTION
# ---------------------------------------------------

def perplexity(probability, n):
    if probability <= 0:
        return float("inf")

    return probability ** (-1 / n)


# ---------------------------------------------------
# TEST SENTENCES
# ---------------------------------------------------

test_sentences = [
    "the fox runs fast",
    "the dog is clever",
    "the quick fox jumps"
]


# ---------------------------------------------------
# CALCULATE PERPLEXITY
# ---------------------------------------------------

print("\nPERPLEXITY COMPARISON")
print("-" * 70)

for sentence in test_sentences:

    n = len(word_tokenize(sentence))

    uni_p = unigram_probability(sentence)
    bi_p = bigram_probability(sentence)
    tri_p = trigram_probability(sentence)

    uni_pp = perplexity(uni_p, n)
    bi_pp = perplexity(bi_p, n)
    tri_pp = perplexity(tri_p, n)

    print("\nTest Sentence:", sentence)

    print("Unigram Probability :", uni_p)
    print("Unigram Perplexity  :", round(uni_pp, 2))

    print("Bigram Probability   :", bi_p)
    print("Bigram Perplexity    :", round(bi_pp, 2))

    print("Trigram Probability :", tri_p)
    print("Trigram Perplexity  :", round(tri_pp, 2))