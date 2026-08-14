# Exercise 1: Unigram Probability using FreqDist

import re
from nltk.probability import FreqDist

corpus = """the quick brown fox jumps over the lazy dog
the dog barks at the fox
the quick fox runs away from the dog"""

def tokenize(text):
    text = text.lower()
    return re.findall(r"[a-z']+", text)

tokens = tokenize(corpus)

# Create frequency distribution
fdist = FreqDist(tokens)

N = len(tokens)

print("Total tokens:", N)
print(f"{'Word':<12}{'Count':<8}{'P(word)':<10}")
print("-" * 30)

for word, count in fdist.most_common():
    probability = count / N
    print(f"{word:<12}{count:<8}{probability:<10.4f}")

# Probability of a test word
test_word = "fox"
probability = fdist[test_word] / N

print(f"\nP('{test_word}') = {probability:.4f}")

print("\n" + "="*60 + "\n")

# Exercise 2: Bigram Probability Matrix

import re
from collections import Counter, defaultdict

corpus = """the quick brown fox jumps over the lazy dog
the dog barks at the fox
the quick fox runs away from the dog"""

def tokenize(sentence):
    sentence = sentence.lower()
    return ["<s>"] + re.findall(r"[a-z']+", sentence) + ["</s>"]

sentences = [tokenize(s) for s in corpus.strip().split("\n")]

unigram_counts = Counter()
bigram_counts = Counter()

vocab = set()

for sentence in sentences:
    unigram_counts.update(sentence[:-1])
    vocab.update(sentence)

    for i in range(len(sentence) - 1):
        bigram_counts[(sentence[i], sentence[i + 1])] += 1

V = len(vocab)

print("\n" + "="*60 + "\n")

# Dictionary of dictionaries
probability_matrix = defaultdict(dict)

for w1 in vocab:
    for w2 in vocab:
        probability_matrix[w1][w2] = (
            bigram_counts[(w1, w2)] + 1
        ) / (
            unigram_counts[w1] + V
        )

# Print probability matrix
words = sorted(vocab)

print("BIGRAM PROBABILITY MATRIX")
print()

print(f"{'Word':<12}", end="")

for word in words:
    print(f"{word:<10}", end="")

print()

print("-" * (12 + 10 * len(words)))

for w1 in words:
    print(f"{w1:<12}", end="")

    for w2 in words:
        print(f"{probability_matrix[w1][w2]:<10.4f}", end="")

    print()

print("\n" + "="*60 + "\n")

# Exercise 3: Quadgram Language Model

import re
from collections import Counter

corpus = """the quick brown fox jumps over the lazy dog
the dog barks at the fox
the quick fox runs away from the dog"""

def tokenize(sentence):
    sentence = sentence.lower()

    return (
        ["<s>", "<s>", "<s>"]
        + re.findall(r"[a-z']+", sentence)
        + ["</s>"]
    )

sentences = [
    tokenize(s)
    for s in corpus.strip().split("\n")
]

trigram_counts = Counter()
quadgram_counts = Counter()

vocab = set()

for sentence in sentences:

    vocab.update(sentence)

    for i in range(len(sentence) - 3):

        trigram = (
            sentence[i],
            sentence[i + 1],
            sentence[i + 2]
        )

        quadgram = (
            sentence[i],
            sentence[i + 1],
            sentence[i + 2],
            sentence[i + 3]
        )

        trigram_counts[trigram] += 1
        quadgram_counts[quadgram] += 1

V = len(vocab)


def quadgram_probability(w1, w2, w3, w4):
    numerator = quadgram_counts[
        (w1, w2, w3, w4)
    ] + 1

    denominator = trigram_counts[
        (w1, w2, w3)
    ] + V

    return numerator / denominator


print(f"{'Quadgram':<40}{'Count':<8}{'Probability'}")
print("-" * 70)

for quadgram, count in quadgram_counts.most_common(10):

    probability = quadgram_probability(
        quadgram[0],
        quadgram[1],
        quadgram[2],
        quadgram[3]
    )

    print(
        f"{str(quadgram):<40}"
        f"{count:<8}"
        f"{probability:.4f}"
    )

print("\n" + "="*60 + "\n")

# Exercise 4: Larger Corpus using Gutenberg

import nltk
import re
from collections import Counter
from nltk.probability import FreqDist

nltk.download('gutenberg')

from nltk.corpus import gutenberg

# Load Gutenberg corpus
words = gutenberg.words('austen-emma.txt')

# Select first 5000 alphabetic words
tokens = [
    word.lower()
    for word in words[:5000]
    if re.match(r"^[a-zA-Z']+$", word)
]

print("Total tokens:", len(tokens))

# ------------------------------------------------
# 1. UNIGRAM
# ------------------------------------------------

fdist = FreqDist(tokens)

print("\nTOP 10 UNIGRAMS")
print("-" * 30)

for word, count in fdist.most_common(10):
    probability = count / len(tokens)

    print(
        f"{word:<15}"
        f"{count:<8}"
        f"{probability:.4f}"
    )


# ------------------------------------------------
# 2. BIGRAM
# ------------------------------------------------

bigram_counts = Counter(
    zip(tokens[:-1], tokens[1:])
)

unigram_counts = Counter(tokens)

print("\nTOP 10 BIGRAMS")
print("-" * 45)

for bigram, count in bigram_counts.most_common(10):

    w1, w2 = bigram

    probability = (
        count / unigram_counts[w1]
    )

    print(
        f"{str(bigram):<30}"
        f"{probability:.4f}"
    )


# ------------------------------------------------
# 3. QUADGRAM
# ------------------------------------------------

quadgram_counts = Counter(
    (
        tokens[i],
        tokens[i + 1],
        tokens[i + 2],
        tokens[i + 3]
    )
    for i in range(len(tokens) - 3)
)

trigram_counts = Counter(
    (
        tokens[i],
        tokens[i + 1],
        tokens[i + 2]
    )
    for i in range(len(tokens) - 2)
)

print("\nTOP 10 QUADGRAMS")
print("-" * 60)

for quadgram, count in quadgram_counts.most_common(10):

    prefix = quadgram[:3]

    probability = (
        count / trigram_counts[prefix]
    )

    print(
        f"{str(quadgram):<45}"
        f"{probability:.4f}"
    )

print("\n" + "="*60 + "\n")

# Exercise 6: Add-k Smoothing

import re
from collections import Counter

corpus = """the quick brown fox jumps over the lazy dog
the dog barks at the fox
the quick fox runs away from the dog"""

tokens = re.findall(
    r"[a-z']+",
    corpus.lower()
)

unigram_counts = Counter(tokens)

bigram_counts = Counter(
    zip(tokens[:-1], tokens[1:])
)

V = len(set(tokens))


def bigram_probability(w1, w2, k):

    numerator = (
        bigram_counts[(w1, w2)] + k
    )

    denominator = (
        unigram_counts[w1] + k * V
    )

    return numerator / denominator


w1 = "the"
w2 = "fox"

print("Effect of different k values")
print("-" * 40)

for k in [0.01, 0.1, 0.5, 1, 2]:

    probability = bigram_probability(
        w1, w2, k
    )

    print(
        f"k = {k:<5}"
        f"P({w2}|{w1}) = {probability:.6f}"
    )

print("\n" + "="*60 + "\n")

# Exercise 7: OOV Rate

import re

def tokenize(text):
    return re.findall(
        r"[a-z']+",
        text.lower()
    )


def calculate_oov_rate(
        training_text,
        test_sentence):

    training_tokens = tokenize(
        training_text
    )

    test_tokens = tokenize(
        test_sentence
    )

    # Training vocabulary
    vocabulary = set(training_tokens)

    # Find OOV words
    oov_words = [
        word
        for word in test_tokens
        if word not in vocabulary
    ]

    oov_rate = (
        len(oov_words)
        / len(test_tokens)
    )

    return oov_rate, oov_words


training_text = """
the quick brown fox jumps over the lazy dog
the dog barks at the fox
"""

test_sentence = """
the clever fox runs in the forest
"""

rate, oov_words = calculate_oov_rate(
    training_text,
    test_sentence
)

print("OOV Words:", oov_words)
print("OOV Rate:", round(rate, 4))
print("OOV Rate (%):", round(rate * 100, 2))

print("\n" + "="*60 + "\n")

# Exercise 8: Top 10 Unigram Frequency Distribution

import re
import matplotlib.pyplot as plt
from collections import Counter

corpus = """the quick brown fox jumps over the lazy dog
the dog barks at the fox
the quick fox runs away from the dog"""

tokens = re.findall(
    r"[a-z']+",
    corpus.lower()
)

# Count word frequencies
word_counts = Counter(tokens)

# Get top 10 words
top_10 = word_counts.most_common(10)

words = [
    item[0]
    for item in top_10
]

frequencies = [
    item[1]
    for item in top_10
]

# Print top 10 unigrams
print("Top 10 Unigrams:")
print("-" * 40)
for word, freq in top_10:
    print(f"{word:<15}{freq:<8}")

# Plot
plt.figure(figsize=(10, 6))

plt.bar(
    words,
    frequencies
)

plt.xlabel("Words")
plt.ylabel("Frequency")
plt.title("Top 10 Unigram Frequencies")

plt.xticks(
    rotation=45
)

plt.tight_layout()

plt.savefig('unigram_plot.png', dpi=100)
print("\nPlot saved as 'unigram_plot.png'")

print("\n" + "="*60 + "\n")

