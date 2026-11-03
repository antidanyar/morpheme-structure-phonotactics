"""Categorical segment-and-feature bigram/trigram scoring."""
from functools import lru_cache
from itertools import product


def ngrams(word, length, pad=True):
    """Include word boundaries: a trigram model gets two # tokens at each edge."""
    tokens = tuple(word)
    if pad:
        boundary = ("#",) * (length - 1)
        tokens = boundary + tokens + boundary
    return [tokens[start:start + length] for start in range(len(tokens) - length + 1)]


def learn(words, features, pad=True, tier=None, mode="sf"):
    """Learn attested grams and return a function that counts violations.

    A feature gram chooses one valued feature from each segment. The default
    SF model counts missing segment grams and missing feature grams together.
    Training repetitions add no weight; repeated test violations each count.
    """
    def project(word):
        if tier is None:
            return tuple(word)
        return tuple(token for token in word if token in tier)

    segment_inventory = set()
    for word in words:
        for length in (2, 3):
            segment_inventory.update(ngrams(project(word), length, pad))

    feature_inventory = set()
    for gram in segment_inventory:
        feature_choices = [features[token] for token in gram]
        feature_inventory.update(product(*feature_choices))

    @lru_cache(None)
    def gram_cost(gram):
        segment_cost = 0
        if mode != "f":  # Feature-only mode omits the segment component.
            segment_cost = int(gram not in segment_inventory)

        feature_cost = 0
        if mode != "s":  # Segment-only mode omits the feature component.
            feature_choices = [features[token] for token in gram]
            for feature_gram in product(*feature_choices):
                feature_cost += int(feature_gram not in feature_inventory)
        return segment_cost + feature_cost

    def word_cost(word):
        total = 0
        for length in (2, 3):
            for gram in ngrams(project(word), length, pad):
                total += gram_cost(gram)
        return total

    return word_cost
