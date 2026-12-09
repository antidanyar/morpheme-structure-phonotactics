"""Induced inventories and exact segment/feature cost decompositions."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from functools import lru_cache
import gzip
from itertools import product
import json
from pathlib import Path
import sys

import pandas as pd


@dataclass(frozen=True)
class Setup:
    name: str
    selection: str
    policy: str
    harmony: str = "none"
    stress: str = "retained"
    paper: bool = False

    @property
    def language(self):
        return self.selection.split("_")[0]


TURKISH = {
    "turkish_back": "disharmony_back",
    "turkish_back_round": "disharmony_aware",
    "turkish_full": "full",
}
PRESETS = [
    Setup("english", "english", "voice_under", paper=True),
    Setup("russian_priv_minus", "russian_priv_minus", "priv_minus", paper=True),
    Setup("russian_priv_plus", "russian_priv_plus", "priv_plus"),
    *(Setup(case, case, "voice_under", harmony, paper=case == "turkish_back_round")
      for case, harmony in TURKISH.items()),
]
COMPONENTS = (("segment", 2), ("segment", 3), ("feature", 2), ("feature", 3))
MANUSCRIPT_ITEMS = {
    "english": {"bafe", "brunlif"},
    "russian_priv_minus": {'["бев", "b-v-a"]', '["багожб", "b-a-g-zh-b-a"]',
                           '["пошн", "p-sh-n-a"]', '["пшон", "p-sh-n-a"]'},
    "turkish_back_round": {"jaat", "kunup", "tup", "mesek", "nuk", "tyryʧ"},
}
MISSING_HEADER = ("grammar", "kind", "n", "sequence", "item", "start",
                  "candidate_window", "candidate_form")


def parse_forms(frame, fields):
    for field in fields:
        frame[field] = frame[field].str.split().map(tuple)


def analyze(ngram, learn, grammar, training, features, candidates, writers, sample_limit, focus):
    """Export witnesses and candidate costs for one grammar."""
    legal, sample, decomposition, token_values, focus_writer = writers
    segments = {}
    for key, role, word in training:
        for length in (2, 3):
            for window in ngram(word, length):
                segments.setdefault(window, (key, role, word))
    valued_features = {}
    for window, witness in segments.items():
        legal.writerow((grammar, "segment", len(window), " ".join(window), " ".join(window),
                        witness[0], witness[1], " ".join(witness[2])))
        for sequence in product(*(features[token] for token in window)):
            valued_features.setdefault(sequence, (window, witness))
    for sequence, (window, witness) in valued_features.items():
        legal.writerow((grammar, "feature", len(sequence), " ".join(sequence), " ".join(window),
                        witness[0], witness[1], " ".join(witness[2])))

    used_tokens = {token for window in segments for token in window}
    used_tokens.update(token for _, word in candidates for token in word)
    for token in sorted(used_tokens):
        token_values.writerow((grammar, token, " ".join(features[token])))

    @lru_cache(None)
    def feature_window(window):
        sequences = tuple(product(*(features[token] for token in window)))
        missing = tuple(sequence for sequence in sequences if sequence not in valued_features)
        return len(sequences), missing

    # Verify each exported component against the scoring implementation.
    training_words = [word for _, _, word in training]
    reference_scorers = [learn(training_words, features, mode=mode) for mode in ("sf", "s", "f")]
    samples = {component: set() for component in COMPONENTS}
    totals = Counter()
    scores = {}
    for item, word in candidates:
        counts = Counter()
        for length in (2, 3):
            for position, window in enumerate(ngram(word, length), start=1 - length):
                possible, missing_features = feature_window(window)
                counts["feature_possible", length] += possible
                missing = [("feature", missing_features)]
                if window not in segments:
                    missing.append(("segment", (window,)))
                for kind, sequences in missing:
                    component = kind, length
                    counts[component] += len(sequences)
                    selected = samples[component]
                    for sequence in sequences:
                        if item not in focus and len(selected) >= sample_limit:
                            break
                        row = (grammar, kind, length, " ".join(sequence), item, position,
                               " ".join(window), " ".join(word))
                        if item in focus:
                            focus_writer.writerow(row)
                        if sequence not in selected and len(selected) < sample_limit:
                            sample.writerow(row)
                            selected.add(sequence)
        segment = counts["segment", 2] + counts["segment", 3]
        feature = counts["feature", 2] + counts["feature", 3]
        combined = segment + feature
        if [combined, segment, feature] != [score(word) for score in reference_scorers]:
            raise AssertionError((grammar, item, word, counts))
        scores[item] = combined
        decomposition.writerow((grammar, item, " ".join(word),
                                *(counts[c] for c in COMPONENTS),
                                counts["feature_possible", 2], counts["feature_possible", 3],
                                segment, feature, combined))
        totals.update(counts)
    return scores, {
        "training_forms": len(training), "candidate_forms": len(candidates),
        "licensed": {f"{kind}{n}": sum(len(g) == n for g in inventory)
                     for kind, inventory in (("segment", segments), ("feature", valued_features))
                     for n in (2, 3)},
        "missing_occurrences": {f"{kind}{n}": totals[kind, n] for kind, n in COMPONENTS},
        "feature_projections": {str(n): totals["feature_possible", n] for n in (2, 3)},
        "sample_types": {f"{kind}{n}": len(examples) for (kind, n), examples in samples.items()},
    }


def run(setup, library, output, scorer, phonotactics, sample_limit):
    folder = output / setup.name
    folder.mkdir(parents=True, exist_ok=True)
    inputs = library / "inputs" / setup.language
    lex = scorer.select_lexicon(pd.read_csv(inputs / "lexicon.csv"), setup.selection)
    items = pd.read_csv(inputs / "items.csv", dtype={"item": str})
    trials = pd.read_csv(inputs / "trials.csv", usecols=["item"], dtype={"item": str})
    items = items.loc[items.item.isin(trials.item)].sort_values("item")
    values = json.loads((inputs / "features.json").read_text())
    features = {token: tuple(fs) for token, fs in values.items()}
    parse_forms(lex, ["base", "deriv"])
    parse_forms(items, ["base", "sr_alt"])
    sr, ur = scorer.prepare_urs(lex, items, features, setup.selection)
    use_ur = lex.loc[lex.use_ur] if setup.language == "russian" else lex
    product_training = [(key, field, word) for field in ("base", "deriv")
                        for key, word in zip(lex.key, lex[field])]
    under_training = [(key, "ur", word) for key, word in zip(use_ur.key, use_ur.ur)]
    groups = (("product_SR", product_training, sr, "sr_alt", "sr_alt_cost"),
              ("stem_UR", under_training, ur, "ur", "base_alt_cost"))
    published_costs = library / "results" / setup.name / "scores.csv"
    expected = pd.read_csv(published_costs, dtype={"item": str}).set_index("item") if published_costs.is_file() else None
    report = {}
    with (gzip.open(folder / "licit_ngrams.csv.gz", "wt", newline="") as legal,
          (folder / "illicit_ngrams_sample.csv").open("w", newline="") as sample,
          (folder / "candidate_decomposition.csv").open("w", newline="") as decomposition,
          (folder / "token_features.csv").open("w", newline="") as token_values,
          (folder / "manuscript_examples.csv").open("w", newline="") as focus_file):
        writers = tuple(map(csv.writer, (legal, sample, decomposition, token_values, focus_file)))
        for writer, headers in zip(writers, [
            ("grammar", "kind", "n", "sequence", "witness_window", "lexical_key", "role", "lexical_form"),
            MISSING_HEADER,
            ("grammar", "item", "candidate_form", "missing_segment2", "missing_segment3",
             "missing_feature2", "missing_feature3", "possible_feature2", "possible_feature3",
             "segment_cost", "feature_cost", "sf_cost"),
            ("grammar", "token", "valued_features"),
            MISSING_HEADER,
        ]):
            writer.writerow(headers)
        for grammar, training, fs, column, expected_column in groups:
            costs, report[grammar] = analyze(
                phonotactics.ngrams, phonotactics.learn, grammar, training, fs,
                list(zip(items.item, items[column])), writers, sample_limit,
                MANUSCRIPT_ITEMS.get(setup.name, set()),
            )
            if expected is not None:
                assert pd.Series(costs).eq(expected.loc[list(costs), expected_column]).all(), setup.name

    metadata = vars(setup) | {"scored_items": len(items), "stored_scores_checked": expected is not None,
                              "grammars": report}
    (folder / "summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(setup.name, len(items), "items checked", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scope", choices=("paper", "all"), default="all")
    parser.add_argument("--sample", type=int, default=40, help="distinct missing sequences per grammar, component and n")
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    output = args.output or args.library / "constraints_rebuilt"
    if args.sample < 1:
        parser.error("--sample must be positive")
    sys.path.insert(0, str(args.library.resolve() / "scoring"))
    import phonotactics
    import score

    setups = {setup.name: setup for setup in PRESETS}
    if args.cases:
        if unknown := sorted(set(args.cases) - setups.keys()):
            parser.error("unknown setups: " + ", ".join(unknown))
        cases = [setups[case] for case in args.cases]
    elif args.scope == "paper":
        cases = [setup for setup in PRESETS if setup.paper]
    else:
        cases = list(setups.values())

    output.mkdir(parents=True, exist_ok=True)
    with (output / "setups.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, vars(cases[0]))
        writer.writeheader()
        writer.writerows(vars(setup) for setup in cases)
    for setup in cases:
        run(setup, args.library, output, score, phonotactics, args.sample)


if __name__ == "__main__":
    main()
