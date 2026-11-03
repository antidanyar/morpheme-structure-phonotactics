"""Learn separate SR and UR grammars, then score the alternating candidates."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from phonotactics import learn
from representations import exception_features, transform_turkish_ur

ROOT = Path(__file__).resolve().parents[1]
MAIN_CASES = [
    "english", "russian_priv_minus", "russian_priv_plus",
    "turkish_back", "turkish_back_round",
]
TURKISH_HARMONY = {
    "turkish_back": "disharmony_back",
    "turkish_back_round": "disharmony_aware",
    "turkish_full": "full",
    "turkish_blanket_back": "back",
    "turkish_no_vacillators": "disharmony_aware",
    "turkish_random_half": "disharmony_aware",
}
LEXICAL_CONTROLS = ["turkish_no_vacillators", "turkish_random_half"]
ALL_CASES = MAIN_CASES + ["turkish_full", "turkish_blanket_back"] + LEXICAL_CONTROLS


def select_lexicon(lexicon, case, output_folder):
    """Select English majority variants or the requested Turkish lexical control."""
    if case == "english":
        majority_rows = lexicon.groupby("key", sort=True).mass.idxmax()
        return lexicon.loc[majority_rows].copy()
    if case not in LEXICAL_CONTROLS:
        return lexicon

    keys = sorted(lexicon.loc[lexicon.vacillator, "key"].unique())
    if case == "turkish_no_vacillators":
        selected = lexicon.loc[~lexicon.vacillator].copy()
        assignments = ["excluded"] * len(keys)
    else:
        # One reproducible draw: 52 alternating and 51 nonalternating entries.
        shuffled_keys = np.random.default_rng(20261103).permutation(keys)
        alternating_keys = set(shuffled_keys[:52])
        desired_alternation = lexicon.key.isin(alternating_keys)
        keep = ~lexicon.vacillator | lexicon.alt.eq(desired_alternation)
        selected = lexicon.loc[keep].copy()
        assignments = ["alternating" if key in alternating_keys else "nonalternating" for key in keys]

    pd.DataFrame({"key": keys, "assignment": assignments}).to_csv(
        output_folder / "assignments.csv", index=False
    )
    return selected


def mark_final_consonant(word):
    """Mark a stem as alternating; voice removal happens in the feature dictionary."""
    return word[:-1] + (word[-1] + "_F",)


def prepare_urs(lexicon, items, features, case):
    """Construct stem URs and the feature inventories used by SR and UR learning."""
    language = case.split("_")[0]
    if language == "russian":
        # Russian UR strings are supplied in the input, including floating vowels.
        policy = case.removeprefix("russian_")
        for token, values in features.items():
            if token != "#":
                marked_token = token.replace("_flt", "_F")
                features[token] = exception_features(values, marked_token, policy)
        lexicon["ur"] = lexicon.ur.map(lambda word: tuple(word.split()))
        items["ur"] = items.ur_alt.map(lambda word: tuple(word.split()))
        return features, features

    lexicon["ur"] = [
        mark_final_consonant(row.base) if row.alt else row.base
        for row in lexicon.itertuples()
    ]
    # Every nonce item gets the stipulated alternating candidate, regardless of y.
    items["ur"] = items.base.map(mark_final_consonant)
    all_ur_words = list(lexicon.ur) + list(items.ur)
    for word in all_ur_words:
        for token in word:
            if token.endswith("_F"):
                features[token] = features[token[:-2]]

    ur_features = {}
    for token, values in features.items():
        ur_features[token] = values if token == "#" else exception_features(values, token, "voice_under")

    if language == "turkish":
        mapping = {}
        ur_features = {"#": features["#"]}
        harmony = TURKISH_HARMONY[case]
        for word in set(all_ur_words):
            mapping[word], transformed_features = transform_turkish_ur(word, features, harmony, "voice_under")
            ur_features.update(transformed_features)
        lexicon["ur"] = lexicon.ur.map(lambda word: mapping[word])
        items["ur"] = items.ur.map(lambda word: mapping[word])

    return features, ur_features


def run(case, surface_models):
    language = case.split("_")[0]
    input_folder = ROOT / "inputs" / language
    output_folder = ROOT / "results" / case
    output_folder.mkdir(parents=True, exist_ok=True)

    lexicon = pd.read_csv(input_folder / "lexicon.csv")
    items = pd.read_csv(input_folder / "items.csv")
    trials = pd.read_csv(input_folder / "trials.csv", dtype={"speaker": str})
    inventory = json.loads((input_folder / "features.json").read_text())
    features = {token: tuple(values) for token, values in inventory.items()}

    lexicon = select_lexicon(lexicon, case, output_folder)
    lexicon.to_csv(output_folder / "training_pairs.csv", index=False)
    for column in ["base", "deriv"]:
        lexicon[column] = lexicon[column].map(lambda word: tuple(word.split()))
    for column in ["base", "sr_alt", "sr_reg"]:
        items[column] = items[column].map(lambda word: tuple(word.split()))
    surface_features, ur_features = prepare_urs(lexicon, items, features, case)

    # Reuse identical Turkish SR grammars, but not grammars with different lexicons.
    surface_key = case
    if language == "turkish" and case not in LEXICAL_CONTROLS:
        surface_key = "turkish_shared"
    if surface_key not in surface_models:
        surface_words = list(lexicon.base) + list(lexicon.deriv)
        surface_models[surface_key] = learn(surface_words, surface_features)
    surface_cost = surface_models[surface_key]

    use_ur = lexicon.use_ur if language == "russian" else pd.Series(True, index=lexicon.index)
    training_words = list(lexicon.loc[use_ur, "ur"])
    underlying_cost = learn(training_words, ur_features)

    rows = []
    for item in items.itertuples():
        rows.append({
            "item": item.item,
            "sr_alt_cost": surface_cost(item.sr_alt),
            "base_alt_cost": underlying_cost(item.ur),
        })
    costs = pd.DataFrame(rows)
    costs.to_csv(output_folder / "scores.csv", index=False)
    scored_trials = trials.merge(costs, on="item", validate="many_to_one")
    scored_trials.to_csv(output_folder / "trials.csv", index=False)
    pd.DataFrame({"item": items.item, "ur": items.ur.map(" ".join)}).to_csv(
        output_folder / "candidate_urs.csv", index=False
    )
    pd.DataFrame({"key": lexicon.key, "ur": lexicon.ur.map(" ".join), "use_ur": use_ur}).to_csv(
        output_folder / "training_urs.csv", index=False
    )
    print(case, "scores saved", flush=True)


if __name__ == "__main__":
    requested = sys.argv[1:]
    cases = ALL_CASES if requested == ["all"] else requested or MAIN_CASES
    surface_models = {}
    for case in cases:
        assert case in ALL_CASES, "Unknown case: " + case
        run(case, surface_models)
