"""OLS diagnostics of stimulus tendencies in raw model scores, not human means."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]


def english_design(data):
    """Unscaled shape contrasts, length interactions and planned comparisons."""
    coding = {
        "shape_i": {"mono": -1, "iamb": 1, "trochee": 0},
        "shape_t": {"mono": -1, "iamb": -1, "trochee": 2},
    }
    for name, values in coding.items():
        data[name] = data["shape"].map(values)
    models = {
        "paper": "(shape_i + shape_t)*long + theta",
        "expanded": "(shape_i + shape_t)*long*theta",
    }

    def condition(shape, length):
        return {"shape_i": coding["shape_i"][shape], "shape_t": coding["shape_t"][shape],
                "long": length, "theta": 0}  # Final f is the reference place.

    planned = []
    for shape in ["mono", "iamb", "trochee"]:
        settings = [(1, condition(shape, 1)), (-1, condition(shape, 0))]
        planned.append((f"Long − short: {shape}", settings))
    for length in [0, 1]:
        label = "long" if length else "short"
        settings = [(1, condition("iamb", length)), (-1, condition("mono", length))]
        planned.append((f"Iamb − mono: {label}", settings))
        settings = [(1, condition("trochee", length)),
                    (-.5, condition("mono", length)), (-.5, condition("iamb", length))]
        planned.append((f"Trochee − mean(mono,iamb): {label}", settings))
    return models, planned


def turkish_design():
    """Size/place models, vowel extensions and place-specific contrasts."""
    size = 'C(size, Treatment(reference="CVC"))'
    place = 'C(place, Treatment(reference="DOR"))'
    base = size + "*" + place
    models = {
        "base": base,
        "high": base + " + " + place + "*high",
        "back": base + " + " + place + "*back",
        "full": base + " + " + place + "*(high+back)",
        "rounding": base + " + " + place + "*(high+back+rounded)",
        "three_way": base + " + " + place + "*high*back + rounded",
    }
    planned = []
    for consonant_place in ["DOR", "LAB", "COR", "PAL"]:
        reference = {"size": "CVC", "place": consonant_place, "high": 0, "back": 0, "rounded": 0}
        for shape in ["CVCC", "CVCVC"]:
            settings = [(1, reference | {"size": shape}), (-1, reference)]
            planned.append((f"{shape} − CVC: {consonant_place}", settings))
        for feature in ["high", "back"]:
            settings = [(1, reference | {feature: 1}), (-1, reference)]
            planned.append((f"{feature} 1 − 0: {consonant_place}", settings))
    return models, planned


def interaction_blocks(result, language):
    """Identify coefficient positions for each joint Wald test."""
    blocks = {}
    for term, positions in result.model.data.design_info.term_name_slices.items():
        if ":" in term:
            blocks[term] = list(range(positions.start, positions.stop))
    names = list(result.params.index)
    if language == "turkish":
        blocks["all_vowel_terms"] = [index for index, term in enumerate(names)
                                     if any(feature in term for feature in ["high", "back", "rounded"])]
    elif language == "english":
        blocks["shape_by_length"] = [index for index, term in enumerate(names)
                                      if "shape_" in term and "long" in term and "theta" not in term]
        blocks["extra_place_interactions"] = [index for index, term in enumerate(names)
                                               if ":" in term and "theta" in term]
    return blocks


def contrast_vector(result, data, settings):
    """A weighted sum of design rows: e.g. long minus short within one shape."""
    vector = np.zeros(len(result.params))
    for weight, condition in settings:
        row = data.iloc[[0]].copy()
        for predictor, value in condition.items():
            row[predictor] = value
        design_row = build_design_matrices([result.model.data.design_info], row)[0]
        vector += weight * np.asarray(design_row)[0]
    return vector


def run(case):
    language = case.split("_")[0]
    folder = ROOT / "results" / case
    items = pd.read_csv(ROOT / "inputs" / language / "items.csv")
    costs = pd.read_csv(folder / "scores.csv")
    data = items.merge(costs, on="item", validate="one_to_one")
    data["SR_raw"] = 1 / (1 + data.sr_alt_cost)
    data["combined_raw"] = 1 / ((1 + data.sr_alt_cost) * (1 + data.base_alt_cost))

    if language == "english":
        models, planned = english_design(data)
        contrast_model = "paper"
    elif language == "turkish":
        models, planned = turkish_design()
        contrast_model = "full"
    else:
        models = {"current": "mono + complex_coda + vowel_e + TR*tric"}
        planned = []
        contrast_model = None

    coefficients, tests, contrasts, fits = [], [], [], []
    for name, predictors in models.items():
        for outcome in ["SR_raw", "combined_raw"]:
            result = smf.ols(outcome + " ~ " + predictors, data).fit(cov_type="HC3", use_t=False)
            assert result.model.rank == len(result.params)
            assert np.isfinite(result.bse).all()
            fits.append({"specification": name, "score": outcome, "formula": predictors,
                         "n": int(result.nobs), "parameters": len(result.params)})
            intervals = result.conf_int()
            for term in result.params.index:
                coefficients.append({
                    "specification": name, "score": outcome, "term": term,
                    "beta": result.params[term], "SE": result.bse[term],
                    "z": result.tvalues[term], "p": result.pvalues[term],
                    "lower": intervals.loc[term, 0], "upper": intervals.loc[term, 1],
                })

            for block, positions in interaction_blocks(result, language).items():
                if not positions:
                    continue
                restrictions = np.eye(len(result.params))[positions]
                test = result.wald_test(restrictions, use_f=False, scalar=True)
                tests.append({"specification": name, "score": outcome, "block": block,
                              "df": len(positions), "chi2": float(test.statistic), "p": float(test.pvalue)})

            if name == contrast_model:
                for title, settings in planned:
                    vector = contrast_vector(result, data, settings)
                    estimate = float(vector @ result.params)
                    standard_error = float(np.sqrt(vector @ result.cov_params() @ vector))
                    z_value = estimate / standard_error
                    contrasts.append({
                        "score": outcome, "contrast": title, "beta": estimate, "SE": standard_error,
                        "z": z_value, "p": 2 * norm.sf(abs(z_value)),
                        "lower": estimate - 1.96 * standard_error, "upper": estimate + 1.96 * standard_error,
                    })

    outputs = {"ols_coefficients": coefficients, "ols_tests": tests,
               "ols_contrasts": contrasts, "ols_fits": fits}
    for filename, rows in outputs.items():
        pd.DataFrame(rows).to_csv(folder / (filename + ".csv"), index=False)
    print(case, "OLS saved", flush=True)


if __name__ == "__main__":
    cases = sys.argv[1:]
    if not cases:
        cases = sorted(folder.name for folder in (ROOT / "results").iterdir() if folder.is_dir())
    for case in cases:
        run(case)
