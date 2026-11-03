# Replication: surface and underlying phonotactics

This repository learns morpheme-structure phonotactic scores for English,
Russian and Turkish and evaluates them against experimental judgments.
Replication starts from the supplied **phonemic inputs**, not from saved scores.

## Requirements and workflow

Python 3.13 or 3.14 and R are required. Run the following commands from the
repository's top-level directory, which contains this README:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
Rscript -e 'install.packages(c("lme4","ordinal"), repos="https://cloud.r-project.org")'

python scoring/score.py
OPENBLAS_NUM_THREADS=1 python evaluation/statistics.py
Rscript evaluation/fit.R
python evaluation/stimuli.py
```

The scoring command runs the five main specifications below. Evaluation commands
process every scored specification in `results/`. Each command also accepts case
names, for example `python scoring/score.py turkish_back_round` or
`Rscript evaluation/fit.R english`. Commands overwrite their own outputs; they
do not modify inputs.

## Files and specifications

- `scoring/`: n-gram learning, representation construction and candidate scoring.
- `evaluation/`: paired bootstrap statistics, judgment models and stimulus OLS.
- `inputs/`: lexical pairs, candidate forms, features, design codes and judgments.
- `results/<case>/`: generated costs, training/candidate URs and evaluation CSVs.

| Case | Representational assumptions |
| --- | --- |
| `english` | Alternating F lacks voice; lexical stress retained; majority lexical variants |
| `russian_priv_minus` | Alternating e_flt/o_flt lack F; regular segments carry −F |
| `russian_priv_plus` | Alternating e_flt/o_flt carry +F; regular segments lack F |
| `turkish_back` | Alternating K lacks voice; omit matching noninitial BACK |
| `turkish_back_round` | As above; also omit matching ROUND on later high vowels |

Turkish feature deletion compares consecutive original vowels, retaining
mismatches and first-vowel specifications. Both variants of 103 vacillators enter
the main lexicon. `python scoring/score.py all` additionally runs:
`turkish_full` (no vowel-feature deletion), `turkish_blanket_back` (blanket BACK
deletion), `turkish_no_vacillators`, and `turkish_random_half`. The last two use
BACK+ROUND; the half split assigns 52 alternating and 51 nonalternating entries
with seed 20261103. Both SR and UR grammars change with these lexical controls.

## Calculations and outputs

SR training contains base and inflected forms; UR training contains stems.
The learner counts unattested segment and feature bigrams and trigrams, with
word-boundary padding. Attestation is categorical, not frequency-weighted.
Candidate scores are
`Q_SR = 1/(1+C_SR)` and `Q_combined = 1/[(1+C_SR)(1+C_UR)]`. They evaluate the
alternating candidate alone, not a normalized choice between candidates.

| Script | Analysis | Main output files |
| --- | --- | --- |
| `scoring/score.py` | Learn and score SR/UR n-grams | `scores.csv`, `trials.csv`, `candidate_urs.csv`, `training_urs.csv` |
| `evaluation/statistics.py` | Pearson raw/log Q, Spearman, tau-b, binary AUC | `correlations.csv`, `differences.csv`, `auc*.csv` |
| `evaluation/fit.R` | One log-Q coefficient + participant/item intercepts | `metrics.csv`, `diagnostics.csv`, `*_coefficients.csv` |
| `evaluation/stimuli.py` | Raw-Q OLS with unscaled stimulus predictors | `ols_coefficients.csv`, `ols_tests.csv`, `ols_contrasts.csv`, `ols_fits.csv` |

Bootstrap intervals use 2,000 paired participant/material resamples, seed
20260924, with learned scores fixed. Russian AUC weights derived forms; Turkish
AUC weights items. Judgment models use ordinal logit for English and binomial
logit otherwise, with Laplace approximation. Negative combined-minus-SR AIC/BIC
differences favor the combined model. OLS uses HC3 covariance, normal coefficient
tests and joint Wald tests. Conditional contrasts compare fitted model-score
conditions, not human effect magnitudes. No OLS on human means, multiplicity
correction, held-out evaluation or training-uncertainty bootstrap is included.

## Data sources and scope

The inputs derive from Becker, Nevins & Levine (2012), Becker, Ketrez & Nevins
(2011), and Becker & Gouskova (2016), including materials retained with
[Kasenov (2026)](https://github.com/antidanyar/msp). Earlier transcription and data
normalization are outside this pipeline. Russian retains the inherited UR
exclusion `k o_flt ch a n` (`use_ur=False`); F policies apply across its nonboundary
inventory. Turkish lexical possessives are normalized to the experiment's
third-person suffix shape; the `imdat` source repair is retained. Redistribution
of the experimental data remains subject to the source permissions.

## Statement on AI use

The material in this repository builds on the code in [Kasenov (2026)](https://github.com/antidanyar/msp) and has been written with extensive help of generative AI tools (such as OpenAI's Codex). The author reviewed the material and thus takes full responsibility for any mistakes and inaccuracies in the final scripts. 
