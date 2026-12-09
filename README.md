# The phonotactics of exceptional segments

Replication files for the three case studies in Section 2.

| Case study | Main configuration | Comparisons |
| --- | --- | --- |
| English stem-final voicing | [Voice underspecification with stress retained](constraints/english/) |  |
| Russian vowel deletion | [Privative minus](constraints/russian_priv_minus/) | [Privative plus](constraints/russian_priv_plus/) |
| Turkish voicing | [Predictable BACK and ROUND omitted](constraints/turkish_back_round/) | [BACK only](constraints/turkish_back/), [fully specified vowels](constraints/turkish_full/) |

### Induced constraints

The [constraints directory](constraints/) is organized by configuration, as shown above. Each configuration directory contains licensed n-grams with lexical witnesses (`licit_ngrams.csv.gz`), examples of unlicensed n-grams in nonce candidates (`illicit_ngrams_sample.csv`), the feature specifications used in scoring (`token_features.csv`), and per-item violation counts (`candidate_decomposition.csv`). The [Section 2 example index](constraints/section2_examples.csv) gives the exact scorer tokens for the examples in the paper.

### Inputs to the model

The [inputs directory](inputs/) has one folder per language. Each contains `lexicon.csv` (lexical paradigms), `features.json` (base feature inventory used to construct the run-specific specifications below), `items.csv` (nonce candidates), and `trials.csv` (judgments) from Becker, Nevins & Levine (2012), Becker & Gouskova (2016), and Becker, Ketrez & Nevins (2011).

### Feature specifications used in scoring

The tables below give the feature values supplied to the scorer after constructing the representations for each run. The `grammar` column identifies the surface product inventory (`product_SR`) or the underlying stem inventory (`stem_UR`). Each row gives the model token and its valued features. An omitted value is absent from the list.

| Configuration | Exact feature values |
| --- | --- |
| English | [Feature specifications](constraints/english/token_features.csv) |
| Russian, privative minus | [Feature specifications](constraints/russian_priv_minus/token_features.csv) |
| Russian, privative plus | [Feature specifications](constraints/russian_priv_plus/token_features.csv) |
| Turkish, BACK and ROUND | [Feature specifications](constraints/turkish_back_round/token_features.csv) |
| Turkish, BACK only | [Feature specifications](constraints/turkish_back/token_features.csv) |
| Turkish, fully specified vowels | [Feature specifications](constraints/turkish_full/token_features.csv) |

### Evaluation pipelines

The [evaluation directory](evaluation/) contains [statistics.py](evaluation/statistics.py) for correlations and AUC, [fit.R](evaluation/fit.R) for mixed-effects fits, and [stimuli.py](evaluation/stimuli.py) for stimulus regressions. The [scoring directory](scoring/) generates the candidate scores these scripts use.

## Reproduce the analyses

Install [Python dependencies](requirements.txt) and the R packages `lme4` and `ordinal`. Run from this directory.

```sh
python scoring/score.py english russian_priv_minus russian_priv_plus turkish_back_round turkish_back turkish_full
python evaluation/statistics.py
Rscript evaluation/fit.R
python evaluation/stimuli.py
python scoring/constraint_diagnostics.py --output constraints_rebuilt
```

Scores, correlations, AUC, mixed-effects fits, and stimulus regressions are written to `results/`. Regenerated n-gram and feature files go to `constraints_rebuilt/`.
