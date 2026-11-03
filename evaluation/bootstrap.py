"""Paired bootstrap intervals: resample participants and materials separately."""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata

SEED = 20260924
METRICS = ["pearson", "spearman", "kendall"]


def rank_values(values):
    """Round only for tie detection; floating-point noise must not split ties."""
    values = np.asarray(values, dtype=float)
    nonzero = np.where(values == 0, 1, np.abs(values))
    scale = 10.0 ** (np.floor(np.log10(nonzero)) - 11)
    return np.round(values / scale) * scale


def pearson_columns(predictions, responses):
    """Correlate each prediction column with one response vector."""
    predictions = predictions.copy()
    responses = responses.copy()
    predictions -= predictions.mean(axis=0)
    responses -= responses.mean()
    numerator = (predictions * responses[:, None]).sum(axis=0)
    denominator = np.sqrt((predictions * predictions).sum(axis=0) * (responses * responses).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        return numerator / denominator


def correlations(predictions, responses, ranking=None):
    """Return Pearson, Spearman and Kendall tau-b for each prediction column."""
    predictions = np.asarray(predictions, dtype=float)
    responses = np.asarray(responses, dtype=float)
    if len(responses) < 3:
        return np.full((3, predictions.shape[1]), np.nan)
    if ranking is None:
        ranking = predictions
    rounded = rank_values(ranking)
    pearson = pearson_columns(predictions, responses)
    spearman = pearson_columns(rankdata(rounded, axis=0), rankdata(responses))
    kendall = [kendalltau(rounded[:, column], responses, variant="b").statistic
               for column in range(predictions.shape[1])]
    return np.asarray([pearson, spearman, kendall])


def interval(values):
    """Percentile 95% interval and number of defined bootstrap estimates."""
    values = np.asarray(values)
    valid = values[np.isfinite(values)]
    if len(valid) == 0:
        return np.nan, np.nan, 0
    lower, upper = np.quantile(valid, [0.025, 0.975])
    return lower, upper, len(valid)


def evaluate(trials, scores, reps=2000):
    """Correlate fixed scores with item means, recomputing means in each draw.

    Scores are indexed by item. Trials contain item, speaker, family and y.
    A family draw duplicates all items belonging to that material family.
    """
    trials = trials.dropna(subset=["y"]).copy()
    assert trials.groupby("item").family.nunique().max() == 1
    means = trials.groupby("item").agg(mean=("y", "mean"), n=("y", "size"), family=("family", "first"))
    scores = scores.reindex(means.index)
    assert np.isfinite(scores.to_numpy()).all()

    # Raw and log scores have identical ranks, including the ties at Q=1.
    ranking = scores.copy()
    for column in scores:
        if column.endswith(":log_raw"):
            raw_column = column.replace(":log_raw", ":raw")
            ranking[column] = scores[raw_column]
    point = correlations(scores.to_numpy(), means["mean"].to_numpy(), ranking.to_numpy())

    # Store response sums and counts in participant-by-item matrices.
    speakers = sorted(trials.speaker.unique())
    speaker_ids = pd.Categorical(trials.speaker, categories=speakers).codes
    item_ids = pd.Categorical(trials.item, categories=means.index).codes
    response_sums = np.zeros((len(speakers), len(means)))
    response_counts = np.zeros_like(response_sums)
    np.add.at(response_sums, (speaker_ids, item_ids), trials.y.to_numpy())
    np.add.at(response_counts, (speaker_ids, item_ids), 1)
    family_ids, families = pd.factorize(means.family)

    rng = np.random.default_rng(SEED)
    draws = np.full((reps, 3, scores.shape[1]), np.nan)
    for draw in range(reps):
        speaker_weights = rng.multinomial(len(speakers), np.full(len(speakers), 1 / len(speakers)))
        family_weights = rng.multinomial(len(families), np.full(len(families), 1 / len(families)))
        counts = speaker_weights @ response_counts
        item_weights = family_weights[family_ids] * (counts > 0)
        sampled_items = np.repeat(np.arange(len(means)), item_weights)
        if len(sampled_items) < 3:
            continue
        sampled_means = (speaker_weights @ response_sums)[sampled_items] / counts[sampled_items]
        draws[draw] = correlations(
            scores.to_numpy()[sampled_items], sampled_means, ranking.to_numpy()[sampled_items]
        )

    rows = []
    for column, name in enumerate(scores.columns):
        row = {"model": name, "subset": "all", "n_items": len(means)}
        for metric_id, metric in enumerate(METRICS):
            lower, upper, valid = interval(draws[:, metric_id, column])
            row.update({metric: point[metric_id, column], metric + "_lo": lower,
                        metric + "_hi": upper, metric + "_valid": valid})
        rows.append(row)
    return pd.DataFrame(rows), means.join(scores), draws


def paired(draws, summary, columns, comparisons):
    """Subtract models within each shared draw, not interval endpoints."""
    overall = summary[summary.subset == "all"].set_index("model")
    rows = []
    for first, second in comparisons:
        first_id = columns.index(first)
        second_id = columns.index(second)
        for metric_id, metric in enumerate(METRICS):
            differences = draws[:, metric_id, first_id] - draws[:, metric_id, second_id]
            lower, upper, valid = interval(differences)
            rows.append({
                "first": first, "second": second, "metric": metric,
                "difference": overall.loc[first, metric] - overall.loc[second, metric],
                "lo": lower, "hi": upper, "valid": valid,
            })
    return pd.DataFrame(rows)


def auc_bootstrap(trials, predictions, comparisons, unit="item", cluster="family", reps=2000):
    """Binary AUC with equal unit weight and half credit for tied predictions.

    Reweight trials by participant multiplicity, normalize within each unit,
    and then apply material-cluster multiplicity. Russian units are derived forms.
    """
    speaker_ids, speakers = pd.factorize(trials.speaker)
    unit_ids, units = pd.factorize(trials[unit])
    cluster_ids, clusters = pd.factorize(trials[cluster])
    responses = trials.y.to_numpy()
    assert set(responses) <= {0, 1}

    # Bin tied predictions once so bootstrap draws do not need to sort again.
    score_groups = []
    for column in predictions:
        rounded = rank_values(predictions[column].to_numpy())
        _, group_ids = np.unique(rounded, return_inverse=True)
        score_groups.append(group_ids)

    def measure(speaker_weights, cluster_weights):
        weighted_counts = np.bincount(unit_ids, weights=speaker_weights[speaker_ids], minlength=len(units))
        weights = np.divide(
            speaker_weights[speaker_ids], weighted_counts[unit_ids],
            out=np.zeros(len(responses)), where=weighted_counts[unit_ids] > 0,
        )
        weights *= cluster_weights[cluster_ids]
        values = []
        for group_ids in score_groups:
            positive = np.bincount(group_ids, weights=weights * responses)
            negative = np.bincount(group_ids, weights=weights * (1 - responses))
            denominator = positive.sum() * negative.sum()
            negative_below = np.cumsum(negative) - negative / 2
            auc = np.sum(positive * negative_below) / denominator if denominator else np.nan
            values.append(auc)
        return values

    point = measure(np.ones(len(speakers)), np.ones(len(clusters)))
    rng = np.random.default_rng(SEED)
    draws = []
    for draw in range(reps):
        speaker_weights = rng.multinomial(len(speakers), np.ones(len(speakers)) / len(speakers))
        cluster_weights = rng.multinomial(len(clusters), np.ones(len(clusters)) / len(clusters))
        draws.append(measure(speaker_weights, cluster_weights))
    draws = np.asarray(draws)

    rows = []
    columns = list(predictions.columns)
    for column, name in enumerate(columns):
        lower, upper, valid = interval(draws[:, column])
        rows.append({"model": name, "auc": point[column], "lo": lower, "hi": upper, "valid": valid})
    differences = []
    for first, second in comparisons:
        first_id = columns.index(first)
        second_id = columns.index(second)
        lower, upper, valid = interval(draws[:, first_id] - draws[:, second_id])
        differences.append({"first": first, "second": second, "difference": point[first_id] - point[second_id],
                            "lo": lower, "hi": upper, "valid": valid})
    return pd.DataFrame(rows), pd.DataFrame(differences)
