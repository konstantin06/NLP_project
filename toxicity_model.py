"""Text features and the shared logistic objective for baseline and soft-DP."""

import heapq
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer


def fit_tfidf(texts, *, max_features, min_df, sublinear_tf):
    settings = {
        "analyzer": "word", "ngram_range": (1, 1), "lowercase": True,
        "smooth_idf": True, "sublinear_tf": sublinear_tf, "norm": "l2", "dtype": np.float64,
    }
    analyzer = TfidfVectorizer(**settings).build_analyzer()
    document_frequencies = Counter()
    documents = 0
    for text in texts:
        document_frequencies.update(set(analyzer(text or "")))
        documents += 1

    eligible = ((token, count) for token, count in document_frequencies.items() if count >= min_df)
    selected = heapq.nsmallest(max_features, eligible, key=lambda item: (-item[1], item[0]))
    if not selected:
        raise ValueError("Training data yielded an empty TF-IDF vocabulary.")
    vocabulary = {token: index for index, (token, _) in enumerate(selected)}
    frequencies = np.array([count for _, count in selected], dtype=np.float64)
    vectorizer = TfidfVectorizer(vocabulary=vocabulary, **settings)
    vectorizer.idf_ = np.log((1 + documents) / (1 + frequencies)) + 1
    return vectorizer


def group_contrasts(membership):
    """Columns encode means over known mentions (+) and known complements (-)."""
    mentioned = membership == 1
    complement = membership == 0
    mentioned_counts = mentioned.sum(axis=0)
    complement_counts = complement.sum(axis=0)
    if mentioned.shape[1] == 0 or np.any(mentioned_counts == 0) or np.any(complement_counts == 0):
        raise ValueError("Soft-DP requires a nonempty group and known complement for each slice.")
    return mentioned / mentioned_counts - complement / complement_counts


def logistic_objective(parameters, matrices, labels, l2, dp_lambda, contrasts=None):
    weights = parameters[:-1]
    logits = np.concatenate([matrix @ weights for matrix in matrices]) + parameters[-1]
    probabilities = expit(logits)
    value = np.mean(np.logaddexp(0, logits) - labels * logits) + 0.5 * l2 * (weights @ weights)
    derivative = (probabilities - labels) / labels.size
    if dp_lambda > 0:
        gaps = contrasts.T @ probabilities
        value += dp_lambda * np.mean(gaps ** 2)
        derivative += (2 * dp_lambda / gaps.size) * (contrasts @ gaps) * probabilities * (1 - probabilities)

    gradient = np.empty_like(parameters)
    gradient[:-1] = l2 * weights
    gradient[-1] = derivative.sum()
    offset = 0
    for matrix in matrices:
        end = offset + matrix.shape[0]
        gradient[:-1] += matrix.T @ derivative[offset:end]
        offset = end
    return value, gradient


def fit_logistic(matrices, labels, *, l2, dp_lambda, max_iter, gtol, ftol,
                 group_membership=None, callback=None):
    if not matrices or sum(matrix.shape[0] for matrix in matrices) != labels.size:
        raise ValueError("Training feature rows and labels must match.")
    prevalence = labels.mean()
    if not 0 < prevalence < 1:
        raise ValueError("Logistic training requires both toxicity classes.")
    if not np.isfinite(dp_lambda) or dp_lambda < 0:
        raise ValueError("The soft-DP weight must be finite and nonnegative.")
    contrasts = None
    if dp_lambda > 0:
        if group_membership is None or group_membership.ndim != 2 or group_membership.shape[0] != labels.size:
            raise ValueError("Soft-DP requires group membership aligned with the training rows.")
        contrasts = group_contrasts(group_membership)

    initial = np.zeros(matrices[0].shape[1] + 1)
    initial[-1] = np.log(prevalence / (1 - prevalence))
    return minimize(
        logistic_objective, initial, args=(matrices, labels, l2, dp_lambda, contrasts),
        method="L-BFGS-B", jac=True, callback=callback,
        options={"maxiter": max_iter, "gtol": gtol, "ftol": ftol},
    )


def predict_probabilities(matrix, parameters):
    return expit(matrix @ parameters[:-1] + parameters[-1])
