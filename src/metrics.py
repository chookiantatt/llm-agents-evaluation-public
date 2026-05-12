import math


def is_hit_at_k(pred, gt, k):
    """
    Computes whether there is hit at k given list of predictions and list of ground truths.
    A hit is when at least one ground truth is within the at k predictions.

    Parameters:
    - pred: list
        list of prediction labels
    - gt: list
        list of ground truth labels
    - k: int
        number of top predictions to consider

    Returns:
    - hit: bool
        indicator of hits at k or not
    """
    if not isinstance(pred, list) or not isinstance(gt, list):
        raise TypeError("pred and gt must be list of labels")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    hit = len(set(pred[:k]) & set(gt)) != 0
    return hit


def hit_rate_at_k(pred, gt, k):
    """
    Computes hit rate at k given predictions and ground truths.
    Expects predictions and ground truths to be provided in a list of lists.

    Parameters:
    - pred: list[list]
        list of lists containing prediction labels
    - gt: list[list]
        list of lists containing ground truth labels
    - k: int
        number of top predictions to consider

    Returns:
    - hit_rate: float
        hit rate at k
    """
    if (
        not isinstance(pred, list)
        or not isinstance(gt, list)
        or not isinstance(pred[0], list)
        or not isinstance(gt[0], list)
    ):
        raise TypeError("pred and gt should be provided as list of lists")

    if len(pred) != len(gt):
        raise AssertionError("shape mismatch between pred and gt")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    n = len(pred)
    is_hits = [is_hit_at_k(pred[i], gt[i], k) for i in range(n) if gt[i]]
    hit_rate = sum(is_hits) / len(is_hits)
    return hit_rate


def get_ranks(pred, gt):
    """
    Obtains the ranks of every occurence of ground truth label in the predictions.
    Expects prediction labels to be sorted by confidence scores.

    Parameters:
    - pred: list
        list of prediction labels
    - gt: list
        list of ground truth labels

    Returns:
    - ranks: list[int]
        list of rank numbers
    """
    if not isinstance(pred, list) or not isinstance(gt, list):
        raise TypeError("pred and gt must be list of labels")

    ranks = [pred.index(label) + 1 for label in gt if label in pred]
    return ranks


def mean_reciprocal_rank(pred, gt):
    """
    Computes mean reciprocal rank given predictions and ground truths.
    Expects predictions and ground truths to be provided in a list of lists.
    If ground truth not in predictions, contributes 0 to the reciprocal ranks.

    Parameters:
    - pred: list[list]
        list of lists containing prediction labels
    - gt: list[list]
        list of lists containing ground truth labels

    Returns:
    - mrr: float
        mean reciprocal rank
    """
    if (
        not isinstance(pred, list)
        or not isinstance(gt, list)
        or not isinstance(pred[0], list)
        or not isinstance(gt[0], list)
    ):
        raise TypeError("pred and gt should be provided as list of lists")

    if len(pred) != len(gt):
        raise AssertionError("shape mismatch between pred and gt")

    n = len(pred)
    ranks = [get_ranks(pred[i], gt[i]) for i in range(n) if (pred[i] and gt[i])]
    min_ranks = [min(ranks_list) if ranks_list else 0 for ranks_list in ranks]
    reciprocal_ranks = [1 / x if x != 0 else 0 for x in min_ranks]
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    return mrr


def precision_at_k(pred, gt, k):
    """
    Computes precision at k given predictions and ground truths.

    Parameters:
    - pred: list
        list of prediction labels
    - gt: list
        list of ground truth labels
    - k: int
        number of top predictions to consider

    Returns:
    - precision: float
        precision score
    """
    if not isinstance(pred, list) or not isinstance(gt, list):
        raise TypeError("pred and gt must be list of labels")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    precision = len(set(pred[:k]) & set(gt)) / len(set(pred[:k]))
    return precision


def mean_precision_at_k(pred, gt, k):
    """
    Computes mean precision at k given predictions and ground truths.
    Expects predictions and ground truths to be provided in a list of lists.

    Parameters:
    - pred: list[list]
        list of lists containing prediction labels
    - gt: list[list]
        list of lists containing ground truth labels
    - k: int
        number of top predictions to consider

    Returns:
    - mean_precision: float
        mean precision score
    """
    if (
        not isinstance(pred, list)
        or not isinstance(gt, list)
        or not isinstance(pred[0], list)
        or not isinstance(gt[0], list)
    ):
        raise TypeError("pred and gt should be provided as list of lists")

    if len(pred) != len(gt):
        raise AssertionError("shape mismatch between pred and gt")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    n = len(pred)
    precisions_at_k = [precision_at_k(pred[i], gt[i], k) for i in range(n) if gt[i]]
    mean_precision = sum(precisions_at_k) / len(precisions_at_k)
    return mean_precision


def recall_at_k(pred, gt, k):
    """
    Computes recall at k given predictions and ground truths.

    Parameters:
    - pred: list
        list of prediction labels
    - gt: list
        list of ground truth labels
    - k: int
        number of top predictions to consider

    Returns:
    - recall: float
        recall score
    """
    if not isinstance(pred, list) or not isinstance(gt, list):
        raise TypeError("pred and gt must be list of labels")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    recall = len(set(pred[:k]) & set(gt)) / len(set(gt[:k]))
    return recall


def mean_recall_at_k(pred, gt, k):
    """
    Computes mean recall at k given predictions and ground truths.
    Expects predictions and ground truths to be provided in a list of lists.

    Parameters:
    - pred: list[list]
        list of lists containing prediction labels
    - gt: list[list]
        list of lists containing ground truth labels
    - k: int
        number of top predictions to consider

    Returns:
    - mean_recall: float
        mean recall score
    """
    if (
        not isinstance(pred, list)
        or not isinstance(gt, list)
        or not isinstance(pred[0], list)
        or not isinstance(gt[0], list)
    ):
        raise TypeError("pred and gt should be provided as list of lists")

    if len(pred) != len(gt):
        raise AssertionError("shape mismatch between pred and gt")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    n = len(pred)
    recalls_at_k = [recall_at_k(pred[i], gt[i], k) for i in range(n) if gt[i]]
    mean_recall = sum(recalls_at_k) / len(recalls_at_k)
    return mean_recall


def fbeta_score_at_k(pred, gt, k, beta=1):
    """
    Computes F-beta score at k given predictions and ground truths.
    Weighted harmonic mean of precision and recall at k.
    The beta parameter represents the ratio of recall importance to precision importance.
    beta > 1 gives more weight to recall, while beta < 1 favours precision. beta=1 gives F-score.

    Parameters:
    - pred: list
        list of prediction labels
    - gt: list
        list of ground truth labels
    - k: int
        number of top predictions to consider
    - beta: int
        determines weight of recall in the combined score

    Returns:
    - fbeta_score: float
        F-beta score
    """
    if not isinstance(pred, list) or not isinstance(gt, list):
        raise TypeError("pred and gt must be list of labels")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    precision = precision_at_k(pred, gt, k)
    recall = recall_at_k(pred, gt, k)
    fbeta_score = 0.0

    if precision + recall != 0:
        fbeta_score = ((1 + beta**2) * (precision * recall)) / (
            beta**2 * (precision + recall)
        )

    return fbeta_score


def mean_fbeta_score_at_k(pred, gt, k, beta=1):
    """
    Computes mean F-beta score at k given predictions and ground truths.
    Expects predictions and ground truths to be provided in a list of lists.

    Parameters:
    - pred: list[list]
        list of lists containing prediction labels
    - gt: list[list]
        list of lists containing ground truth labels
    - k: int
        number of top predictions to consider
    - beta: int
        determines weight of recall in the combined score

    Returns:
    - mean_fbeta_score: float
        mean F-beta score
    """
    if (
        not isinstance(pred, list)
        or not isinstance(gt, list)
        or not isinstance(pred[0], list)
        or not isinstance(gt[0], list)
    ):
        raise TypeError("pred and gt should be provided as list of lists")

    if len(pred) != len(gt):
        raise AssertionError("shape mismatch between pred and gt")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    n = len(pred)
    fbeta_scores_at_k = [
        fbeta_score_at_k(pred[i], gt[i], k, beta) for i in range(n) if gt[i]
    ]
    mean_fbeta_score = sum(fbeta_scores_at_k) / len(fbeta_scores_at_k)
    return mean_fbeta_score


def f_score_at_k(pred, gt, k):
    """
    Computes F-score at k given predictions and ground truth.
    Weighted harmonic mean of precision and recall at k.

    Parameters:
    - pred: list
        list of prediction labels
    - gt: list
        list of ground truth labels
    - k: int
        number of top predictions to consider

    Returns:
    - f_score: float
        F-score
    """
    if not isinstance(pred, list) or not isinstance(gt, list):
        raise TypeError("pred and gt must be list of labels")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    f_score = fbeta_score_at_k(pred, gt, k, beta=1)
    return f_score


def mean_f_score_at_k(pred, gt, k):
    """
    Computes mean F score at k given predictions and ground truths.
    Expects predictions and ground truths to be provided in a list of lists.

    Parameters:
    - pred: list[list]
        list of lists containing prediction labels
    - gt: list[list]
        list of lists containing ground truth labels
    - k: int
        number of top predictions to consider

    Returns:
    - mean_f_score: float
        mean F-score
    """
    if (
        not isinstance(pred, list)
        or not isinstance(gt, list)
        or not isinstance(pred[0], list)
        or not isinstance(gt[0], list)
    ):
        raise TypeError("pred and gt should be provided as list of lists")

    if len(pred) != len(gt):
        raise AssertionError("shape mismatch between pred and gt")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    mean_f_score = mean_fbeta_score_at_k(pred=pred, gt=gt, k=k, beta=1)
    return mean_f_score


def average_precision(pred, gt):
    """
    Computes average precision given predictions and ground truths.

    Parameters:
    - pred: list
        list of prediction labels
    - gt: list
        list of ground truth labels

    Returns:
    - ap: float
        average precision
    """
    if not isinstance(pred, list) or not isinstance(gt, list):
        raise TypeError("pred and gt must be list of labels")

    n = len(pred)
    is_relevant_at_k = [1 if pred[i] in gt else 0 for i in range(n)]
    num_relevant_docs = sum(is_relevant_at_k)

    ap = 0.0

    if num_relevant_docs:
        precisions_at_k = [precision_at_k(pred, gt, i + 1) for i in range(n)]
        sum_product_precisions = sum(
            [precisions_at_k[i] * is_relevant_at_k[i] for i in range(n)]
        )
        ap = sum_product_precisions / num_relevant_docs

    return ap


def mean_average_precision(pred, gt):
    """
    Computes mean average precision given predictions and ground truths.
    Expects predictions and ground truths to be provided in a list of lists.

    Parameters:
    - pred: list[list]
        list of lists containing prediction labels
    - gt: list[list]
        list of lists containing ground truth labels

    Returns:
    - mean_ap: float
        mean average precision
    """
    if (
        not isinstance(pred, list)
        or not isinstance(gt, list)
        or not isinstance(pred[0], list)
        or not isinstance(gt[0], list)
    ):
        raise TypeError("pred and gt should be provided as list of lists")

    if len(pred) != len(gt):
        raise AssertionError("shape mismatch between pred and gt")

    n = len(pred)
    average_precisions = [average_precision(pred[i], gt[i]) for i in range(n) if gt[i]]
    mean_ap = sum(average_precisions) / len(average_precisions)
    return mean_ap


def cumulative_gain_at_k(pred, gt, k):
    """
    Computes cumulative gain at k given predictions and ground truths.
    Assigns binary graded relevance scores.

    Parameters:
    - pred: list
        list of prediction labels
    - gt: list
        list of ground truth labels
    - k: int
        number of top predictions to consider

    Returns:
    - cumulative_gain: float
        cumulative gain score
    """
    if not isinstance(pred, list) or not isinstance(gt, list):
        raise TypeError("pred and gt must be list of labels")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    graded_relevance = [1 if label in gt else 0 for label in pred[:k]]
    cumulative_gain = sum(graded_relevance)
    return cumulative_gain


def discounted_cumulative_gain_at_k(pred, gt, k):
    """
    Computes discounted cumulative gain at k given predictions and ground truths.

    Parameters:
    - pred: list
        list of prediction labels
    - gt: list
        list of ground truth labels
    - k: int
        number of top predictions to consider

    Returns:
    - discounted_cumulative_gain: float
        discounted cumulative gain score
    """
    if not isinstance(pred, list) or not isinstance(gt, list):
        raise TypeError("pred and gt must be list of labels")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    graded_relevance = [1 if label in gt else 0 for label in pred[:k]]
    reduction_factor = [math.log(i + 1, 2) for i in range(1, k + 1)]
    discounted_cumulative_gain = sum(
        [graded_relevance[i] / reduction_factor[i] for i in range(k)]
    )
    return discounted_cumulative_gain


def normalized_discounted_cumulative_gain_at_k(pred, gt, k):
    """
    Computes normalized discounted cumulative gain at k given predictions and ground truths.

    Parameters:
    - pred: list
        list of prediction labels
    - gt: list
        list of ground truth labels
    - k: int
        number of top predictions to consider

    Returns:
    - normalized_discounted_cumulative_gain: float
        normalized discounted cumulative gain score
    """
    if not isinstance(pred, list) or not isinstance(gt, list):
        raise TypeError("pred and gt must be list of labels")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    normalized_discounted_cumulative_gain = 0.0

    if gt:
        dcg = discounted_cumulative_gain_at_k(pred, gt, k)
        ideal_graded_relevance = [0 for i in range(k)]
        for i in range(min(len(gt), k)):
            ideal_graded_relevance[i] = 1
        reduction_factor = [math.log(i + 1, 2) for i in range(1, k + 1)]
        idcg = sum([ideal_graded_relevance[i] / reduction_factor[i] for i in range(k)])
        normalized_discounted_cumulative_gain = dcg / idcg

    return normalized_discounted_cumulative_gain


def mean_normalized_discounted_cumulative_gain_at_k(pred, gt, k):
    """
    Computes mean normalized discounted cumulative gain at k given predictions and ground truths.
    Expects predictions and ground truths to be provided in a list of lists.

    Parameters:
    - pred: list[list]
        list of lists containing prediction labels
    - gt: list[list]
        list of lists containing ground truth labels
    - k: int
        number of top predictions to consider

    Returns:
    - mean_ndcg: float
        mean normalized discounted cumulative gain score
    """
    if (
        not isinstance(pred, list)
        or not isinstance(gt, list)
        or not isinstance(pred[0], list)
        or not isinstance(gt[0], list)
    ):
        raise TypeError("pred and gt should be provided as list of lists")

    if len(pred) != len(gt):
        raise AssertionError("shape mismatch between pred and gt")

    if not isinstance(k, int):
        raise TypeError("k must be an integer")

    n = len(pred)
    ndcg = [
        normalized_discounted_cumulative_gain_at_k(pred[i], gt[i], k)
        for i in range(n)
        if gt[i]
    ]
    mean_ndcg = sum(ndcg) / len(ndcg)
    return mean_ndcg
