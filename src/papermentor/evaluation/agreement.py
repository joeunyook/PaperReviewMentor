"""Agreement between human and LLM rubric scores (ordinal 1-5), per criterion."""
import numpy as np

SCALE = (1, 2, 3, 4, 5)


def quadratic_weighted_kappa(a, b, labels=SCALE) -> float:
    """Cohen's kappa with quadratic weights: 1 = perfect agreement, 0 = chance level.
    Larger disagreements are penalized more, which suits ordinal scales."""
    index = {label: i for i, label in enumerate(labels)}
    n = len(labels)
    observed = np.zeros((n, n))
    for x, y in zip(a, b):
        observed[index[x], index[y]] += 1
    weights = np.array([[(i - j) ** 2 / (n - 1) ** 2 for j in range(n)] for i in range(n)])
    expected = np.outer(observed.sum(1), observed.sum(0)) / observed.sum()
    denominator = (weights * expected).sum()
    return float(1 - (weights * observed).sum() / denominator) if denominator else 1.0


def agreement(human, llm) -> dict:
    human, llm = np.asarray(human, dtype=int), np.asarray(llm, dtype=int)
    diff = np.abs(human - llm)
    return {
        "n": int(len(human)),
        "mean_abs_error": round(float(diff.mean()), 2),
        "exact_agreement": round(float((diff == 0).mean()), 2),
        "within_one": round(float((diff <= 1).mean()), 2),
        "weighted_kappa": round(quadratic_weighted_kappa(human, llm), 2),
        "human_mean": round(float(human.mean()), 2),
        "llm_mean": round(float(llm.mean()), 2),
    }
