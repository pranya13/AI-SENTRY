"""
detector.py
-----------
Detects anomalies in model behavior by computing Z-scores
against an established baseline.

A high Z-score indicates the current fraud probability distribution
has shifted significantly — a potential sign of adversarial attack,
data drift, or model degradation.
"""


def detect_anomaly(
    new_mean: float,
    baseline_mean: float,
    baseline_std: float,
    threshold: float = 3.0
) -> tuple:
    """
    Detect whether a new fraud probability mean is anomalous compared
    to the established baseline using Z-score analysis.

    The Z-score measures how many standard deviations the new_mean is
    from the baseline mean. Values beyond the threshold indicate an anomaly.

    Parameters
    ----------
    new_mean : float
        The mean fraud probability from the current/recent inference batch.
    baseline_mean : float
        Historical baseline mean (from baseline.py).
    baseline_std : float
        Historical baseline standard deviation (from baseline.py).
    threshold : float
        Z-score threshold above which an anomaly is flagged (default: 3.0).

    Returns
    -------
    is_anomaly : bool
        True if the Z-score exceeds the threshold (anomaly detected).
    z_score : float
        The computed Z-score (absolute value).

    Example
    -------
    >>> is_anomaly, z = detect_anomaly(0.85, 0.50, 0.10, threshold=3.0)
    >>> print(is_anomaly, z)  # True, 3.5
    """
    # Avoid division by zero — return no anomaly if std is 0
    if baseline_std == 0:
        print("[detector] Warning: baseline_std is 0. Cannot compute Z-score.")
        return False, 0.0

    # Compute absolute Z-score: how far new_mean deviates from baseline
    z_score = abs((new_mean - baseline_mean) / baseline_std)

    # Flag as anomaly if deviation exceeds threshold
    is_anomaly = z_score > threshold

    if is_anomaly:
        print(f"[detector] ⚠️  ANOMALY DETECTED — Z-score: {z_score:.4f} (threshold: {threshold})")
    else:
        print(f"[detector] ✅ No anomaly — Z-score: {z_score:.4f} (threshold: {threshold})")

    return is_anomaly, round(z_score, 4)
