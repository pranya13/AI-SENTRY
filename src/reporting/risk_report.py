"""
risk_report.py
--------------
Generates human-readable risk assessment reports based on
anomaly detection results from the monitoring module.

Reports can be used for logging, alerting, or dashboard display.
"""

from datetime import datetime


def generate_report(anomaly: bool, z_score: float) -> str:
    """
    Generate a formatted risk report string based on anomaly detection results.

    Parameters
    ----------
    anomaly : bool
        Whether an anomaly was detected (from detect_anomaly()).
    z_score : float
        The Z-score value computed during anomaly detection.

    Returns
    -------
    report : str
        A formatted risk report string.

    Example
    -------
    >>> report = generate_report(anomaly=True, z_score=4.23)
    >>> print(report)
    [2024-01-15 12:34:56] Risk Detected: True, Z-Score: 4.23 — ⚠️ ACTION REQUIRED
    """
    # Generate timestamp for the report
    timestamp = datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')

    # Determine alert level based on anomaly status and Z-score severity
    if not anomaly:
        alert_level = "✅ System Normal"
        action = "No action required."
    elif z_score < 5.0:
        alert_level = "⚠️ Moderate Risk"
        action = "Investigate recent data inputs and model predictions."
    else:
        alert_level = "🚨 High Risk"
        action = "Immediate review required. Possible adversarial attack."

    # Compose the final report string
    report = (
        f"[{timestamp} UTC] "
        f"Risk Detected: {anomaly}, "
        f"Z-Score: {z_score:.4f} — "
        f"{alert_level}. {action}"
    )

    return report


def generate_detailed_report(
    anomaly: bool,
    z_score: float,
    baseline_mean: float,
    new_mean: float,
    n_samples: int
) -> dict:
    """
    Generate a detailed structured report as a dictionary for logging or export.

    Parameters
    ----------
    anomaly : bool
        Whether an anomaly was detected.
    z_score : float
        Computed Z-score.
    baseline_mean : float
        Historical baseline fraud probability mean.
    new_mean : float
        Current batch fraud probability mean.
    n_samples : int
        Number of samples in the current inference batch.

    Returns
    -------
    report_dict : dict
        Structured risk report as a dictionary.
    """
    return {
        'timestamp': datetime.utcnow().isoformat(),
        'anomaly_detected': anomaly,
        'z_score': round(z_score, 4),
        'baseline_mean': round(baseline_mean, 6),
        'current_batch_mean': round(new_mean, 6),
        'mean_shift': round(new_mean - baseline_mean, 6),
        'batch_size': n_samples,
        'risk_level': 'HIGH' if (anomaly and z_score >= 5.0)
                      else 'MODERATE' if anomaly
                      else 'LOW',
        'summary': generate_report(anomaly, z_score)
    }
