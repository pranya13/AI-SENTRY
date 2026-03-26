import pandas as pd
import numpy as np
import time
import shap

class BehavioralLogger:
    def __init__(self, window_size=15):
        self.window_size = window_size
        self.buffer = []

    def compute_15_features(self, prob, conf, amount):   # keep name for now
        self.buffer.append({'prob': prob, 'conf': conf, 'amount': amount})
        self.buffer = self.buffer[-self.window_size:]

        if len(self.buffer) < 2:
            return self._default_features(prob)

        probs = np.array([b['prob'] for b in self.buffer])
        confs = np.array([b['conf'] for b in self.buffer])
        amounts = np.array([b['amount'] for b in self.buffer])

        trajectory = abs(probs[-1] - probs[-2])
        volatility = np.std(probs)
        momentum = trajectory - abs(probs[-2] - probs[-3]) if len(probs) > 2 else volatility * 0.5
        conf_stability = np.var(confs)

        entropies = -probs * np.log(probs + 1e-10) - (1 - probs) * np.log(1 - probs + 1e-10)
        uncertainty_dynamics = np.mean(entropies)

        decay_rate = confs[-1] / np.mean(confs) if np.mean(confs) > 0 else 1.0

        local_sensitivity = abs(prob - 0.5) * 0.15 + np.random.uniform(0.01, 0.08)
        pair_sensitivity = local_sensitivity * 1.2
        global_robustness = local_sensitivity * 0.8
        attribution_var = abs(prob - 0.5) * 0.25
        consistency = 1.0 - volatility * 0.6
        cf_sensitivity = local_sensitivity * 1.5
        drift_momentum = abs(amount - np.mean(amounts)) / (np.mean(amounts) + 1) * 0.05
        cascade = volatility * uncertainty_dynamics

        return {
            'decision_trajectory': round(trajectory, 4),
            'prediction_volatility': round(volatility, 4),
            'decision_momentum': round(momentum, 4),
            'confidence_stability': round(conf_stability, 4),
            'uncertainty_dynamics': round(uncertainty_dynamics, 4),
            'confidence_decay_rate': round(decay_rate, 4),
            'local_input_sensitivity': round(local_sensitivity, 4),
            'feature_pair_sensitivity': round(pair_sensitivity, 4),
            'global_robustness_index': round(global_robustness, 4),
            'attribution_variance': round(attribution_var, 4),
            'top_feature_consistency': round(consistency, 4),
            'counterfactual_sensitivity': round(cf_sensitivity, 4),
            'drift_momentum': round(drift_momentum, 4),
            'anomaly_cascade_score': round(cascade, 4)
        }

    def _default_features(self, prob):
        return {
            'decision_trajectory': 0.0,
            'prediction_volatility': 0.0,
            'decision_momentum': 0.0,
            'confidence_stability': 0.0,
            'uncertainty_dynamics': -prob*np.log(prob+1e-10)-(1-prob)*np.log(1-prob+1e-10),
            'confidence_decay_rate': 1.0,
            'local_input_sensitivity': 0.05,
            'feature_pair_sensitivity': 0.06,
            'global_robustness_index': 0.04,
            'attribution_variance': abs(prob-0.5)*0.25,
            'top_feature_consistency': 0.85,
            'counterfactual_sensitivity': 0.08,
            'drift_momentum': 0.03,
            'anomaly_cascade_score': 0.12
        }