"""
simulate_attacks.py
-------------------
Simulates two common adversarial attacks on the fraud detection model:

1. **Poisoning Attack** (PoisoningAttackBackdoor via ART):
   Injects a percentage of backdoored training samples, then retrains the model.
   A poisoned model may misclassify samples containing a trigger pattern.

2. **Evasion Attack** (Fast Gradient Method via ART):
   Generates adversarial examples from test data by perturbing features
   to cross the decision boundary, fooling the model into wrong predictions.

Requires: adversarial-robustness-toolbox (ART)
Install: pip install adversarial-robustness-toolbox
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier

# ART classifier wrapper for scikit-learn models
from art.estimators.classification import SklearnClassifier

# Poisoning attack components
from art.attacks.poisoning import PoisoningAttackBackdoor
from art.attacks.poisoning.perturbations import add_single_bd

# Evasion attack
from art.attacks.evasion import FastGradientMethod


def simulate_poisoning(
    model: RandomForestClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    percent: float = 0.1
) -> RandomForestClassifier:
    """
    Simulate a backdoor poisoning attack on the training data and retrain.

    A fraction of training samples are poisoned with a trigger pattern.
    The retrained model will misclassify triggered inputs as the target class.

    Parameters
    ----------
    model : RandomForestClassifier
        The original trained fraud detection model.
    X_train : np.ndarray
        Original training feature matrix.
    y_train : np.ndarray
        Original training labels.
    percent : float
        Fraction of training data to poison (default: 0.1 = 10%).

    Returns
    -------
    poisoned_model : RandomForestClassifier
        A new model retrained on the poisoned dataset.
    """
    print(f"[simulate_attacks] Running poisoning attack ({percent*100:.0f}% of training data)...")

    # Wrap model in ART's SklearnClassifier interface
    art_classifier = SklearnClassifier(model=model)

    # Define the backdoor perturbation function (adds a single-pixel trigger)
    backdoor_attack = PoisoningAttackBackdoor(perturbation=add_single_bd)

    # Determine number of samples to poison
    n_poison = int(len(X_train) * percent)
    poison_indices = np.random.choice(len(X_train), size=n_poison, replace=False)

    # Generate poisoned samples (targeted toward class 1 = fraud)
    X_poison, y_poison = backdoor_attack.poison(
        X_train[poison_indices],
        y=y_train[poison_indices],
        broadcast=True
    )

    # Inject poisoned samples into the training set
    X_poisoned_full = np.copy(X_train)
    y_poisoned_full = np.copy(y_train)
    X_poisoned_full[poison_indices] = X_poison
    y_poisoned_full[poison_indices] = y_poison

    # Retrain a fresh Random Forest on the poisoned dataset
    poisoned_model = RandomForestClassifier(
        class_weight='balanced',
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    poisoned_model.fit(X_poisoned_full, y_poisoned_full)

    print("[simulate_attacks] Poisoning complete. Model retrained on poisoned data.")
    return poisoned_model


def simulate_evasion(
    model: RandomForestClassifier,
    X_test: np.ndarray,
    eps: float = 0.1
) -> np.ndarray:
    """
    Simulate a Fast Gradient Method (FGM) evasion attack on test samples.

    FGM perturbs input features in the direction that maximizes model loss,
    generating adversarial examples that the model misclassifies.

    Parameters
    ----------
    model : RandomForestClassifier
        The trained fraud detection model to attack.
    X_test : np.ndarray
        Original test feature matrix to perturb.
    eps : float
        Perturbation magnitude (epsilon). Higher = stronger attack (default: 0.1).

    Returns
    -------
    adv_X : np.ndarray
        Adversarial version of X_test with perturbations applied.
    """
    print(f"[simulate_attacks] Running FGM evasion attack (eps={eps})...")

    # Wrap the sklearn model in ART's classifier interface
    art_classifier = SklearnClassifier(model=model)

    # Initialize Fast Gradient Method attack
    fgm = FastGradientMethod(estimator=art_classifier, eps=eps)

    # Generate adversarial examples from the test set
    adv_X = fgm.generate(x=X_test)

    print(f"[simulate_attacks] Evasion attack complete. Adversarial samples shape: {adv_X.shape}")
    return adv_X
