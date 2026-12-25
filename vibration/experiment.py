"""The three questions of the project."""

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .model import Classifier
from .recordings import POOL, RECORDINGS, SOURCE, TARGET, stack
from .strategies import STRATEGIES


def same_conditions(features: dict, seed: int) -> dict[str, float]:
    """Question 1: how good is the model when the conditions do not change?

    Two ways to measure it. In the first one, windows of the same recording are
    in the training and in the test. Two windows that follow each other share
    half of their sound, so the model has already seen the test.
    """
    torch.manual_seed(seed)
    x, y = stack(features, SOURCE)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=seed)
    results = {"same recordings": Classifier(x_train, y_train).accuracy(x_test, y_test)}
    for microphone in ("pc", "mac"):
        train = [r for r in SOURCE if r.microphone != microphone]
        test = [r for r in SOURCE if r.microphone == microphone]
        model = Classifier(*stack(features, train))
        results[f"new recordings, {microphone} microphone"] = model.accuracy(*stack(features, test))
    return results


def new_surface(features: dict, seed: int, budgets=(0.2, 0.3, 0.4)) -> dict[str, float]:
    """Questions 2 and 3: what happens on a table, and do new labels help?"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y = stack(features, SOURCE)
    x_pool, y_pool = stack(features, POOL)
    x_test, y_test = stack(features, TARGET)

    base = Classifier(x, y)
    # The control: the same extra training, without any new label. Without it, we
    # cannot know if a gain comes from the labels or only from more training.
    control = base.continue_training(x, y)
    results = {
        "no new label": base.accuracy(x_test, y_test),
        "no new label, more training": control.accuracy(x_test, y_test),
    }
    for budget in budgets:
        k = int(len(x_pool) * budget)
        for name, choose in STRATEGIES.items():
            chosen = choose(base, x_pool, k, rng)
            model = base.continue_training(
                np.vstack([x, x_pool[chosen]]), np.concatenate([y, y_pool[chosen]])
            )
            results[f"{budget:.0%} of the pool, {name}"] = model.accuracy(x_test, y_test)
    return results


def each_recording_alone(features: dict, seed: int) -> dict[str, float]:
    """Question 4: train on 12 recordings, test on the last one, for each recording."""
    torch.manual_seed(seed)
    results = {}
    for recording in RECORDINGS:
        others = [r for r in RECORDINGS if r is not recording]
        model = Classifier(*stack(features, others))
        results[recording.file] = model.accuracy(*stack(features, [recording]))
    return results
