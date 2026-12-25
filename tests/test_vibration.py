import numpy as np
import pytest

from vibration.audio import N_MFCC, SAMPLE_RATE, extract_features, read_audio
from vibration.experiment import same_conditions
from vibration.model import Classifier
from vibration.recordings import FOLDER, POOL, RECORDINGS, SOURCE, TARGET
from vibration.strategies import STRATEGIES


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def easy_data(rng):
    """Two groups of points that are far from each other."""
    y = np.repeat([0, 1], 200)
    return rng.normal(size=(400, N_MFCC)) + 5 * y[:, None], y


def test_every_recording_can_be_read():
    for recording in RECORDINGS:
        signal = read_audio(FOLDER / f"{recording.file}.webm")
        assert 9 < len(signal) / SAMPLE_RATE < 11  # about ten seconds


def test_missing_file_gives_a_clear_error():
    with pytest.raises(FileNotFoundError):
        read_audio(FOLDER / "nothing.webm")


def test_features_have_one_row_for_each_window(rng):
    features = extract_features(rng.normal(size=SAMPLE_RATE).astype(np.float32))
    assert features.shape[1] == N_MFCC
    assert 95 <= len(features) <= 100  # one second, one window every 10 ms


def test_every_feature_carries_information(rng):
    # In the first version, 13 of the 26 features were always zero.
    features = extract_features(rng.normal(size=SAMPLE_RATE).astype(np.float32))
    assert (features.std(axis=0) > 0).all()


def test_groups_do_not_share_a_recording():
    assert len(SOURCE + TARGET + POOL) == len(set(SOURCE + TARGET + POOL)) == len(RECORDINGS)


@pytest.mark.parametrize("name", STRATEGIES)
def test_strategy_returns_k_different_windows(name, rng, easy_data):
    x, y = easy_data
    chosen = STRATEGIES[name](Classifier(x, y, epochs=1), x, 40, rng)
    assert len(set(chosen.tolist())) == 40
    assert chosen.min() >= 0 and chosen.max() < len(x)


def test_model_learns_an_easy_problem(easy_data):
    assert Classifier(*easy_data, epochs=5).accuracy(*easy_data) > 0.95


def test_continue_training_does_not_change_the_first_model(easy_data):
    x, y = easy_data
    model = Classifier(x, y, epochs=1)
    before = model.probabilities(x)
    model.continue_training(x, 1 - y, epochs=2)
    assert np.array_equal(before, model.probabilities(x))


def test_experiment_on_random_data_is_close_to_chance(rng):
    # If random numbers give a good score, the experiment is cheating.
    features = {r: rng.normal(size=(300, N_MFCC)).astype(np.float32) for r in RECORDINGS}
    results = same_conditions(features, seed=0)
    assert all(0.35 < value < 0.65 for value in results.values())
