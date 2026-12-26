import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "bench"))
from state_errors import lay, recorded  # noqa: E402


def test_synthetic_replay():
    [(_, t, e)] = recorded()
    assert t[-1] == 8.0 and e.shape == (len(t), 9)
    assert np.isfinite(e).all()


def test_recording_units_and_repeated_passes(tmp_path):
    path = tmp_path / "recorded.json"
    flight = dict(flight="x", corners="points", yaw=[0, 0, 0], passes=[100], error=[1] * 27)
    path.write_text(json.dumps({"hz": 10, "flights": [flight]}))
    [sample] = recorded(path)
    _, t, e = sample
    np.testing.assert_allclose(t, [0, 0.1, 0.2])
    np.testing.assert_allclose(e[0], np.repeat([0.001, 0.01, 0.001], 3))

    class Plan:
        total = 3
        splits = np.linspace(0.1, 3, 24)

        def sample(self, _):
            return (np.r_[np.zeros(6), 1, 0, 0, 0],)

    rows = lay(sample, Plan(), np.random.default_rng(5), "gates")
    np.testing.assert_allclose(rows[:, 1:], np.tile(e[0], (len(rows), 1)))


@pytest.mark.parametrize("change", [{"yaw": [0]}, {"passes": []}, {"passes": [150, 110]}, {"passes": [200]}])
def test_inconsistent_recordings(tmp_path, change):
    path = tmp_path / "invalid.json"
    flight = dict(flight="x", corners="points", yaw=[0, 0, 0], passes=[100], error=[1] * 27) | change
    path.write_text(json.dumps({"hz": 10, "flights": [flight]}))
    with pytest.raises(ValueError):
        list(recorded(path))
