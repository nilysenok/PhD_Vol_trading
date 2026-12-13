"""C5_FULL: F1 = среднее потерь трёх зёрен T3-FULL (а не зерно 42); известный ответ М17 0,38426."""
import re

import pytest

from models_v2.gl3v.t3c5 import report


def test_f1_is_mean_of_three_seeds():
    text = report.build_full()
    row = next(ln for ln in text.splitlines() if ln.startswith("| F1 = T3-FULL"))
    m17 = float(re.split(r"\s*\|\s*", row)[2])
    assert m17 == pytest.approx(0.38426, abs=5e-5)
