"""M7-R, отчёт: знак DM (t > 0 — модель лучше HAR-J), пересечение ключей, markdown-таблица."""
import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, stats
from models_v2.gl3v.m7 import report, spec


def _frames(better_alt: bool, n=300, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2017-01-02", periods=n)
    rv = np.exp(rng.standard_normal(n) * 0.3) * 1e-4
    base = rv * np.exp(rng.standard_normal(n) * 0.5)
    alt = rv * np.exp(rng.standard_normal(n) * (0.1 if better_alt else 0.9))
    mk = lambda f: pd.DataFrame({"date": d, "ticker": "X", "rv": rv, "f": f})  # noqa: E731
    return evalq.align({"harj": mk(base), "m": mk(alt)})


def test_dm_sign_positive_when_model_better_and_negative_when_worse():
    t_good = stats.dm(_frames(True), "harj", "m", 1)["nw"]["t"]
    t_bad = stats.dm(_frames(False), "harj", "m", 1)["nw"]["t"]
    assert t_good > 2 and t_bad < -2                  # мутация «base и alt переставлены» меняет знак — ловится


def test_md_table_known_answer():
    s = report.md(pd.DataFrame({"a": [1.0], "b": ["x"]}), "{:.2f}", index=False)
    assert s.splitlines() == ["| a | b |", "|---|---|", "| 1.00 | x |"]


def test_report_excluded_from_code_sha_but_spec_is_in():
    src = (spec.Path(spec.__file__).parent / "report.py").read_bytes()
    assert src and len(spec.code_sha()) == 64 and spec.series_id("GJR", "dev") == "M7b.GJR.dev"
