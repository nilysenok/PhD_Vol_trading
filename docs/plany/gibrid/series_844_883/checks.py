"""Synthetic tests for the quarterly calendar, metrics, sign and conjunctive decision."""
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from . import run, score, model, verify


def check():
    rng = np.random.default_rng(59)
    keys = score.RULES[:-2]
    shapes = {}

    def fake(key, meta, *_):
        s = meta["cut"] + np.arange(32)
        y = rng.lognormal(-8, .7, (len(s), 17))
        y[-3:, 1] = np.nan
        y[2, 0] = 0
        v = np.broadcast_to(s[:, None]+meta["h"], y.shape).copy()
        x = {name: rng.lognormal(-8, .2, y.shape) for name in keys}
        run.clock(meta, s, y, v)
        for t in (s[0], meta["end"] + 1):
            corrupt = v.copy()
            corrupt[0, 1] = t
            with np.testing.assert_raises_regex(ValueError, "MATURITY"):
                run.clock(meta, s, y, corrupt)
        shapes[key] = y.shape
        return x, s, y, v

    exposure = {k: {"labels_sha256": "synthetic"} for k in run.schedule()}
    with TemporaryDirectory() as tmp, patch.object(run, "read", fake):
        issued = run.issue_all(Path(tmp), exposure, {}, {}, {})
    assert len(shapes) == 54
    ledger, tasks, diagnostics = [], [], []
    for key, packet in issued.items():
        x, y, v, f, other, prior = packet
        baseline = {r: [score.metrics(y, a)[1][m] for m in score.METRICS] for r, a in x.items()}
        for rule in score.RULES[-2:]:
            baseline[rule] = baseline["L_J"]
        personal = {(r, n): 0. for r in score.RULES for n in score.NAMES}
        score.block(key, packet, baseline, personal, ledger, tasks, diagnostics)
        if "2015Q1" in key:
            np.testing.assert_array_equal(f, np.broadcast_to(x["L_J"], f.shape))
        with np.testing.assert_raises(ValueError):
            run.compare(f, other * 1.001, key)
        with np.testing.assert_raises(ValueError):
            score.differences(verify.metrics(f, y), verify.metrics(f, y) * 1.001)
    assert len(tasks) == 4080 and len(ledger) == 2160
    for d in diagnostics:
        d["breadth"] = 9
        assert abs(d["level"]+d["profile"]-d["delta"]) < 1e-11
    for row in ledger:
        row["win"] = int(not row["block"].endswith("Q1"))
    assert sum(r["passed"] for r in score.verdict(ledger, diagnostics)) == 240
    diagnostics[0]["breadth"] = 8
    assert sum(r["passed"] for r in score.verdict(ledger, diagnostics)) == 239
    print("PASS synthetic gates, 54 clocks, forecasts, masks, 6480 metrics, mutation stops")


if __name__ == "__main__":
    check()
