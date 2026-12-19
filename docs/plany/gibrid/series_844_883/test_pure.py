import numpy as np
import model
import verify


def check():
    rng = np.random.default_rng(42)
    keys = model.EXPERTS+"T0 K841 A841 L841 K840 K839 V838 K838".split()
    hist = []
    for q in range(4):
        dates = np.datetime64("2015-01-01")+q*92+np.arange(55)
        x = {k: rng.lognormal(-8, .3, (55, 17)) for k in keys}
        y = rng.lognormal(-8, 1, (55, 17))
        y[-3:] = np.nan
        a = model.issue(x, hist)[0]
        b = verify.forecast(x, dates, 22, hist)
        assert np.isfinite(a).all() and (a > 0).all()
        assert np.max(abs(a-b)) < 1e-11 and np.max(abs(a/b-1)) < 1e-11
        changed = {k: v.copy() for k, v in x.items()}
        for z in changed.values():
            z[25:] *= 17
        np.testing.assert_array_equal(a[:, :25], model.issue(changed, hist)[0][:, :25])
        hist.append((x, dates, y))
    print("PASS synthetic 40, cold, causal prefix, quarterly reset, missing targets")


if __name__ == "__main__":
    check()
