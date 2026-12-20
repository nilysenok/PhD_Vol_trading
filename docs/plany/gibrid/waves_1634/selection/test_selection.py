"""Small known answers, hostile changes, and independent rank checks on the main cohort."""
import unittest
import numpy as np
import pandas as pd
from audit import assess, features, panel, transform, rho
from inputs import calendar, controls, legacy, series, sources, validate, BLOCK


class SelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        index = sources()
        anchor, personal = legacy(index[index["round"] == 842])
        ctrl, cls.names = controls(anchor, personal)
        t, cls.tasks, cls.decision = series(index[index["round"] >= 844])
        cls.t = t.join(ctrl, on=BLOCK)
        cls.d = validate(cls.t, cls.tasks, cls.decision, cls.names)

    def test_calendar(self):
        calendar(self.t)
        block = self.t.copy()
        block.loc[0, "block"] = "2016Q1"
        with self.assertRaisesRegex(ValueError, "schedule"):
            calendar(block)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            calendar(pd.concat([self.t, self.t.iloc[[1]]]))
        with self.assertRaisesRegex(ValueError, "mask"):
            calendar(self.t.assign(n=self.t.n + (self.t.index == 2)))

    def test_bad_verdict(self):
        d = self.decision.copy()
        for key in ("passed", "outer", "breadth", "quarters"):
            d.loc[0, key] += 1
            with self.assertRaises(ValueError):
                validate(self.t, self.tasks, d, self.names)
            d.loc[0, key] -= 1
        t = self.tasks.copy()
        t.loc[3, "better"] = 1-t.loc[3, "better"]
        with self.assertRaisesRegex(ValueError, "personal win"):
            validate(self.t, t, d, self.names)

    def test_time_boundary(self):
        with self.assertRaisesRegex(ValueError, "future"):
            features(self.t)
        q = self.t[self.t.block.str.contains("Q")].copy()
        q.loc[q.index[0], "block"] = "2018Q2"
        with self.assertRaisesRegex(ValueError, "after cut"):
            features(q)
        future = self.t.copy()
        later = ~future.block.str.contains("Q")
        future.loc[later, ["loss", "best", "active", "win"]] = 5
        future.loc[later, "sha256"] = "a"*64
        a = panel(self.t, self.d)
        b = panel(future, self.d.assign(breadth=17, outer=1, passed=1))
        cols = ["W", "Q", "M", "D", "X", "A", "history"]
        pd.testing.assert_frame_equal(a[cols], b[cols])
        for _, g in a.groupby(["year", "h"]):
            s = b.loc[g.index]
            for k in cols[:-1]:
                np.testing.assert_array_equal(g[k].rank(), s[k].rank())
                w = np.repeat(1/len(g), len(g))
                np.testing.assert_array_equal(transform(g[k].to_numpy(), w)[1],
                                              transform(s[k].to_numpy(), w)[1])

    def test_known_answers(self):
        x = self.t[self.t["round"] == 844]
        q = x[(x.branch == "full") & (x.h == 5) & x.block.str.contains("Q")].sort_values("block")
        q = q.assign(loss=[1., 5., 3., 1.], best=2., win=[1, 0, 0, 0], active=[9, 17, 15, 7])
        r = features(q).iloc[0]
        self.assertEqual((r.W, r.Q, r.M, r.D, r.X, r.A), (1, 2, 2.5, 1, 3, 12))
        self.assertEqual(features(q, warm=True).iloc[0].W, 0)
        w = np.array([.50, .30, .15, .05])
        ranks, take = transform(np.array([1., 2., 2., 3.]), w)
        np.testing.assert_allclose(ranks, [.25, .725, .725, .975])
        np.testing.assert_allclose(take, [0, 1/3, 1/6, .5])
        self.assertAlmostEqual(rho(ranks, -ranks, w), -1)
        self.assertTrue(np.isnan(rho(ranks, np.ones(4), w)))

    def test_rank_and_ties(self):
        # Compute ordinary midranks and fractional top 75 by a different path.
        base = panel(self.t[self.t["round"] >= 884], self.d.loc[884:])
        for _, g in base.groupby(["h", "year"]):
            for r in assess(g):
                k = r["factor"]
                a = g[k] if k in ("W", "Q", "A") else -g[k]
                rank = a.rank()
                for name, sign in [("loss", -1), ("breadth", 1), ("joint", 1)]:
                    b = g[name].astype(float)
                    if b.nunique() > 1:
                        u, v = rank-rank.mean(), b.rank()-b.rank().mean()
                        alt = sign*(u*v).sum()/np.sqrt((u*u).sum()*(v*v).sum())
                        self.assertAlmostEqual(r["rho_"+name], alt, places=12)
                    cutoff = a.nlargest(75).min()
                    n = 75-(a > cutoff).sum()
                    top = (b[a > cutoff].sum()+n*b[a == cutoff].mean())/75
                    self.assertAlmostEqual(r["top_"+name], top, places=11)

    def test_dedup(self):
        g = pd.DataFrame(dict(M=[1., 1., 2.], history=["a", "a", "b"],
                              loss=[1., 3., 6.], breadth=[2, 6, 8]))
        r, = assess(g, dedup=True)
        self.assertEqual(r["histories"], 2)
        self.assertAlmostEqual(r["avg_loss"], 4)
        self.assertAlmostEqual(r["top_loss"], 2)
        self.assertAlmostEqual(r["top_breadth"], 4)


if __name__ == "__main__":
    unittest.main()
