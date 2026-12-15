import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
HISTORY, BASE = HERE.parent, HERE.parent.parent
sys.path.insert(0,str(BASE)); sys.path.insert(0,str(BASE/'fast'))
sys.path.insert(0,str(HISTORY)); sys.path.insert(0,str(HERE))
import unittest
import mpmath as mp
from real import real, log, evaluate
from prefix_cache import FrozenPrefix
from s_digest import expressions
from fit_cache_top import coarse_mu_cached
from model import phi, fit_coarse, coarse_mu


class CacheTests(unittest.TestCase):
    def test_top_only_and_no_query_contamination(self):
        beta, center = log(2)+3, log(3)/7
        prefix = FrozenPrefix([beta, center])
        stored = prefix.intervals(96)
        self.assertEqual(set(stored), {beta, center})
        query = dict(stored)
        evaluate((log(5)-center)*beta, query)
        self.assertEqual(set(prefix.intervals(96)), {beta, center})
        self.assertGreater(len(query), len(stored))

    def test_precision_caches_separate_and_enclosing(self):
        beta = log(2)+3
        prefix = FrozenPrefix([beta])
        low, high = prefix.intervals(96)[beta], prefix.intervals(192)[beta]
        self.assertTrue(low.a <= high.a <= high.b <= low.b)
        self.assertEqual(set(prefix.by_precision), {96,192})

    def test_sha_identical_to_uncached_tree(self):
        beta, center = log(2)+3, log(3)/7
        prefix = FrozenPrefix([beta, center])
        score = [(log(5)-center)*beta, beta+center]
        self.assertEqual(prefix.digest(score), expressions(score))
        self.assertEqual(set(prefix.top_hashes), {beta, center})

    def test_top_fit_same_certified_mu(self):
        rows = [dict(target=i,phi=phi(1.+i/32,1.5+i/64,[i/8.]*22),q=1.+i/100)
                for i in range(22)]
        fit = fit_coarse(rows)
        features = phi(2.,2.5,[.2]*22)
        expected = coarse_mu(2.,features,fit)[0]
        actual = coarse_mu_cached(2.,features,fit)[0]
        self.assertEqual(expected.hex(),actual.hex())
        roots = set(fit['beta']+fit['center']+[fit['qbar']])
        self.assertEqual(set(fit['_interval_fit_cache'][96]),roots)


if __name__ == '__main__':
    unittest.main(verbosity=2)
