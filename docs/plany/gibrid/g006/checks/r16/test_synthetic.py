"""Synthetic-only R16 tests. No readers or paths to historical tables."""
import math
import random
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from numeric import Expression as E, binary, logarithm, log_zero, loss, difference
from kernel import METHODS, MENUS, menu_values, select, produce
from aggregate import block, validate
from decisions import compare_status, conclude


def oracle(values, mean):
    with localcontext() as c:
        c.prec = 140
        m = Decimal.from_float(float(mean))
        scores = [m / Decimal.from_float(float(v)) + Decimal.from_float(float(v)).ln() for v in values]
        i = min(range(len(values)), key=lambda j: scores[j])
        return i, values[i]


def example_rows(equal=False):
    rows = []
    for i, count in [('A', 3), ('B', 2)]:
        for j in range(count):
            value = float(1 + j + (i == 'B'))
            means = dict(W=value + 1, L=value, R=value + .25, A=value + .5, H=value + .75)
            if equal:
                means = dict.fromkeys(METHODS, value)
            forecasts, _ = produce((value / 2, value, value * 2), means)
            rows.append(dict(ticker=i, date='2015-01-' + str(2 + j).zfill(2),
                             tp='2015-02-' + str(2 + j).zfill(2), y=binary(value),
                             weight=Q(1, 2 * count), mu=means,
                             active=dict.fromkeys(METHODS, True), pred=forecasts))
    return rows


class Numerical(unittest.TestCase):
    def test_exact_rational_midpoint_export(self):
        self.assertEqual(E(Q(1)+Q(1,2**53)).number(),1.)
        self.assertEqual(E(Q(1)+Q(3,2**53)).number(),math.nextafter(math.nextafter(1.,2.),2.))

    def test_log_brackets_decimal(self):
        with localcontext() as c:
            c.prec = 150
            for x in (Q(1), Q(2), Q(3, 7), binary(math.nextafter(1., 2.)), Q(2) ** -900):
                lo, hi = logarithm(x, 64)
                reference = (Decimal(x.numerator) / Decimal(x.denominator)).ln()
                self.assertLessEqual(Decimal(lo.numerator) / Decimal(lo.denominator), reference)
                self.assertGreaterEqual(Decimal(hi.numerator) / Decimal(hi.denominator), reference)

    def test_log_exact_zero(self):
        self.assertTrue(log_zero({Q(2): 1, Q(3): 1, Q(6): -1}))
        self.assertTrue(log_zero({Q(4): Q(1, 2), Q(2): -1}))
        self.assertFalse(log_zero({Q(2): 1, Q(3): -1}))
        self.assertEqual(E(0, {Q(2): 1, Q(3): 1, Q(6): -1}).sign(), 0)

    def test_small_nonzero_and_sign(self):
        self.assertEqual(E(Q(1, 2 ** 1000)).sign(), 1)
        self.assertEqual(E(-Q(1, 2 ** 1000)).sign(), -1)
        self.assertGreater(loss(Q(1), Q(2)).number(), 0)

    def test_loss_contrast_identity(self):
        for y in (Q(1, 3), Q(1), Q(5)):
            for f, g in [(Q(1), Q(2)), (Q(2), Q(1)), (Q(2), Q(2))]:
                self.assertEqual((loss(y, g) - loss(y, f) - difference(y, f, g)).sign(), 0)
        self.assertEqual(difference(0, 2, 1).sign(), -1)

    def test_invalid_numbers(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaises(ValueError):
                binary(value)
        with self.assertRaises(ValueError):
            logarithm(Q(0), 32)


class Menus(unittest.TestCase):
    def test_exact_construction(self):
        m = menu_values((1., 2., 4.))
        self.assertEqual(m['M1'][3:], (1.75, 2.5, 3.25))
        self.assertEqual(m['M2'][6:], tuple(float(1 / ((1-Q(j,4)) + Q(j,4)/4)) for j in (1,2,3)))
        self.assertEqual(m['M1'][:3], m['M0'])
        self.assertEqual(m['M2'][:6], m['M1'])
        self.assertTrue(all(1 <= f <= 4 for f in m['M2']))

    def test_all_equal_and_duplicates(self):
        for vals in [(2., 2., 2.), (1., 2., 1.), (2., 1., 2.)]:
            m = menu_values(vals)
            for key in ('M0', 'M1', 'M2'):
                for mean in (0., .5, 1., 2., 3.):
                    self.assertEqual(select(m[key], mean), oracle(m[key], mean))
        self.assertEqual(select((2., 2., 2.), 3.), (0, 2.))

    def test_exact_threshold_neighbors(self):
        with localcontext() as c:
            c.prec = 140
            tau = 2 * Decimal(2).ln()
            lo = hi = float(tau)
            while Decimal.from_float(lo) >= tau:
                lo = math.nextafter(lo, -math.inf)
            while Decimal.from_float(hi) <= tau:
                hi = math.nextafter(hi, math.inf)
        self.assertEqual(select((1., 2.), lo)[1], 1.)
        self.assertEqual(select((1., 2.), hi)[1], 2.)

    def test_adjacent_binary64(self):
        a, b = 1., math.nextafter(1., 2.)
        for mean in (0., a, b, 2.):
            for menu in ('M0', 'M1', 'M2'):
                vals = menu_values((a, b, a))[menu]
                self.assertEqual(select(vals, mean), oracle(vals, mean))

    def test_random_full_oracle(self):
        rng = random.Random(1600)
        for _ in range(25):
            e = tuple(2 ** rng.uniform(-12, 12) for _ in range(3))
            m = 2 ** rng.uniform(-13, 13)
            for key in ('M0', 'M1', 'M2'):
                vals = menu_values(e)[key]
                self.assertEqual(select(vals, m), oracle(vals, m))

    def test_power_two_invariance(self):
        e, m = (1.25, 2.5, 7.), 3.25
        for key in ('M0', 'M1', 'M2'):
            code, f = select(menu_values(e)[key], m)
            for factor in (2 ** -100, 2 ** 100):
                other = select(menu_values(tuple(x*factor for x in e))[key], m*factor)
                self.assertEqual(other, (code, f*factor))

    def test_global_cold_start(self):
        f, c = produce((1., 3., 9.), dict.fromkeys(METHODS, 8.), False)
        self.assertTrue(all(v == 3 for menu in f.values() for v in menu.values()))
        self.assertEqual(c['CI']['W'], 'FALLBACK')

    def test_private_fallback(self):
        means = dict.fromkeys(METHODS, 8.)
        active = dict.fromkeys(METHODS, True)
        active['A'] = False
        f, _ = produce((1., 3., 9.), means, True, active)
        for menu in MENUS:
            self.assertEqual(f[menu]['A'], f[menu]['W'])
        self.assertNotEqual(f['CI']['A'], 3.)
        means['A'] = 7.
        with self.assertRaises(ValueError):
            produce((1., 3., 9.), means, True, active)

    def test_continuous_two_sides(self):
        for mean, forecast, code in [(0.,1.,'LOW'), (1.,1.,'MID'),
                                      (2.,2.,'MID'), (4.,4.,'MID'), (8.,4.,'HIGH')]:
            f, c = produce((1.,2.,4.), dict.fromkeys(METHODS, mean))
            self.assertEqual((f['CI']['W'],c['CI']['W']), (forecast,code))
        self.assertNotEqual(produce((1.,2.,4.),dict.fromkeys(METHODS,8.))[0]['CI']['W'],8.)

    def test_bad_e_and_m(self):
        for e in [(0,1,2),(-1,1,2),(1,math.inf,2)]:
            with self.assertRaises(ValueError):
                menu_values(e)
        with self.assertRaises(ValueError):
            select((1.,2.),-1.)

    def test_prefix_and_label_noninterference(self):
        queries = [(day, (1.,2.,4.), dict.fromkeys(METHODS,day/10)) for day in range(1,25)]
        def calculate(q):
            return {d:produce(e,m) for d,e,m in q}
        full = calculate(queries)
        prefix = calculate(queries[:13])
        self.assertEqual(prefix,{k:v for k,v in full.items() if k<=13})
        mutated = queries[:13]+[(99,(3.,4.,5.),dict.fromkeys(METHODS,1.))]
        self.assertEqual(prefix,{k:v for k,v in calculate(mutated).items() if k<=13})
        labels = {d:-1 for d,_,_ in queries}
        labels.clear()
        self.assertEqual(calculate(queries),full)


class Accounting(unittest.TestCase):
    def test_empty_branch(self):
        self.assertEqual(block([]), ({},{},{},{}))
        self.assertEqual(compare_status({}, {},complete=False)[0],'unavailable')

    def test_unequal_lengths_and_identities(self):
        rows = example_rows()
        self.assertEqual(validate(rows),['A','B'])
        levels,contrasts,_,_=block(rows)
        self.assertEqual(len(levels),20)
        self.assertEqual(len(contrasts),16)
        for menu in MENUS:
            d=contrasts[menu,'L']
            self.assertEqual((d['m17']-d['P']-d['J']).sign(),0)
            self.assertEqual((levels[menu,'W']['m17']-levels[menu,'L']['m17']-d['m17']).sign(),0)
        self.assertEqual(levels['M0','L']['mse_mu'].value,levels['M2','L']['mse_mu'].value)

    def test_identical_methods_zero(self):
        _,cc,_,_=block(example_rows(equal=True))
        for c in cc.values():
            self.assertEqual(c['m17'].sign(),0)
            self.assertEqual(c['changed_rows'],0)
            self.assertEqual(c['eligible_rows'],0)

    def test_permutation_and_missing_name(self):
        rows=example_rows()
        a=block(rows)[0]
        b=block(list(reversed(rows)))[0]
        for k in a:
            self.assertEqual((a[k]['m17']-b[k]['m17']).sign(),0)
        with self.assertRaises(ValueError):
            validate([r for r in rows if r['ticker']=='A'])

    def test_statuses_and_joint_quarters(self):
        x={k:E(1) for k in ('m17','J','eligible_gain','mse_mu','within')}
        x.update(eligible_rows=3,eligible_names=9,wins=9)
        self.assertEqual(compare_status(x,{'m17':E(1)},True)[0],'pass')
        self.assertEqual(compare_status(x,{'m17':E(0)},True)[1],['no_old_gain'])
        x['eligible_names']=8
        self.assertEqual(compare_status(x,{'m17':E(1)},True)[0],'insufficient_support')
        statuses={}
        for b,y in [('E2016',2016),('E2018',2018)]:
            for r in METHODS[1:]:
                statuses[b,str(y),r]='pass'
                for year in range(2015,y):
                    for q in range(1,5):
                        statuses[b,f'{year}Q{q}',r]='pass'
        self.assertEqual(len(conclude(statuses)),12)
        self.assertTrue(all(v=='pass' for v in conclude(statuses).values()))


if __name__=='__main__':
    unittest.main(verbosity=2)
