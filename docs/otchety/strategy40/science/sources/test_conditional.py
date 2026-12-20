"""Artificial clocks, symbols and outcomes only."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from math import cos, nan, sin
import unittest

if __package__:
    from .conditional import BASE, CLOCK, DELTA, QDELTA, QUAD, RAW, Opportunity, evaluate
else:
    from conditional import BASE, CLOCK, DELTA, QDELTA, QUAD, RAW, Opportunity, evaluate


MIN = timedelta(minutes=1)
START = datetime(2017, 12, 30, 11, tzinfo=CLOCK)
PAIR = (DELTA, BASE)


def row(d, symbol, x, z, gross, cost=0.25):
    t = START + timedelta(days=d)
    return Opportunity(symbol, (x,), (z,), t-3*MIN, t-MIN, t-2*MIN,
                       t, t+MIN, t+2*MIN, t+3*MIN, gross, cost, cost)


def panel():
    return [row(d, s, x, z, x+3*z) for d in range(4)
            for s, x, z in [('A', -1, -1), ('B', -1, 1), ('C', 1, -1), ('D', 1, 1)]]


def forecasts(report, day):
    return {r.symbol: tuple(a.forecast for a in actions.values())
            for r, actions in report['scored'] if r.day == day}


class TestClock(unittest.TestCase):
    def test_strict_order_boundary(self):
        rows = panel()
        r = rows[0]
        for field in ('x_at', 'z_at', 'quote_at'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evaluate([replace(r, **{field: r.order.astimezone(timezone.utc)})]
                         + rows[1:], penalty=1)
        for changes in (dict(fill=r.order), dict(exit=r.fill), dict(known=r.fill),
                        dict(fill=None), dict(x_at=r.order.replace(tzinfo=None)),
                        dict(fill=None, exit=None), dict(gross=nan), dict(quote=-1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                evaluate([replace(r, **changes)]+rows[1:], penalty=1)

    def test_all_or_none_by_date_and_reentry(self):
        rows = panel()
        # One outcome known exactly at midnight on day two blocks the whole first date.
        t = (START+timedelta(days=2)).replace(hour=0)
        rows[0] = replace(rows[0], exit=t-MIN, known=t.astimezone(timezone.utc))
        report = evaluate(reversed(rows), penalty=1)
        folds = report['folds']
        self.assertEqual([f['n_train'] for f in folds], [0, 0, 4, 12])
        self.assertEqual(folds[2]['purged'], (START.date(),))
        self.assertEqual(folds[2]['train_days'], (rows[4].day,))
        self.assertEqual(len(report['scored']), 8)
        altered = [replace(rows[0], gross=-5000)]+rows[1:]
        other = evaluate(altered, penalty=1)
        self.assertEqual(forecasts(report, rows[8].day), forecasts(other, rows[8].day))
        self.assertNotEqual(forecasts(report, rows[12].day), forecasts(other, rows[12].day))

    def test_same_day_is_never_training_even_if_prior_label_known(self):
        rows = panel()
        early = rows[-4]
        late = row(3, 'EXTRA', 1, -1, 12)
        late = replace(late, order=late.order+10*MIN, fill=late.order+11*MIN,
                       exit=late.order+12*MIN, known=late.order+13*MIN)
        self.assertLess(early.known, late.order)
        both = evaluate(rows+[late], penalty=1, quadratic=True)
        rows[-4] = replace(early, gross=10**6, x=(999,), z=(789,))
        after = evaluate(rows+[late], penalty=1, quadratic=True)
        self.assertEqual(forecasts(both, late.day)['EXTRA'], forecasts(after, late.day)['EXTRA'])

    def test_future_scramble_and_truncation(self):
        rows = panel()
        reports = [evaluate(data, penalty=.5, quadratic=True) for data in
                   (rows[:8], rows, rows[:8]+[replace(r, x=(1e7,), z=(-999,), gross=-99,
                                                      fee=170) for r in rows[8:]])]
        for report in reports[1:]:
            self.assertEqual(reports[0]['scored'], report['scored'][:4])
            self.assertEqual(reports[0]['folds'], report['folds'][:2])

    def test_fill_status_hidden_until_after_decision(self):
        rows = panel()[:8]
        frozen = evaluate(rows, penalty=.1)['scored'][-1][1]
        rows[-1] = replace(rows[-1], fill=None, exit=None, gross=0, fee=0)
        refused = evaluate(rows, penalty=.1)['scored'][-1][1]
        for name, a in frozen.items():
            self.assertEqual((a.order, a.forecast), (refused[name].order, refused[name].forecast))
            self.assertTrue(a.filled)
            self.assertFalse(refused[name].filled)

    def test_invalid_or_empty(self):
        rows = panel()
        for bad in ([], rows[:4], rows + [rows[-1]],
                    rows + [replace(rows[-1], symbol="K", z=(1, 2))]):
            with self.assertRaises(ValueError):
                evaluate(bad, penalty=1)
        for penalty in (0, -1, nan, True):
            with self.assertRaises(ValueError):
                evaluate(rows, penalty=penalty)


class TestConditional(unittest.TestCase):
    def test_multiple_features_and_costs_by_group(self):
        rows = [replace(row(i, str(j), 1, 0, sin(i+3*j)),
                        x=(i+1, cos(i*j), sin(2*i+3*j)), z=(j*i, i+j))
                for i in range(25) for j in range(5)]
        out = evaluate(rows, penalty=.9, quadratic=True)
        self.assertEqual(len(out['scored']), 120)
        for item in out['comparisons'].values():
            groups = [item['total'], *item['day'].values(), *item['year'].values(),
                      *item['symbol'].values()]
            for g in groups:
                self.assertAlmostEqual(g['net_delta'], g['added_net']-g['dropped_net'])
                self.assertAlmostEqual(g['net_delta'], g['gross_delta']-g['fee_delta'])

    def test_duplicate_x_raw_can_change_shrinkage(self):
        rows = [row(d, str(x), x, x, x, .55) for d in range(3) for x in (-1, 1)]
        out = evaluate(rows, penalty=1)
        for r, actions in out['scored']:
            self.assertEqual(actions[BASE], actions[DELTA])
            if r.x[0] > 0:
                self.assertAlmostEqual(actions[BASE].forecast, .5)
                self.assertAlmostEqual(actions[RAW].forecast, 2/3)
        self.assertEqual(out['comparisons'][PAIR]['total']['net_delta'], 0)
        self.assertGreater(out['comparisons'][RAW, BASE]['total']['net_delta'], 0)

    def test_constant_columns_and_linear_dependence(self):
        rows = [replace(r, x=(1, r.x[0], r.x[0]*2), z=(5, 1+r.x[0]))
                for r in panel()]
        for alt in (rows, [replace(r, x=(1,), z=(0,)) for r in rows]):
            report = evaluate(alt, penalty=1, quadratic=True)
            for _, a in report['scored']:
                self.assertEqual((a[BASE], a[QUAD]), (a[DELTA], a[QDELTA]))

    def test_extra_signal(self):
        out = evaluate(panel(), penalty=.1)
        scores = out['comparisons'][PAIR]
        total = scores['total']
        self.assertEqual((total['n'], total['days']), (12, 3))
        self.assertEqual((total['added'], total['dropped'], total['both']), (3, 3, 3))
        self.assertLess(total['new_mse'], total['base_mse'])
        self.assertEqual(total['net_delta'], 12)
        self.assertEqual(total['net_delta'], total['added_net']-total['dropped_net'])
        self.assertEqual(total['net_delta'], total['gross_delta']-total['fee_delta'])
        self.assertEqual(set(scores['year']), {2017, 2018})
        for axis in ('day', 'year', 'symbol'):
            self.assertEqual(sum(v['net_delta'] for v in scores[axis].values()), 12)
        self.assertEqual(out['models'], (BASE, RAW, DELTA))
        self.assertEqual(len(out['pairs']), 3)

    def test_nonlinear_competitor_is_explicit(self):
        rows = [row(d, str(x), x, x*x, 2*x*x-1, .05)
                for d in range(3) for x in (-1, 0, 1)]
        out = evaluate(rows, penalty=.1, quadratic=True)
        self.assertEqual((len(out['models']), len(out['pairs'])), (5, 6))
        self.assertGreater(out['comparisons'][PAIR]['total']['net_delta'], 0)
        self.assertEqual(out['comparisons'][QDELTA, QUAD]['total']['net_delta'], 0)

    def test_unrelated_signal_and_cost_equality(self):
        rows = [replace(r, gross=r.x[0], quote=.5, fee=.5) for r in panel()]
        out = evaluate(rows, penalty=1)
        for r, actions in out['scored']:
            self.assertAlmostEqual(actions[BASE].forecast, actions[DELTA].forecast)
            self.assertFalse(actions[BASE].order)
            self.assertFalse(actions[DELTA].order)
        self.assertEqual(out['comparisons'][PAIR]['total']['net_delta'], 0)

    def test_cost_shock_does_not_change_forecasts(self):
        rows = panel()
        base = evaluate(rows, penalty=.1)
        fees = evaluate([replace(r, fee=8) if r.symbol == 'B' else r for r in rows],
                        penalty=.1)
        original = base['comparisons'][PAIR]['total']
        stress = fees['comparisons'][PAIR]['total']
        self.assertEqual(original['orders_changed'], stress['orders_changed'])
        self.assertEqual(original['new_mse'], stress['new_mse'])
        self.assertLess(stress['net_delta'], 0)
        self.assertEqual(stress['fee_delta'], 3*7.75)
        high = evaluate([replace(r, quote=8, fee=8) for r in rows], penalty=.1)
        self.assertEqual(high['comparisons'][PAIR]['total']['orders_changed'], 0)

    def test_nonfill_and_joint_losses(self):
        rows = panel()[:8]
        rows[-3] = replace(rows[-3], fill=None, exit=None, gross=0, fee=0)
        rows[-1] = replace(rows[-1], gross=-10)
        out = evaluate(rows, penalty=.1)['comparisons'][PAIR]['total']
        self.assertEqual((out['n'], out['orders_changed'], out['fills_changed']), (4, 2, 1))
        self.assertEqual((out['joint_losses'], out['joint_loss_days']), (1, 1))
        self.assertEqual(out['joint_loss_amount'], 10.25)


if __name__ == '__main__':
    unittest.main()
