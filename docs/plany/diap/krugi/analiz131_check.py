"""C131 independent diagnostic reducer. Input is eleven already verified saved books."""
from math import fsum, isfinite
from operator import ge, gt, le

from analiz131_check_schema import P, Q, HALVES, CTRL, TOL, keyed, make, require
from analiz131_check_flow import calendar, observed, contrasts
from analiz131_check_money import monetary

FIELDS = {'sharpe':'sharpe_ew', 'days':'dolya_pribylnyh_dnej_pct',
          'return':'dohodnost_pct', 'dd':'prosadka_pct', 'mera':'mera', 'w5':'without_best5'}


def evaluate(scores, out):
    cells = keyed(out['cell'], 'p','r','side','hour','regime')
    amounts = keyed(out['amount'], 'p','r','route','state')
    sync = {p:fsum(out['risk'].loc[out['risk'].p == p,'sync']) for p in ('T','REF118')}
    results = []
    statuses = set()

    def gate(ident, name, lhs, rhs, op='GT', bound=TOL, under=False):
        valid = all(x is not None and isfinite(x) for x in (lhs, rhs))
        diff = float(lhs)-float(rhs) if valid else None
        oriented = -diff if valid and op == 'LE' else diff
        if not valid:
            lhs = lhs if lhs is not None and isfinite(lhs) else None
            rhs = rhs if rhs is not None and isfinite(rhs) else None
        if under:
            status, reason = 'INCONCLUSIVE', 'under_support'
        elif not valid:
            status, reason = 'INCONCLUSIVE', 'undefined'
        elif {'GE':ge, 'GT':gt, 'LE':le}[op](diff, bound):
            status, reason = 'PASS', 'met'
        else:
            status, reason = 'FAIL', 'inequality'
        if not ident.startswith('TARGET:'):
            statuses.add(status)
        results.append(('C131:'+ident, name, lhs, rhs, diff, oriented, op, bound, status, reason))
        return status == 'PASS'

    def metric(p, name):
        return scores[p][FIELDS[name]]

    annual = scores['T']['years']
    require(set(annual) == {str(y) for y in range(2015,2022)}, 'calendar years')
    low = min(annual.values()) if all(isfinite(x) for x in annual.values()) else None
    screen = {}
    for test, key, lhs, rhs, op in (
            ('sharpe','sharpe',metric('T','sharpe'),1.5,'GE'),
            ('years','years',low,0.,'GT'),
            ('mera','measure',metric('T','mera'),metric('CTRL','mera'),'LE'),
            ('dd','drawdown',metric('T','dd'),metric('CTRL','dd'),'GE'),
            ('w5','without_best5',metric('T','w5'),1.,'GE')):
        screen[key] = gate('PRIMARY:T-S6', test, lhs, rhs, op, 0.)
    require(screen == scores['T']['primary_screen'], 'primary_screen mismatch')
    for test, target in zip(('sharpe','return','dd','days'), (2.06,3.7,-4.7,61.4)):
        gate('TARGET:T-S6', test, metric('T',test), target, 'GE', 0.)
    for r in HALVES:
        for p in Q+('DAY',):
            ident = f'DAYLEG:DAY-S6:{r}' if p == 'DAY' else f'PAIR:T-S6~{p}-S6:{r}'
            means = []
            valid = True
            for side in ('D',) if p == 'DAY' else ('U','V'):
                cell = cells[p,r,side,0,'ALL']
                means.append(cell.mean)
                for test, value, minimum in (('dates', cell.dates, 20), ('tickers', cell.tickers, 5)):
                    name = test if p == 'DAY' else test+'_'+side
                    ok = gate(ident, name, value, minimum, 'GE', 0., under=value < minimum)
                    valid = valid and ok
            if p != 'DAY':
                gate(ident, 'mean', means[0], 0., under=not valid)
                gate(ident, 'spread', means[0], means[1], under=not valid)
        for p in ('T','DAY'):
            for test in ('x','k'):
                gate(f'DAYLEG:{p}-S6:{r}', test, getattr(amounts[p,r,'DAY','ALL'], test), 0.)
    ref_id = 'FULL:T-S6~REF118-S6'
    for test in ('x','k'):
        lhs = getattr(amounts['T','R','ALL','ALL'], test)
        gate('FULL:T-S6', test, lhs, 0.)
        for p in Q+('REF118',):
            rhs = getattr(amounts[p,'R','ALL','ALL'], test)
            gate(f'FULL:T-S6~{p}-S6', test, lhs, rhs)
    for test in ('return', 'days'):
        gate(ref_id, test, metric('T',test), metric('REF118',test))
    gate(ref_id, 'dd', metric('T','dd'), metric('REF118','dd'), 'GE', -TOL)
    gate(ref_id, 'sync', sync['T'], sync['REF118'], 'GE', -TOL)
    for r in HALVES:
        gate(ref_id, 'x_'+r, amounts['T',r,'ALL','ALL'].x, amounts['REF118',r,'ALL','ALL'].x)
    out['gate'] = make('gate', results)
    return next(s for s in ('INCONCLUSIVE','FAIL','PASS') if s in statuses)


def analyse(saved_views):
    """No disk access or callbacks. Exceptions identify incomplete or inconsistent evidence."""
    names = {f'C131:{p}-S6':p for p in P+('CTRL',)}
    require(names.keys() == saved_views.keys(), 'ID set')
    scores, books = {}, {}
    for full, p in names.items():
        views = saved_views[full]
        require(set(views) == (set(CTRL) if p == 'CTRL' else {'primary'}), 'view set')
        require(all({'tables','metadata','metrics'} <= set(v) for v in views.values()), 'view fields')
        view = views[CTRL[-1] if p == 'CTRL' else 'primary']
        scores[p] = view['metrics']
        if p != 'CTRL':
            books[p] = view['tables']
    tickers, labels = calendar(books['T']['positions'])
    out, rows = observed(books, tickers, labels)
    out.update(monetary(books, out['flow'], tickers, list(labels)))
    out.update(contrasts(rows, out['trade'], labels))
    status = evaluate(scores, out)
    return dict(schema='C131.analysis.v1', status=status, tables=out)
