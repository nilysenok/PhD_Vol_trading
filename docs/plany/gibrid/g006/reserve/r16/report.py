"""Registered ledger and decisions; all menus/methods are always retained."""
from collections import defaultdict
from model import METHODS, MENUS
from metrics import weights, score, contrast, serialize, checks
from numeric import I
from status import menu_status, block_status, branch_status


def record(branch, block, kind, rule, ticker='ALL', **data):
    return dict(branch=branch, block=block, h=22, kind=kind, rule=rule, ticker=ticker,
                attempts=int(kind == 'loss'), full_openings=0, test2019_openings=0,
                source='R15A sealed out; R16 pointwise menu', **serialize(data))


def rmse(data):
    if data is None:
        return {'reason': 'unavailable'}
    out = dict(data)
    out['rmse'] = data['mse'].sqrt()
    return out


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['branch'], r['block']].append(r)
    if len(groups) != 18:
        raise ValueError('expected exactly 18 blocks')
    ledger, dates, decisions, oldloss = [], [], [], []
    for (branch, block), raw in groups.items():
        outer = block == branch[1:]
        good = weights(raw)
        names = sorted({r['ticker'] for r in raw})
        scored, compared = {}, {}
        for menu in ('M0',) + MENUS:
            for method in METHODS:
                field = 'M0_' + method if menu == 'M0' else 'R16_' + menu + '_' + method
                scored[menu, method] = score(good, field, method) if good else None
                if menu != 'M0':
                    ledger.append(record(branch, block, 'loss', field,
                                         **rmse(scored[menu, method])))
                else:
                    oldloss.append(dict(branch=branch, block=block, h=22, rule=method,
                                        **serialize(rmse(scored[menu, method]))))
            for method in METHODS[1:]:
                field = 'M0_' + method if menu == 'M0' else 'R16_' + menu + '_' + method
                base = 'M0_W' if menu == 'M0' else 'R16_' + menu + '_W'
                value = contrast(good, field, base, method) if good else None
                compared[menu, method] = value
                c = value[0] if value else {'reason': 'unavailable'}
                kind = 'reference' if menu == 'M0' else 'contrast'
                ledger.append(record(branch, block, kind, menu + '_' + method + '/W', **c))
                if outer and menu != 'M0':
                    for name in names:
                        if value:
                            dat = dict(value[4][name], eligible=int(name in value[3]))
                        else:
                            dat = {'reason': 'unavailable'}
                        ledger.append(record(branch, block, 'name', menu + '_' + method + '/W',
                                             name, **dat))
                    if value:
                        dates.extend(dict(branch=branch, block=block, h=22, menu=menu,
                                          rule=method + '/W', tp=day,
                                          **serialize({'gain': value}))
                                     for day, value in value[2].items())
        for method in METHODS[1:]:
            statuses, reasons = [], []
            for menu in MENUS:
                c, old = compared[menu, method], compared['M0', method]
                if c and old:
                    test = checks(c[0], scored[menu, method], scored[menu, 'W'], old[0])
                else:
                    test = dict(available=False, eligible_rows=0)
                status, reason = menu_status(test, outer)
                statuses.append(status)
                reasons.append(reason)
            decisions.append(dict(branch=branch, block=block, h=22, rule=method + '/W',
                                  status=block_status(statuses), outer=int(outer),
                                  **{menu + '_status': s for menu, s in zip(MENUS, statuses)},
                                  **{menu + '_reason': s for menu, s in zip(MENUS, reasons)}))
            for left, right in (('M1', 'M0'), ('M2', 'M1'), ('CI', 'M2')):
                a, b = compared[left, method], compared[right, method]
                data = {'D': a[0]['D'] - b[0]['D']} if a and b else {'reason': 'unavailable'}
                ledger.append(record(branch, block, 'transfer', left + '-' + right + '_' + method + '/W',
                                     **data))
    if len(ledger) != 1182 or sum(x['attempts'] for x in ledger) != 270:
        raise ValueError('ledger count contract failed')
    if len(decisions) != 72:
        raise ValueError('decision count contract failed')
    verdict = []
    for method in METHODS[1:]:
        branch_results = []
        for branch, count, req in (('E2016', 4, 3), ('E2018', 12, 9)):
            selected = [r for r in decisions if r['rule'] == method + '/W' and r['branch'] == branch]
            outer = [r for r in selected if r['outer']]
            inner = [r['status'] for r in selected if not r['outer']]
            if len(outer) != 1 or len(inner) != count:
                raise ValueError('branch/block contract failed')
            status = branch_status(outer[0]['status'], inner, req)
            branch_results.append(status)
            verdict.append(dict(branch=branch, rule=method + '/W', status=status,
                                supported=sum(s in ('pass', 'fail') for s in inner),
                                passes=inner.count('pass'), required=req))
        verdict.append(dict(branch='ALL', rule=method + '/W',
                            status='pass' if branch_results == ['pass', 'pass'] else
                            'unavailable' if 'unavailable' in branch_results else 'fail'))
    return ledger, dates, decisions, verdict, oldloss
