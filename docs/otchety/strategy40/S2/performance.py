"""K-073 development metrics, coverage and paired calendar tests."""
from collections import Counter

import numpy as np

from book import SCENARIOS, matrices
from k12dev import M, NAMES


def halves(x, split):
    return [float(x[:split].mean()), float(x[split:].mean())]


def bootstrap(x, split, block, repeats=20000):
    """Cyclic block means from a doubled vector's prefix sums."""
    rng = np.random.default_rng(5801)
    means, pv = [], []
    for v in x[:split], x[split:]:
        n = len(v)
        starts = rng.integers(n, size=(repeats, (n + block - 1) // block))
        ends = starts + np.minimum(block, n - np.arange(0, n, block))
        prefix = np.r_[0, np.cumsum(np.tile(v, 2))]
        sums = (prefix[ends] - prefix[starts]).sum(axis=1)
        sm = sums / n
        means.append(sm)
        pv.append((1 + int((sums >= 2 * v.sum()).sum())) / (1 + repeats))
    return dict(lb=np.sort(np.minimum(*means))[repeats // 20 - 1], p=max(pv))


def money_bootstrap(net_kopecks, shift, split, block, capital):
    per_bp=capital//100
    assert per_bp*100==capital and (shift*per_bp).is_integer()
    x=net_kopecks+int(shift*per_bp)
    assert x.dtype.kind=='i'
    result=bootstrap(x,split,block)
    result['lb']/=per_bp
    return result


def holm(values):
    order = np.argsort(values)
    sorted_p = np.asarray(values)[order] * np.arange(len(order), 0, -1)
    return np.minimum(1, np.maximum.accumulate(sorted_p))[np.argsort(order)]


def dd(series):
    c = series.cumsum(axis=0)
    return (np.maximum.accumulate(c, axis=0) - c).max(axis=0)


def coverage(mask, split):
    n = mask.sum()
    first = mask[:split].sum()
    names = mask.any(0).sum()
    dates = mask.any(1).sum()
    return dict(n=int(n), first=int(first), second=int(n-first), names=int(names),
                dates=int(dates), ok=bool(n >= 50 and min(first, n-first) >= 20
                                         and names >= 5 and dates >= 25))


def metrics(p, rule, b, cfg, parts=None):
    a = matrices(p, b, cfg)
    if parts is not None:
        child = [matrices(p, part, cfg) for part in parts]
        a['exp'] = sum(v['exp'] for v in child)
        if rule.budget!='legs':
            a['split'] = child[1]['q'] > 0
        else:
            assert (a['exp']<=1.00001).all()
            a['early_qty']=sum(v['q']*((v['sell']==10)|((v['sell']>=54)&(v['sell']<62))) for v in child)
    filled = a['q'] > 0
    count = a['active'].sum(0)
    days = p.days
    years = ((days[-1] - days[0]).days + 1) / 365.25
    scale = np.sqrt(len(days) / years)
    net = a['net'] * M / (cfg.capital * 100)
    trade = net.mean(1)
    exp = a['exp'].mean(1)
    free = (1 - exp) * p.rf
    total = trade + free
    extra = total - p.rf
    sd = total.std(ddof=1)
    sharpe = extra.mean() * scale / sd if sd else 0
    positive = ((net > 0).sum(0) / count.clip(min=1)).mean()
    active = a['active'].sum(1)
    worst = np.argsort(trade)[:3]
    best = np.argsort(trade)[-3:]
    cents = cfg.capital * 100
    booked = b['status'] != 'filter'
    hit = b['q'] > 0
    i, j = b['day'][hit] + p.first, b['j'][hit]
    return dict(
        sharpe=sharpe, sharp252=sharpe * np.sqrt(252) / scale,
        excess_sd_sharpe=extra.mean() * scale / extra.std(ddof=1) if extra.std() else None,
        annual_pct=trade.sum() / years * 100, drawdown_pct=dd(net).mean() * 100,
        portfolio_dd_pct=dd(trade) * 100, positive_pct=positive * 100,
        free_annual_pct=free.sum() / years * 100, exposure_pct=exp.mean() * 100,
        turnover=(b['debit'] + b['credit']).sum() / cents,
        potential=len(b), orders=booked.sum(), coverage=coverage(filled, p.split),
        common_days=(active > 1).sum(), max_active=active.max(), idle_days=(active == 0).sum(),
        over_buy=b['over_in'].sum(), over_sell=b['over_out'].sum(),
        lot_conflict=(b['q'][hit] % p.daily[i, j] != 0).sum(),
        fill_requested=b['debit'].sum() / max(1, int(booked.sum()) * cfg.reserve),
        fill_limit=b['debit'].sum() / max(1, b['limit'].sum()),
        status=dict(Counter(b['status'].tolist())), missed_deadline=(b['sell'] > np.where(b['sell']>=54,62,
                    np.where(rule.anchor[b['day']+p.first,b['j']]>0,19,9)
                    if rule.exit=='two_terms' else
                    np.where(rule.anchor[b['day']+p.first,b['j']]>0,rule.end,8)
                    if rule.exit=='reopen' else
                    np.where(rule.anchor[b['day']+p.first,b['j']]>0,rule.end,25)
                    if rule.exit=='defer' else rule.end)).sum(),
        crossed=(b['o'][hit] >= rule.target[i, j]).sum(),
        gross=b['gross'].sum()/100, fee=b['fee'].sum()/100, net=b['net'].sum()/100,
        impact=(b['gross'] - b['net'] - b['fee']).sum()/100,
        bp_day=trade.mean()*1e4, halves=halves(trade*1e4, p.split),
        without_top3=(trade.sum() - trade[best].sum()) * 1e4 / (len(days)-3),
        worst=[[str(days[k].date()), trade[k] * 1e4, active[k]] for k in worst],
        years={str(y): trade[days.year == y].sum() * cfg.capital for y in days.year.unique()},
        stocks=dict(zip(NAMES, a['net'].sum(0)/100)),
        omit_one_bp_day=dict(zip(NAMES, (a['net'].sum() - a['net'].sum(0)) * 1e4 / cents / len(days)))
    ), a


def contrast(p, a, b, cfg, shift, full):
    gap = a['net'] - b['net']
    daily = gap.sum(1) * 100 / cfg.capital
    both = (a['q'] > 0) & (b['q'] > 0)
    changed = ((a['q'] > 0) != (b['q'] > 0)) | (both & (
        (a['buy'] != b['buy']) | (a['sell'] != b['sell']) | (a['q'] != b['q'])))
    changed |= both & ((a['opening'] != b['opening']) | (a['debit'] != b['debit']))
    if 'early_qty' in a:
        changed |= a['early_qty']!=b['early_qty']
    if 'partial' in a:
        changed |= a['partial']!=b['partial']
    if 'split' in a:
        changed |= a['split']
    amounts=[item['debit'].sum(1) for item in (a,b)]
    common_cash=np.minimum(*amounts)
    normalized=[item['net'].sum(1)* (common_cash/value.clip(min=1))
                for item,value in zip((a,b),amounts)]
    feature = daily + shift
    stats = dict(equal=halves((normalized[0]-normalized[1])*100/cfg.capital,p.split),
                 bp_day=daily.mean(), halves=halves(daily, p.split),
                 shifted=halves(feature, p.split), common=coverage(both, p.split),
                 different=[changed[:p.split].sum(), changed[p.split:].sum()],
                 common_bp_day=gap[both].sum() * 100 / cfg.capital / len(daily),
                 left_only=((a['q'] > 0) & ~both).sum(), right_only=((b['q'] > 0) & ~both).sum(),
                 nominal_diff=(both & (a['debit'] != b['debit'])).sum())
    if full:
        top = np.argsort(-daily, kind='stable')[:3]
        stats.update(
            blocks={str(k): money_bootstrap(gap.sum(1),float(shift),p.split,k,cfg.capital) for k in (21, 10, 42)},
            top3=[str(p.days[k].date()) for k in top],
            without_top3=np.delete(daily, top).mean(),
            years={str(y): gap[p.days.year == y].sum()/100 for y in p.days.year.unique()},
            stocks=dict(zip(NAMES, gap.sum(0)/100)),
            omit_one=dict(zip(NAMES, (gap.sum()-gap.sum(0))*100/cfg.capital/len(daily))))
    return stats


def judge(out, pairs, number):
    main = out['base']
    tests = main['tests']
    raw = []
    for left, right, shift in pairs:
        t = tests[left]
        t['powered'] = (all(main['arms'][a]['coverage']['ok'] for a in (left, right) if not (number==66 and a=='Z'))
                        and min(t['different']) >= 10)
        if number==102 and left=='B':
            t['powered'] &= min(main['B_A']['different'])>=10
        if number==97 and left=='C':
            t['powered'] &= all(min(main['C_'+k]['different'])>=10 for k in 'AB')
        if number==93 and left in 'BC':
            t['powered'] &= min(main['partial'][left]['halves'])>=10
            if left=='C':
                t['powered'] &= min(main['C_B']['different'])>=10
        if number==92:
            t['powered'] &= min(main['transfer'][left]['dates'])>=20
        if number in (89,134):
            t['powered'] &= all(b['n']>=20 for b in main['balance'][left])
        if number==88 and left in 'BC':
            t['powered'] &= min(main['risk'][left]['halves'])>=20
        if number in (84,85,114,124):
            t['powered'] &= all(min(row['count'])>=20 for row in main['matched'][left])
        if number==83:
            t['powered'] &= min(main['shared']['dates'])>=20
        if number in (82,87):
            t['powered'] &= min(t['common']['first'],t['common']['second'])>=20
        if number==118 and left=='C':
            t['powered'] &= min(main['extra']['different'])>=10
        if number==127 and left in 'BC':
            t['powered'] &= min(main['extra'][left]['count'])>=10
        if number==125 and left in 'BC':
            t['powered'] &= min(main['extra'][left]['count'])>=10
        if number==137 and left=='C':
            t['powered'] &= min(main['extra']['C_A']['different'])>=10
        if number==117:
            t['powered'] &= min(main['extra'][left])>=10
        if number==115 and left=='C':
            t['powered'] &= min(main['extra']['C_B']['different'])>=10
        if number==111 and left=='C':
            t['powered'] &= min(main['extra']['extra']['different'])>=10
        if number==110 and left in 'BC':
            t['powered'] &= bool(min(main['extra'][left]['halves'])>=20)
            if left=='C':
                t['powered'] &= bool(min(main['extra']['cancel'])>=10)
        if number==109 and left in 'BC':
            t['powered'] &= bool(min(main['extra'][left]['dates'])>=20)
        if number==108:
            t['powered'] &= bool(min(main['extra'][left]['actions'])>=20)
        if number==107 and left in 'AB':
            t['powered'] &= bool(min(main['extra'][left]['halves'])>=20)
        if number == 76 and left in 'AB':
            t['powered'] &= bool(min(main['night'][left]['halves'])>=20)
        if number in (73,78) and left=='C':
            t['powered'] &= bool(min(main['C_A']['different'])>=10)
        if number == 72:
            t['powered'] &= bool(min(main['paired'][left]['halves'])>=20)
        if number == 69 and left=='C':
            t['powered'] &= bool(min(main['breadth']['halves'])>=20)
        if number == 66 and left in 'AC':
            t['powered'] &= bool(min(main['charges']['long' if left=='A' else 'short']) >= 10)
        raw.append(t['blocks']['21']['p'] if t['powered'] else 1.)
    for (left, right, shift), adjusted in zip(pairs, holm(raw)):
        t = tests[left]
        t['adjusted'] = adjusted
        t['checks'] = {
            'coverage': t['powered'],
            'interval': t['blocks']['21']['lb'] > 0, 'holm': adjusted < .05,
            **{s: min(out[s]['tests'][left]['shifted']) > 0 for s in ('base', 'b7', 'late')}
        }
        if shift or number >= 59:
            t['checks']['absolute'] = all(min(out[s]['arms'][left]['halves']) > 0
                                          for s in ('base', 'b7'))
        m = main['arms'][left]
        if number==136:
            v=[out[k]['arms'][left] for k in ('m50','m100')]
            t['checks']['growth']=m['net']<v[0]['net']<v[1]['net']
            t['checks']['capacity']=all(min(out[k]['tests'][left]['halves']+
                    out[k]['arms'][left]['halves'])>0 for k in ('m50','m100'))
            t['checks']['pressure']=all(out[k]['arms'][left]['over_buy']<=out[k]['arms']['D']['over_buy']
                                        for k in ('m50','m100'))
        if number==135:
            info=main['extra']
            t['checks']['equal']=min(info['A']['rate']-info['X']['rate'])>0 if left=='A' else min(t['equal'])>0
        if number==133:
            t['checks']['sectors']=min(main['extra'][left])>0
            t['checks']['equal']=min(t['equal'])>0
        if number==132:
            t['checks']['without_year']=m['net']>max(m['years'].values())
        if number==131:
            d=main['arms']['D']
            t['checks']['risk']=all(m[key]<d[key] for key in ('drawdown_pct','portfolio_dd_pct'))
            t['checks']['preserve']=d['net']<=0 or m['net']>=.8*d['net']
            t['checks']['equal']=min(t['equal'])>0
        if number==130:
            t['checks']['pressure']=m['over_sell']<main['arms']['D']['over_sell']
            if left=='A':
                t['checks']['balanced']=min(main['extra']['balanced'])>0
        if number==127 and left in 'BC':
            t['checks']['added']=min(main['extra'][left]['increment'])>0
        if number==125 and left in 'BC':
            t['checks']['added']=min(main['extra'][left]['repeat'])>0
        if number==126:
            t['checks']['additional']=min(main['extra'][left]['half'])>0 if left in 'AB' else main['extra']['without']>0
        if number==121:
            t['checks']['without_best']=main['extra'][left]['without']>0
        if number==120 and left=='C':
            t['checks']['balanced']=min(main['extra']['balanced'])>0
        if number==118 and left=='C':
            t['checks']['initial']=min(main['extra']['halves'])>0
        if number==115 and left=='C':
            t['checks']['initial']=min(main['extra']['C_B']['halves'])>0
        if number==111 and left=='C':
            t['checks']['initial']=min(main['extra']['extra']['halves'])>0
        if number==109 and left in 'BC':
            t['checks']['full']=min(main['extra'][left]['against'])>0
        if number==104:
            extra=main['extra'][left]
            t['checks']['ex_market']=extra['missing']==0 and min(extra['adjusted'])>0
        if number==102 and left=='B':
            t['checks']['initial']=min(main['B_A']['halves'])>0
        if number in (98,99,100,101,105,106,109,112,113,115,116,119,121,128,129) or (number in (110,122) and left=='A'):
            t['checks']['equal']=min(t['equal'])>0
        if number==96:
            t['checks']['capacity']=all(min(out[v]['tests'][left]['halves']+
                    out[v]['arms'][left]['halves'])>0 for v in ('m50','m100'))
            t['checks']['joint']=out['joint']['arms'][left]['net']>0
        if number==95:
            t['checks']['random']=main['orientation'][left]['adjusted']<.05
        if number==94:
            t['checks']['equal']=min(t['equal'])>0
            t['checks']['drawdowns']=all(m[key]<main['arms'][right][key]
                                       for key in ('drawdown_pct','portfolio_dd_pct'))
        if number==93 and left in 'BC':
            t['checks']['increment']=min(main['B_A' if left=='B' else 'C_B']['halves'])>0
        if number==92:
            t['checks']['group']=main['transfer'][left]['minimum']>0
            t['checks']['equal']=min(t['equal'])>0
        if number in (89,134):
            t['checks']['balance']=all(abs(b['bias'])<=.25 for b in main['balance'][left])
            t['checks']['equal']=min(t['equal'])>0
        if number==88:
            info=main['risk'][left]
            t['checks']['excess']=info['missing']==0 and min(info['signed'])>0
        if number in (114,124):
            t['checks']['matched']=all(row['net']>0 for row in main['matched'][left])
        if number in (84,85):
            t['checks']['matched']=all(min(row['net'],row['gross'])>0 for row in main['matched'][left])
        if number==83:
            t['checks']['shared']=min(main['shared']['gap'][left])>0
            t['checks']['equal']=min(t['equal'])>0
            t['checks']['single']=all(min(np.subtract(m['halves'],main['arms'][k]['halves']))>0
                                      for k in 'TU')
        if number==90:
            vals=[t['years'][str(y)] for y in range(2017,2022)]
            t['checks']['years']=sum(vals)>max(vals) and vals[-1]>0
        if number==87:
            vals=list(t['years'].values())
            t['checks']['years']=sum(vals)>max(vals)
        if number in (82,123):
            t['checks']['omit']=min(t['omit_one'].values())>0
        if number == 81:
            for scen in ('base','late'):
                ar=out[scen]['arms']
                t['checks']['tail_'+scen]=(ar[left]['worst'][0][1]>ar[right]['worst'][0][1]
                                           and ar[left]['drawdown_pct']<ar[right]['drawdown_pct'])
        if number == 80:
            t['checks']['equal']=min(t['equal'])>0
        if number in (73,79,119,131):
            t['checks']['tail'] = m['worst'][0][1] > main['arms']['D']['worst'][0][1]
        if number==116:
            t['checks']['fill']=m['fill_requested']>=.5
            t['checks']['pressure']=m['over_buy']<main['arms']['D']['over_buy']
        if number == 60:
            t['checks']['fill'] = m['fill_requested'] >= .5
        t['goals'] = [m['sharpe'] >= 1.98, m['annual_pct'] >= 4.4,
                      m['drawdown_pct'] <= 4.8, m['positive_pct'] >= 58.8]
        if number==137:
            t['checks']['goals']=all(t['goals'])
            t['checks']['joint']=out['joint']['arms'][left]['net']>0
            if left=='C':
                t['checks']['single']=min(main['extra']['C_A']['halves'])>0
        if number==97:
            t['checks']['goals']=all(t['goals'])
            if left=='C':
                t['checks']['single']=all(min(main['C_'+k]['halves'])>0 for k in 'AB')
        t['effect'] = all(t['checks'].values())
    rejected = not any(tests[a]['effect'] for a, _, _ in pairs)
    powered = all(tests[a]['powered'] for a, _, _ in pairs)
    if not rejected:
        return 'ADVANCE'
    return 'REJECT' if powered else 'INSUFFICIENT'
