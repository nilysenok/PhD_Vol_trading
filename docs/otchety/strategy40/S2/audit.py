"""Reconstruct fills from signal rows, compute cash as integer fractions and test exported books."""
import json
import math
import sys
from fractions import Fraction
from statistics import median

import numpy as np
import pandas as pd

from book import SCENARIOS
from k12dev import HERE, NAMES, M, TEMP, attempt, panel, sha, write


def integer(x):
    return int(100 * x + Fraction(1, 2))


def amount(px, qty, bp):
    return Fraction(str(px)) * int(qty) * (10000 + bp) / 10000


def audit_exit(p, i, j, b, goal, anchor, cfg, mode, end, shock):
    first = int(b['buy'])
    if mode=='offer':
        start=first+1+cfg.delay
        passed=np.flatnonzero(p.high[i,j,start:end]>goal)
        if len(passed):
            assert (b['status'],b['sell'],b['x'])==('offer',start+passed[0],goal)
            return
        goal=np.inf
    if mode == 'touch' and b['o'] < goal <= p.high[i, j, first]:
        assert b['status'] == 'touch' and b['x'] == goal and b['sell'] == first
        return
    v = p.close[i, j, first+1:end]
    events = [(end, 'time')]
    if mode=='rotate' and anchor:
        events.append((3,'time'))
    if mode=='defer' and anchor==0:
        events.append((25,'time'))
    if mode=='reopen' and anchor==0:
        events.append((8,'time'))
    if mode=='two_terms' and anchor==0:
        events.append((9,'time'))
    if mode == 'moving':
        goal = p.market[i,first+1:end,3]/p.market[i,3 if end==19 else 2,3]*goal
    reached=v>=goal
    if mode=='confirm':
        reached=reached & np.r_[False,reached[:-1]]
    for m in np.flatnonzero(reached):
        events.append((first + m + 2 + cfg.delay, 'target'))
    if mode == 'reprice':
        index = p.market[i,first+1:end,3]
        for m in np.flatnonzero(np.isfinite(v)&(index<=p.market[i,2,3]*math.exp(shock))):
            events.append((first+m+2+cfg.delay,'reprice'))
    if mode=='cross':
        path=p.market[i,first:end,3]-p.market[i,1,0]
        for m in np.flatnonzero((path[:-1]>=0)&(path[1:]<0)):
            events.append((first+m+2+cfg.delay,'cross'))
    if mode=='wave':
        path=p.market[i,first+1:end,3]
        for m in np.flatnonzero((path[:-1]<p.market[i,3,3])&(np.diff(path)<0)):
            events.append((first+m+3+cfg.delay,'wave'))
    if mode=='stale':
        if all(v[m]*p.market[i,3,3]<=anchor*p.market[i,first+1+m,3] for m in range(3)):
            events.append((first+4+cfg.delay,'stale'))
    if mode == 'pressure':
        weak = v <= anchor
        for m in np.flatnonzero(weak[1:] & weak[:-1]):
            events.append((first + m + 3 + cfg.delay, 'pressure'))
    when, reason = min(events, key=lambda x: x[0])
    sale = np.flatnonzero(np.isfinite(p.open[i, j, when:53]))[0] + when
    assert (reason, sale, p.open[i, j, sale]) == (b['status'], b['sell'], b['x'])


def verify_signals_58(p, signals):
    for j in range(M):
        a = p.open[:, j, 1]
        z = p.close[:, j, 1]
        logs = np.log(z / a)
        for day in range(len(p.days)):
            i = day + p.first
            window = logs[i-120:i]
            raw = window[np.isfinite(window)][-60:].tolist()
            if len(raw) == 60:
                mid = median(raw)
                sigma = 1.4826 * median([abs(y-mid) for y in raw])
                assert math.isclose(sigma, signals['Ascale'][day, j], abs_tol=1e-14)
                event = sigma > 0 and logs[i] < -2*sigma
            else:
                event = False
            for key in 'ATBDC':
                assert signals[key+'signal'][day, j] == event
            if event:
                next_c = p.close[i, j, 2]
                goal = math.sqrt(a[i]*z[i])
                assert signals['Daccept'][day, j] == (next_c < goal)
                assert signals['Baccept'][day, j] == (z[i] < next_c < goal)
                for key in 'ATC':
                    assert signals[key+'accept'][day, j]
                    assert signals[key+'target'][day, j] == goal


def recalc_limit(p, i, j, b, cfg, fund, budget, weight):
    k = b['buy'] if isinstance(b,np.void) else b
    v = p.high if cfg.upper else p.low
    if budget=='common_two':
        return min(recalc_limit(p,i,j,h+cfg.delay,cfg,fund,'past',weight) for h in (46,47))
    if budget=='pool':
        return min(recalc_limit(p,i,m,b,cfg,fund,'past',weight)
                   for m in np.flatnonzero(p.pool[i-p.first]))
    if budget == 'groups':
        values = [recalc_limit(p,i,NAMES.index(key),b,cfg,fund,'past',weight)
                  for key in 'MOEX SBER VTBR NVTK LKOH TATN'.split()]
        return min(values)
    if budget=='auction':
        turn=v[i,j,0]*p.volume[i,j,0]
    elif budget == 'current':
        t = k - cfg.delay - 1
        turn = v[i, j, t] * p.volume[i, j, t]
    elif budget == 'unlimited':
        turn = 1e15
    else:
        hist = [v[t, j, k] * p.volume[t, j, k] for t in range(i - 40, i)
                if np.isfinite(p.close[t, j, -1]) and np.isfinite(v[t, j, k])]
        turn = median(hist[-20:]) if len(hist) >= 20 else 0
    if budget=='fixed' and np.isfinite(turn):
        turn=min(turn,10000000/cfg.participation)
    if not np.isfinite(turn) or fund <= 2:
        return Fraction(0)
    return (min(Fraction(int(fund-2)*20, 2001), Fraction(str(turn))*cfg.participation/100)
            * cfg.fraction * Fraction(str(weight)) / 100)


def verify_book(p, sig, key, b, cfg, ceiling, spec):
    entry, end, mode, budget = spec
    x, j = np.nonzero(sig[key+'signal'])
    assert np.array_equal(x, b['day']) and np.array_equal(j, b['j'])
    net = np.zeros_like(ceiling)
    exp = np.zeros(net.shape)
    used = np.zeros_like(net, dtype=bool)
    for row in b:
        d, j = int(row['day']), int(row['j'])
        i, k = d+p.first, entry+cfg.delay
        if mode in ('scatter','hybrid'):
            k+=int(sig[key+'anchor'][d,j])
        from check_later import route
        if not sig[key+'accept'][d, j]:
            status = 'filter'
        else:
            lot = int(np.gcd.reduce(p.daily[i-20:i, j])) * cfg.multiple
            if 0 in p.daily[i-20:i, j]:
                lot = 0
            assert row['lot'] == lot
            lim = recalc_limit(p, i, j, k, cfg, ceiling[d, j], budget, sig[key+'weight'][d, j])
            assert row['limit'] == integer(lim)
            status = 'no_budget'
            if lim and lot:
                k,opening,passive,status=route(p,i,j,mode,sig[key+'anchor'][d,j],k,cfg)
                assert row['buy']==k
                if np.isfinite(opening):
                    unit = amount(opening,1,0 if passive else cfg.bp)
                    q = (lim // (lot * unit)) * lot
                    if mode in ('shares','shares_cap'):
                        worst=amount(p.close[i,j,45],1,cfg.bp)*Fraction(201,200)
                        q=lim//(lot*worst)*lot
                        if mode=='shares_cap':
                            def typical(t):
                                xs=[int(p.volume[l,j,t]) for l in range(i-40,i) if p.present[l,j,t] and p.present[l,j,53]]
                                return Fraction(median(xs[-20:])) if len(xs)>=20 else 0
                            q=min(q,min(typical(k),typical(8))*cfg.participation*cfg.fraction//(10000*lot)*lot)
                    if spec[2] == 'short' or (spec[2]=='mixed' and sig[key+'shock'][d,j] > 0):
                        rate = 1+Fraction(1,2000)+Fraction(1,1825)
                        cash = Fraction(int(ceiling[d,j])-3,100)
                        q = min(q,(cash//(lot*amount(p.open[i,j,k],1,-cfg.bp)*rate))*lot)
                    assert row['q'] == q
                    status = 'sub_lot' if q == 0 else None
        if status:
            assert row['status'] == status and row['q'] == row['net'] == row['fee'] == 0
            continue
        assert row['o'] == opening
        carry=mode in ('hold','calm') and getattr(p,mode)[i,j]
        stop=mode in ('atband','atstock')
        if stop:
            requested=getattr(p,mode)[i,j]
            carry=not requested
        if mode=='hybrid':
            carry=p.hold[i,j]
        if mode in ('earlier','liquid','morning','offer_am','shares','shares_cap','shares_once','night_limit','night_cancel','night_buy'):
            carry=True
        if carry:
            due=6 if mode=='earlier' else 10 if mode=='liquid' and not p.liquid[i+1,j] else 8
            if mode.startswith('night_'):
                due=1
            if mode=='morning':
                stamp=sig[key+'anchor'][d,j]
                due={0:1,1:1+cfg.delay,2:2+cfg.delay,8:8,10:10}[stamp]
            sell=next(t for t in range(due,53) if np.isfinite(p.open[i+1,j,t]))
            value=p.open[i+1,j,sell]
            if mode=='offer_am':
                limit=sig[key+'anchor'][d,j]
                hits=[t for t in range(1+cfg.delay,8) if p.high[i+1,j,t]>limit]
                if hits:
                    sell,value=hits[0],limit
                assert row['status']==('offer' if hits else 'carry')
            assert row['sell']==54+sell and row['x']==value
        elif stop:
            t=next(t for t in range(requested+cfg.delay,53) if np.isfinite(p.open[i,j,t]))
            assert (row['sell'],row['x'],row['status'])==(t,p.open[i,j,t],'recover')
        else:
            audit_exit(p, i, j, row, sig[key+'target'][d, j], sig[key+'anchor'][d, j], cfg, mode, end, sig[key+'shock'][d,j])
        sign = int(row['side']) if 'side' in row.dtype.names else 1
        assert sign in (-1,1)
        a, z = amount(row['o'],q,0 if passive else sign*cfg.bp), amount(row['x'], q, 0 if row['status']=='offer' else -sign*cfg.bp)
        gross = integer(a)
        fee = integer(a / 2000) + integer(z / 2000) + (integer(a*20/36500) if sign < 0 else 0)
        assert gross + integer(a/2000) <= ceiling[d, j]
        credit=integer(z)
        qty=0
        if mode in ('scale_out','offset'):
            t=next((ix for ix in range(7+cfg.delay,19) if p.present[i,j,ix]),19)
            close=p.close[i,j,6]
            if t<19 and close**2>=p.open[i,j,1]*p.close[i,j,2]:
                qty=(q//lot//2)*lot
                if mode=='offset' and close<p.open[i,j,1] and close>p.close[i,j,5]:
                    assert row['saved']==2*integer(amount(p.open[i,j,t],qty,0)/2000)
                    qty=0
            assert row['partial']==qty
            if qty:
                part=amount(p.open[i,j,t],qty,-cfg.bp)
                last=amount(row['x'],q-qty,-cfg.bp)
                assert (row['early'],row['pcash'],row['pfee'])==(t,integer(part),integer(part/2000))
                fee=integer(a/2000)+integer(part/2000)+integer(last/2000)
                credit=integer(part)+integer(last)
                bad=qty*100>p.volume[i,j,t]*cfg.participation
                assert row['over_out']==(bad or (q-qty)*100>p.volume[i,j,row['sell']]*cfg.participation)
        assert (gross, credit, fee) == (row['debit'], row['credit'], row['fee'])
        net[d, j] = sign*(credit - gross) - fee
        assert net[d, j] == row['net']
        filled = np.isfinite(p.open[i, j])
        weight = filled[k:row['sell']].sum() / filled.sum()
        if qty:
            held=np.arange(k,row['sell'])
            weight=((1-(held>=t)*qty/q)*filled[held]).sum()/filled.sum()
        exp[d, j] = gross * weight / cfg.reserve
        used[d, j] = True
        if carry:
            last=p.close[i,j,np.where(filled)[0][-1]]
            assert row['mark']==last
            value=integer(amount(last,q,0))
            net[d,j]=value-gross-integer(a/2000)
            net[d+1,j]=integer(z)-integer(z/2000)-value
            assert row['next_net']==net[d+1,j]
            used[d+1,j]=True
            avail=np.isfinite(p.open[i+1,j])
            exp[d+1,j]=gross/cfg.reserve*avail[:sell].sum()/avail.sum()
    return net, exp, used


def check_metrics(p, cfg, money, exp, mask, m):
    block = pd.DataFrame(money * M / (cfg.capital * 100))
    dd = block.cumsum()
    days = len(block)
    years = (p.days[-1].toordinal() - p.days[0].toordinal() + 1)/365.25
    free = (1 - pd.DataFrame(exp).mean(axis=1))*p.rf
    ret = block.mean(axis=1) + free
    computed = [(ret - p.rf).mean() * math.sqrt(days/years) / ret.std(),
                block.sum().mean() / years * 100, (dd.cummax()-dd).max().mean()*100,
                (block > 0).astype(float).where(mask).mean().fillna(0).mean()*100]
    published = [m[k] for k in ('sharpe', 'annual_pct', 'drawdown_pct', 'positive_pct')]
    assert money.sum() == round(m['net']*100)
    err = max(abs(a-b) for a,b in zip(computed, published))
    assert err < 1e-9, (computed, published)
    return err


def sampling(x, split, block=21):
    rng = np.random.Generator(np.random.PCG64(5801))
    means, pvals = [], []
    for part in np.split(x, [split]):
        n = len(part)
        indexes = rng.integers(0, n, size=(20000, math.ceil(n/block)))
        sums = np.zeros(len(indexes),dtype=part.dtype)
        for k, starts in enumerate(indexes.T):
            length = min(block, n-k*block)
            slices = np.lib.stride_tricks.sliding_window_view(np.r_[part, part[:length]], length)
            sums += slices.sum(axis=1)[starts]
        means.append(sums/n)
        pvals.append((1 + (sums >= 2 * part.sum()).sum())/20001)
    return np.partition(np.min(means, axis=0), 999)[999], max(pvals)


def audit(name, output, folder=HERE, extra=None):
    loc = TEMP / name
    journal = [json.loads(x) for x in (folder/'journal.jsonl').read_text().splitlines()]
    records = [r for r in journal if r['id'] == name]
    assert [r['state'] for r in records] == ['START', 'COMPLETE']
    for path, digest in records[-1]['output'].items():
        assert sha(loc/path) == digest
    result = json.loads((loc/'summary.json').read_text())
    p = panel()
    if result['number'] >= 67:
        from market import index
        index(p)
    with np.load(loc/'signals.npz') as data:
        sig = dict(data)
    assert np.array_equal(sig['days'], p.days.values)
    import check_signals, check_later, check_more
    if extra is not None:
        getattr(extra,'verify'+str(result['number']))(p,sig)
    elif result['number'] == 58:
        verify_signals_58(p, sig)
    else:
        program=check_more if result['number']>=82 else check_later if result['number']>=72 else check_signals
        getattr(program,'verify'+str(result['number']))(p,sig)
    groups = result['groups']
    errors, tested, totals = [], {}, {}
    for scenario,cfg in SCENARIOS.items():
        report = result['scenarios'][scenario]
        with np.load(loc/(scenario+'.npz')) as data:
            books = dict(data)
        if result['number']==97:
            check_signals.common_orders(books)
        if result['number']==88:
            for k in 'ABCD':
                rows=books[k][books[k]['q']>0]
                z=sig[k+'shock'][rows['day'],rows['j']]
                assert np.array_equal(rows['side'],np.where(z>0,-1,1))
        if result['number'] in (85,91,101,102,104,105,106,114,126,133):
            check_later.same(books,[(k,'D') for k in 'ABC'])
        if result['number'] in (115,121):
            check_later.same(books,[('A','D'),('B','T'),('C','T')])
        if result['number']==78:
            check_later.same(books,[('A','D'),('B','T'),('C','D')])
        if result['number'] in (107,108):
            first=books['C'][sig['Canchor'][books['C']['day'],books['C']['j']]==1]
            for field in ('day','j','q','debit','buy','o','limit'):
                assert np.array_equal(first[field],books['D'][field])
            if result['number']==107:
                assert np.array_equal(first,books['D'])
        if result['number']==110:
            for k in 'BC':
                for field in ('day','j','q','debit','buy','o'):
                    assert np.array_equal(books[k][field],books['D'][field])
        if result['number'] in (76,107,108):
            for k in 'AB':
                for field in ('day','j','q','debit','buy'):
                    assert np.array_equal(books[k][field],books['D'][field])
        if result['number']==137:
            extra.compare137(p,books)
        if result['number']==130:
            for k in 'BC':
                for field in ('day','j','q','debit','buy','o'):
                    assert np.array_equal(books[k][field],books['D'][field])
        if result['number']==125:
            check_later.same(books,[('A','B'),('A','C')])
        if result['number']==122:
            check_later.same(books,[('A','D')])
        if result['number']==119:
            check_later.same(books,[('B','D')])
        if result['number']==118:
            for k in 'ABCT':
                for field in ('day','j','q','debit','buy','o'):
                    assert np.array_equal(books[k][field],books['D'][field])
        if result['number'] in (73,79,93,117):
            for k in 'ABC':
                for field in ('day','j','q','debit','buy'):
                    assert np.array_equal(books[k][field],books['D'][field])
        if result['number']==72:
            check_later.fill72(books,sig)
        if result['number']==69:
            check_signals.match69(books,sig)
        if result['number'] in (67,68,70,87,90,103,111,112,113,123,124,132):
            check_signals.common_orders(books)
        if result["number"] in (61,64,65,71,74):
            check_signals.subset(books)
        if result['number'] == 66:
            check_signals.sides(books,sig,p,cfg)
        history = {}
        for key,b in books.items():
            prior = np.zeros((len(p.days), M), dtype=np.int64)
            prior[b['day'], b['j']] = b['net']
            carry=b[b['sell']>=54]
            if len(carry):
                d,j=carry['day'],carry['j']
                prior[d,j]-=carry['next_net']
                prior[d+1,j]+=carry['next_net']
            history[key] = np.vstack([np.zeros((1, M), dtype=int), prior.cumsum(axis=0)[:-1]])
        money = {}
        reconciled = {}
        totals[scenario] = {}
        for key,b in books.items():
            group = next((g for g in groups if key in g), [key])
            ceiling = cfg.reserve + np.minimum(0, np.min([history[k] for k in group], axis=0))
            spec = result['spec'][key]
            if result['number']==109 and key in 'AB':
                ceiling=ceiling//2
            if spec[3]=='pool':
                p.pool=sig[key+'signal']
                ceiling[:]=np.where(p.pool,ceiling,cfg.reserve).min(axis=1,keepdims=True)
            if spec[3]=='groups':
                js=[NAMES.index(k) for k in 'MOEX SBER VTBR NVTK LKOH TATN'.split()]
                minimum=np.min(ceiling[:,js],axis=1)
                for j in js:
                    ceiling[:,j]=minimum
            if result['number']==95 and key in 'XYZ':
                net,exp,active=check_more.check95(p,key,books,reconciled,report)
            elif result['number'] in (62,75) and key in 'XYZ':
                net,exp,active = check_signals.verify_random(p,key,b,books,reconciled)
            elif spec[3]=='legs':
                with np.load(loc/(scenario+'_parts.npz')) as legs:
                    parts=[legs[f] for f in sorted(legs) if f.startswith(key)]
                verify=getattr(extra,'legs'+str(result['number']))
                net,exp,active=verify(p,sig,key,b,cfg,ceiling,parts,verify_book)
            elif spec[3] == 'split':
                with np.load(loc/(scenario+'_parts.npz')) as legs:
                    parts = legs['first'], legs['second']
                if result['number']==116:
                    net,exp,active=extra.parts116(p,sig,b,cfg,ceiling,parts,verify_book)
                elif result['number']==109:
                    net,exp,active=extra.parts109(p,sig,b,cfg,ceiling,parts,verify_book,books)
                else:
                    net, exp, active = check_signals.verify_split(p,sig,b,cfg,ceiling,spec,parts,verify_book,key)
            else:
                net, exp, active = verify_book(p, sig, key, b, cfg, ceiling, spec)
            errors.append(check_metrics(p, cfg, net, exp, active, report['arms'][key]))
            totals[scenario][key] = [len(b), active.sum(), net.sum()]
            reconciled[key] = net,exp,active
            money[key] = net
        for left,right,shift in result['pairs']:
            x = (money[left] - money[right]).sum(axis=1) * 100/cfg.capital
            test = report['tests'][left]
            assert np.allclose([v.mean() for v in np.split(x,[p.split])],
                               test['halves'], atol=1e-12, rtol=0)
            if scenario == 'base':
                tested[left] = {}
                for k in (21, 10, 42):
                    daily = (money[left]-money[right]).sum(axis=1)
                    unit=cfg.capital//100
                    lb, pv = sampling(daily+round(shift*unit), p.split, k)
                    lb/=unit
                    ref = test['blocks'][str(k)]
                    assert abs(lb-ref['lb']) < 1.e-10 and pv==ref['p']
                    tested[left][k] = (lb, pv)
    details = dict(source=name, summary=sha(loc/'summary.json'), max_error=max(errors),
                   totals=totals, bootstrap=tested, comparisons=len(errors)*4)
    write(output/'audit.json', details)
    print(details['source'], details['comparisons'], max(errors), totals['base'])


if __name__ == '__main__':
    with attempt(sys.argv[2], ['audit.py', 'book.py', 'check_signals.py', 'market.py', 'check_later.py','check_more.py']) as dest:
        audit(sys.argv[1], dest)
