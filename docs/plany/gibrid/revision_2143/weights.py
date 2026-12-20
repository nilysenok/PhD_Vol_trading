"""Audit signed DEV training weights. Never issues forecasts, fits or evaluates a loss."""
import csv
import hashlib
import io
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'fundamental_2133'
CACHE = Path(os.environ['GIBRID_CACHE'])
RECEIPT = '384a08bbff4c313e1393fb10485e0d1c4dc182a20a441c8afd95b5c2e3fbe6f0'
NAMES = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
A = (1, 5, 22)
OUT = defaultdict(list)


def checked(path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    return path


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype='<f8').tobytes()).hexdigest()


def blocks(tag, year, seals, lock):
    path = checked(CACHE.parent / ('ages-' + tag + '.npz'), seals['DUE'][tag])
    end = np.datetime64(str(year) + '-01-01')
    history = []
    with np.load(path, allow_pickle=False) as archive:
        for name in NAMES:
            d = archive['d' + name]
            assert d[-1] < np.datetime64(str(year + 1) + '-01-01') and (np.diff(d).astype(int) > 0).all()
            d, r = d[d < end], archive['a' + name][d < end]
            np.testing.assert_allclose(r, archive['b' + name][:len(d)], rtol=1e-10, atol=1e-14)
            history.append((d, r))
    for j in range(1 + 4*(year-2015)):
        q = np.datetime64('2014-10') + j*3
        name = f'{tag}_{2014+(j+3)//4}Q{1+(j+3)%4}'
        s = np.unique(np.concatenate([d[(d >= q) & (d < q+3)] for d, r in history]))
        anchors = {}
        if j:
            for h in A:
                code = name + '_' + str(h)
                path = checked(CACHE / (code+'.npz'), seals['SEAL'][code])
                with np.load(path, allow_pickle=False) as db:
                    np.testing.assert_array_equal(s, db['s'])
                    anchors[h] = db['y'], db['v']
        # Work backwards from each actual session, including zero days in the personal clock.
        y = np.zeros((len(s), 17, 22))
        v = np.full(y.shape, np.datetime64('NaT', 'D'))
        ratio = np.zeros_like(y)
        on, path_ok = np.zeros(y.shape, bool), np.zeros(y.shape, bool)
        for i, (d, r) in enumerate(history):
            days = np.flatnonzero((d >= q) & (d < q+3))
            orig = np.searchsorted(s, d[days])
            assert days[0] >= 66
            past = r[days[:, None] - np.arange(1, 67)]
            b = (np.where(past > 0, past, 0).sum(1) / np.maximum(1, (past > 0).sum(1)))
            b[b == 0] = .0004
            recent = past[:, :22]
            level = np.where(recent>0, recent, 0).sum(1) / (recent>0).sum(1)
            active = r[days] > (2+1e-10)*level
            valid = r[days[0]-1:days[-1]+1] > 0
            for loc, k in enumerate(days):
                prior = [x for x in r[k-22:k] if x>0]
                assert active[loc] == (r[k]*len(prior) > (2+1e-10)*sum(prior))
            for h in range(1, 23):
                ix = orig[:-h], i, h-1
                v[ix] = d[days[h:]]
                y[ix] = np.where(r[days[h:]] > 0, r[days[h:]], 0)
                ratio[ix] = y[ix] / b[:-h]
                on[ix] = active[h:]
                path_ok[ix] = np.lib.stride_tricks.sliding_window_view(valid, h+2).all(1)
        if j:
            for h in range(1, 23):
                key = lock[name + '_' + str(h)]
                val, dt = y[:, :, h-1], v[:, :, h-1]
                target = np.where(np.isnat(dt), np.nan, val)
                if h in A:
                    target, dates = anchors[h]
                    np.testing.assert_array_equal(dt, dates)
                    np.testing.assert_allclose(val, np.where(target > 0, target, 0), rtol=1e-10, atol=1e-14)
                assert digest(target) == key['labels'] and digest(dt.astype('int64')) == key['dates']
        yield s, y, v, ratio, on, path_ok


def build(key, parts, meta):
    s, y, v, ratio, on, path_ok = (np.concatenate(a) for a in zip(*parts))
    t, i, h = np.where(y > 0)
    d, a = v[t, i, h], s[t]
    assert len(t) == meta['n_train'] and str(max(d)) == meta['latest']
    assert np.all((d > a) & (d < np.datetime64(key.split('_')[1][:4] +
        ('-01-01' if 'Q' not in key else '-%02d-01' % (3*int(key[-1])-2)))))
    # Primary counts use h1, then verify equality of the supports as sets.
    n = np.count_nonzero(h == 0)
    fact = (d - d.min()).astype(int)
    pair = 17*fact + i
    assert np.array_equal(np.unique(pair), np.sort(pair[h == 0]))
    counts = np.bincount(22*i+h, minlength=374)
    assert counts.min() > 0
    units = n / counts[22*i+h] / 17
    w22 = units / 22
    w3 = units * np.isin(h+1, A) / 3
    # Secondary implementation only after both weight arrays have been fixed.
    from ..fundamental_2133 import joint
    for arm in (0, 1, 3, 4):
        trial = joint.weights(y, v, arm)
        np.testing.assert_allclose(trial[t, i, h], w3 if arm == 3 else w22, rtol=1e-14, atol=0)
        assert not np.any(trial[y <= 0])
    month = d.astype('datetime64[M]').astype(int)
    q = (month - 537)//3  # months since October 2014
    year = 'Q' not in key
    assert q.min() == 0 and q.max() == len(parts)-1
    assert (q == (a.astype('datetime64[M]').astype(int)-537)//3).all()
    date, idx = np.unique(d, return_inverse=True)
    start = np.cumsum([0]+[len(a[0]) for a in parts])[q]
    order = np.searchsorted(s, d) - start + 1
    r = ratio[t, i, h]
    lag = (d-a).astype(int)
    active, known = on[t, i, h], path_ok[t, i, h]
    for label, w in [('22', w22), ('3', w3)] + [('h'+str(k), units*(h == k-1)) for k in A]:
        np.testing.assert_allclose(w.sum(), n, rtol=1e-13)
        p = w/n
        dw, pw, ow, iw = [np.bincount(x, p) for x in (idx, pair, t, i)]
        np.testing.assert_allclose(iw, np.full(17, 1/17), rtol=1e-12)
        def ess(x):
            return 1/(x*x).sum()
        def tv(x):
            return abs(np.bincount(x, p-w3/n)).sum()/2
        def avg(x):
            return (x*p).sum()
        hit = p > 0
        z = np.bincount(idx, w*(r-1))
        first = np.argmax(z)
        common = dict(key=key, H=label)
        OUT[''].append(dict(**common, N=n, cells=hit.sum(), pairs=(pw>0).sum(), dates=(dw>0).sum(),
            ess_cells=ess(p), ess_pair=ess(pw), ess_date=ess(dw), ess_origin=ess(ow), ess_name=ess(iw),
            tv_pairs_vs3=tv(pair), tv_dates_vs3=tv(idx), tv_origin_vs3=tv(t), share_q4=avg(q==0),
            mean_h=avg(h+1), days=avg(lag), origin_pos=avg(t-start+1),
            fact_pos=avg(order), first22=avg(order<=22), mean_rel=avg(r), q4_rel=avg(r*(q==0))/avg(r),
            peak=date[first], peak_mass=dw[first], push=z.sum(), peak_push=z[first], ex_peak=z.sum()-z[first],
            ex_q4=z[idx[q==0].max()+1:].sum(), max_mass=max(dw)))
        if not year:
            continue
        # Drop only scored observations, with the original personal clock and baselines.
        group = (22*i+h)[hit]
        mass = np.unique(group).size
        by_day = 374*idx[hit] + group
        n_date = np.bincount(idx[h==0])
        def omitted(x):
            return np.bincount(by_day, x[hit], minlength=len(date)*374).reshape(-1, 374)
        seen = omitted(np.ones_like(p))
        pulse = omitted(r-1)
        assert np.max(seen) == 1
        used = seen.sum(0)>0
        def remaining(num, score, cap):
            den = (seen.sum(0)-num)[..., used]
            assert den.min() > 0
            return cap * ((pulse.sum(0)-score)[..., used]/den).sum(-1)/mass
        each = remaining(seen, pulse, n-n_date)
        worst = np.flatnonzero(dw>0)[np.argmin(each[dw>0])]
        for remove, row in [('peak', first), ('min_push', worst), ('q4', np.flatnonzero(date<np.datetime64('2015-01-01')))]:
            dates_drop = np.atleast_1d(row)
            keep = ~np.isin(idx, dates_drop)
            cap = (keep & (h==0)).sum()
            new = remaining(seen[dates_drop].sum(0), pulse[dates_drop].sum(0), cap)
            positive = (y>0).copy()
            positive[t[~keep], i[~keep], h[~keep]] = False
            back = joint.weights(positive, v, 3 if label=='3' else 4)[t, i, h] * hit
            np.testing.assert_allclose(new, (back*(r-1)).sum()*cap/back.sum(), atol=1e-8, rtol=0)
            OUT['_drop'].append(dict(**common, remove=remove, start=date[dates_drop.min()], end=date[dates_drop.max()],
                N_left=cap, fixed=z[~np.isin(np.arange(len(z)), dates_drop)].sum(), rebalanced=new,
                single_flips=((each*z.sum()<=0)&(dw>0)).sum()))
        for label2, chosen in [('all', hit), ('known', hit & known)]:
            hot = chosen & active
            wt = np.bincount(idx[hot], p[hot])
            OUT['_active'].append(dict(**common, mask=label2, total=chosen.sum(), starting=(chosen & (q==0)).sum(),
                active=hot.sum(), starting_active=(hot & (q==0)).sum(), active_dates=(wt>0).sum(),
                active_pairs=len(np.unique(pair[hot])), ess_active_dates=ess(wt/wt.sum()),
                fraction_start=p[chosen & (q==0)].sum()/p[chosen].sum(),
                fraction_start_active=p[hot & (q==0)].sum()/p[hot].sum(),
                per_peak=(hot & (idx==first)).sum(), share_peak=wt[first]/wt.sum()))
        def slice_row(kind, group, mask):
            pos = mask & hit
            mass = p[pos].sum()
            if not mass:
                return
            fact_w = np.bincount(idx[pos], p[pos])
            OUT[kind].append(dict(**common, group=group, count=pos.sum(), share=mass,
                days=(fact_w>0).sum(), ess_date=ess(fact_w/mass), lag=(lag[pos]*p[pos]).sum()/mass,
                rel_share=(r[pos]*p[pos]).sum()/avg(r), push=(w[pos]*(r[pos]-1)).sum()))
        for j in range(len(parts)):
            slice_row('_quarter', f'{2014+(j+3)//4}Q{1+(j+3)%4}', q==j)
        for j, name in enumerate(NAMES):
            slice_row('_name', name, i==j)
        for j in range(22):
            slice_row('_lag', j+1, h==j)
        for lo, hi in [(0, 4), (4, 21), (21, 43), (43, 100)]:
            slice_row('_position', f'{lo+2}-{hi+1}', (order>lo+1) & (order<=hi+1))
        for j in range(5):
            which = np.argsort(-z)[j]
            slice_row('_peak', date[which], idx==which)


def forces(key, params):
    # No training data, forecast, loss, refit or Hessian reconstruction is needed here.
    from ..fundamental_2133 import joint
    beta, ridge, link = {}, {}, {}
    for code in (2134, 2136, 2140, 2142):
        b = beta[code] = params[f'{key}_{code}']
        assert b.shape == (22, 47)
        ridge[code] = b.copy()
        ridge[code][:, 11:45] *= 2
        g = link[code] = np.zeros_like(b)
        for h in range(1, 22):
            rho = np.ones(47)
            if code >= 2140:
                for age in range(1, 4):
                    rho[6+age] = (age+h+2)/(age+h+3)
                rho[10] = (h+2)/(h+1) * np.exp(-.2)
            step = (484 if code != 2134 else 0) * (b[h] - rho*b[h-1])
            g[h] += step
            g[h-1] -= step*rho
        other = joint.action(b, *joint.operator(47, (code-2134)//2))
        np.testing.assert_allclose(other, g+ridge[code], rtol=0, atol=1e-11)
        if code == 2140:
            assert np.max(abs(other[~np.isin(np.arange(1, 23), A)])) < 1e-8
    for src, dst in [(2134,2136), (2134,2142), (2140,2142)]:
        for hs in ((1,), (5,), (22,), A):
            ind = np.array(hs)-1
            delta = beta[dst][ind] - beta[src][ind]
            def slopes(data):
                return [-(delta*data[k][ind]).sum() * (3/22 if k == 2140 else 1) for k in (src,dst)]
            u, v = slopes(ridge)
            x, y = slopes(link)
            lo, hi = u+x, v+y
            tol = 1e-8*np.linalg.norm(delta) + 1e-10
            assert lo <= hi + 2*tol
            OUT['_forces'].append(dict(key=key, src=src, dst=dst, h='all3' if hs==A else hs[0],
                distance=np.linalg.norm(delta), from_ridge=u, from_link=x, to_ridge=v, to_link=y,
                slope_from=lo, slope_to=hi, sign='+' if lo>tol else '-' if hi < -tol else '?'))


def main():
    receipt = checked(OLD/'result/RECEIPT.json', RECEIPT)
    outputs = json.loads(receipt.read_text())['outputs']
    def old(name):
        return checked(OLD/'result'/name, outputs[name])
    code = json.loads(old('INTENT.json').read_text())['code']
    checked(OLD/'joint.py', code['joint.py'])
    seals = {}
    for name in ('DUE', 'SEAL'):
        p = f'../waves_1634/{name}.json'
        seals[name] = json.loads(checked(OLD/p, code[p]).read_text())
    lock = json.loads(old('LOCK.json').read_text())
    fit = json.loads(old('TRAIN.json').read_text())
    assert len(fit) == 18 and len(lock) == 396
    with np.load(old('parameters.npz'), allow_pickle=False) as params:
        for tag, year in (('full', 2016), ('T2019', 2018)):
            data = list(blocks(tag, year, seals, lock))
            keys = sorted(k for k in fit if k.startswith(tag+'_'))
            assert len(keys) == len(data)
            for n, key in enumerate(keys, 1):
                build(key, data[:n], fit[key])
                forces(key, params)
            print('PASS', tag, len(keys), 'cuts, checksum, masks, weights and penalty')
    for suffix, rows in OUT.items():
        file = HERE / ('weights'+suffix+'.csv')
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:f'{v:.10g}' if isinstance(v, (float, np.floating)) else v for k,v in row.items()})
        if not file.exists():
            with file.open('x') as stream:
                stream.write(text.getvalue())
        assert file.read_text() == text.getvalue(), file
        print(file.name, len(rows))


if __name__ == '__main__':
    assert __debug__
    main()
