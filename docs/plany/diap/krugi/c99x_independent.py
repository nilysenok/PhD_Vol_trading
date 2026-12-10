"""Independent C99x transformations and daily book; shared base signal engine."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'scripts/diap'))
import c_dannye as D
import c_dvizhok as E
import c_pokazateli as P


def transform(p, dates, season, delay):
    q = p.copy()
    held = False
    remove = False
    for i, value in enumerate(p):
        if value == 0:
            held, remove = False, False
        elif not held:
            held = True
            md = dates.iloc[i].strftime('%m-%d')
            remove = season and '05-15' <= md <= '08-15'
        if remove:
            q[i] = 0
    if delay:
        q = pd.Series(q).shift(1, fill_value=0).to_numpy()
    return q


def book(b, p, fee):
    previous = pd.Series(p).shift(1, fill_value=0).to_numpy()
    lastclose = b.close.shift(1).to_numpy()
    pnl = np.zeros(len(p))
    held = previous != 0
    pnl[held] = previous[held] * np.log(b.open.to_numpy()[held] / lastclose[held])
    active = p != 0
    pnl[active] += p[active] * np.log(b.close.to_numpy()[active] / b.open.to_numpy()[active])
    if 'div' in b:
        pnl += previous * np.where(previous > 0, .87, 1) * b['div'].to_numpy()
    turnover = np.abs(p - previous)
    f = pd.DataFrame({'den': b.den.to_numpy(), 'net': pnl - fee * turnover,
                      'abs': abs(p), 'prev': abs(previous), 'vhody': ((p != 0) & (previous == 0)).astype(int),
                      'oborot': turnover, 'komissiya': fee * turnover})
    g = f.groupby('den', sort=True)
    result = g[['net', 'vhody', 'oborot', 'komissiya']].sum()
    result['eksp'] = np.maximum(g['abs'].mean(), g['prev'].first())
    return result.reset_index()


def synthetic():
    dates = pd.Series(pd.to_datetime(['2020-05-14','2020-05-15','2020-05-16','2020-08-15','2020-08-16']))
    assert np.array_equal(transform(np.array([1.,1,0,1,1]), dates, True, False), [1,1,0,0,0])
    assert np.array_equal(transform(np.array([0.,1,0,1,0]), dates, True, True), [0,0,0,0,0])
    b = pd.DataFrame({'den': pd.to_datetime(['2020-01-01']*3), 'open':[100.,100,110], 'close':[100.,110,110], 'div':[0.,0, .01]})
    x = book(b, np.array([0.,1,0]), .001)
    assert abs(x.net.iloc[0] - (np.log(1.1) + .0087 - .002)) < 1e-12


def main():
    synthetic()
    market = D.zagruzit('razrabotka', 'M10', kesh=False)
    latest = max(b.vremya.max() for b in market['bary'].values())
    assert latest < pd.Timestamp('2021-12-31')
    card = json.loads((ROOT/'docs/plany/diap/kartochki/C14_varianty.json').read_text())
    op5 = next(x['opisanie'] for x in card['varianty'] if x['nomer'] == 1401)
    with (ROOT/'docs/plany/diap/cel/reestr.csv').open() as f:
        op6 = json.loads(next(r['opisanie'] for r in csv.DictReader(f) if r['nomer']=='355'))
    op6['razmer'] = 1.
    window = (pd.Timestamp('2015-04-02'), D.GRANICA_RAZRABOTKI)
    own = {}
    for strategy, op in [('S5',op5),('S6',op6)]:
        positions = E.poschitat(market, op, s_poziciyami=True)['pozicii']
        own[strategy] = {}
        for name, season, delay in [('control',False,False),('H1',True,False),('H2',False,True),('H3',True,True)]:
            tables = []
            for ticker, b in market['bary'].items():
                p = positions.loc[positions.ticker == ticker,'poz'].to_numpy()
                p = transform(p,b.vremya,season,delay)
                table = book(b,p,.0005 if name=='control' else .001)
                table['ticker'] = ticker
                tables.append(table)
            days = pd.concat(tables, ignore_index=True)
            metrics = P.pokazateli(days,market['stavka'],window,market['bumagi'])
            own[strategy][name] = {k:float(metrics[k]) for k in P.KLYUCHI}
            rp = P.ryad_portfelya(days,market['stavka'],window,market['bumagi'])
            own[strategy][name]['years'] = {str(y):P.srez_goda(rp,max(window[0],pd.Timestamp(f'{y}-01-01')),min(window[1],pd.Timestamp(f'{y}-12-31')))['sharpe_ew'] for y in range(2015,2022)}
            print(strategy,name,own[strategy][name],flush=True)
    # Author output is read only after own calculation completes.
    authorpath = ROOT/'docs/plany/diap/krugi/c99x_result.json'
    author = json.loads(authorpath.read_text())['measurements']
    maximum = 0.
    for s in own:
        for n in own[s]:
            for k,v in own[s][n].items():
                pairs = [(v,author[s][n][k])] if k!='years' else [(v[y],author[s][n][k][y]) for y in v]
                for a,b in pairs:
                    maximum = max(maximum,abs(a-b))
                    assert np.isclose(a,b,rtol=0,atol=1e-10,equal_nan=True),(s,n,k,a,b)
    print('PASS independent daily book, synthetic, max_date',latest,'max metric delta',maximum)


if __name__ == '__main__':
    main()
