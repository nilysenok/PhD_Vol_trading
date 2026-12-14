"""A522. Reconcile all ten-minute close transitions with the published daily RV."""
from hashlib import sha256
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug111_113 import DIR,XG
from .state66 import source
from .round_report import ROOT,save

ENDS = ['2016-12-31','2018-12-31','2019-12-31','2025-12-31','2026-02-03']
OUT = ROOT/'g006/parts/a522'


def digest(x):
    return sha256(pd.util.hash_pandas_object(x,index=False).to_numpy().tobytes()).hexdigest()


def read(t,end):
    path = DIR/f'{t}.parquet'
    if not path.resolve().is_relative_to(XG.resolve()) or end not in ENDS:
        raise ValueError('scope')
    return pd.read_parquet(path,columns=['timestamp','open','close'],
        filters=[('timestamp','>=',pd.Timestamp('2014-01-01')),
                 ('timestamp','<',pd.Timestamp(end)+pd.Timedelta(days=1))])


def decompose(bars):
    t = bars.timestamp
    if t.empty or t.hasnans or not t.is_monotonic_increasing or t.duplicated().any():
        raise ValueError('invalid order')
    prices = bars[['open','close']].to_numpy()
    if not (np.isfinite(prices)&(prices>0)).all():
        raise ValueError('invalid price')
    prev = bars.close.shift()
    sq = np.log(bars.close/prev)**2
    day = t.dt.normalize()
    first = day.ne(day.shift())
    j = (t-day).dt.total_seconds()
    am = (j>=36000)&(j<43200)
    mid = (j>=43200)&(j<57600)
    pm = (j>=57600)&(j<=67800)
    d = pd.DataFrame({'total':sq,'intra':sq.where(~first,0.),'boundary':sq.where(first,0.),
        'am':sq.where(am,0.),'mid':sq.where(mid,0.),'pm':sq.where(pm,0.),
        'outside':sq.where(~(am|mid|pm),0.)}).iloc[1:].groupby(day.iloc[1:]).sum()
    begin = bars[first].copy()
    begin['g'] = np.log(begin.open/prev[first])
    begin['a'] = np.log(begin.close/begin.open)
    begin.index = day[first]
    return d.join(begin[['g','a']]).rename_axis('date')


def different(u,v):
    return ~np.isclose(u,v,atol=1.e-14,rtol=1.e-10)


def compare(raw,d):
    left,right = raw.index.difference(d.index),d.index.difference(raw.index)
    m = raw.join(d,how='inner')
    errors = pd.DataFrame({'err_rv':different(m.total,m.rv),'err_am':different(m.am,m.rv_morning),
        'err_mid':different(m.mid,m.rv_midday),'err_pm':different(m.pm,m.rv_evening)},index=m.index)
    detail = errors.loc[errors.any(axis=1)].copy()
    detail['issue'] = 'mismatch'
    for label,idx in [('absent',left),('extra',right)]:
        detail = pd.concat([detail,pd.DataFrame(dict(issue=label),index=idx)],axis=0)
    a = m[m.g.notna()]
    base = a.g**2+a.a**2
    stats = dict(n=len(raw),absent=len(left),extra=len(right),**errors.sum().to_dict(),
        err_day=different(m.intra,m.rv).sum(),err_three=different(m.am+m.mid+m.pm,m.rv).sum(),
        outside=m.outside.gt(1e-14).sum(),cross=different(base+2*a.g*a.a,a.boundary).sum(),
        no_cross=different(base,a.boundary).sum(),max_abs=(m.total-m.rv).abs().max(),
        first_gap=int(raw.index[0] in left or errors.err_rv.get(raw.index[0],False)))
    return stats,detail.rename_axis('date').reset_index()


def references(key):
    d = ROOT/'proverka'
    return pd.concat([pd.read_csv(d/f'early_519/{key}.csv'),pd.read_csv(d/f'{key}_519.csv')])


def audit(check):
    prior = references('INPUTS').set_index('end')
    history = references('SOURCES').set_index(['end','ticker'])
    rows,manifest,issues = [],[],[]
    for end in ENDS:
        raw = source(end).query("date >= '2014-01-01'")
        rv = digest(raw[['ticker','date','rv']])
        if prior.loc[end,'sha256']!=rv:
            raise ValueError('RV digest')
        for t,g in raw.groupby('ticker'):
            bars = read(t,end)
            earlier = history.loc[end,t]
            if len(bars)!=earlier.rows or bars.timestamp.max()!=pd.Timestamp(earlier['last']):
                raise ValueError('different bar coverage')
            manifest.append(dict(end=end,ticker=t,rv_sha=rv,rows=len(bars),sha256=digest(bars)))
            try:
                d = decompose(bars)
            except ValueError as exc:
                raise ValueError((end,t,str(exc))) from exc
            r,detail = compare(g.set_index('date'),d)
            rows.append(dict(end=end,ticker=t,**r))
            if len(detail):
                issues.append(detail.assign(end=end,ticker=t))
    out = pd.DataFrame(rows)
    print(out.groupby('end').sum(numeric_only=True).to_string())
    OUT.mkdir(exist_ok=True,parents=True)
    for name,table in [('summary',out),('sources',pd.DataFrame(manifest)),
                       ('issues',pd.concat(issues) if issues else pd.DataFrame(columns=['end','ticker','date','issue']))]:
        save(OUT/f'{name}.csv',table.to_csv(index=False),check)


if __name__=='__main__':
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_parts522.py'],check=True)
    audit('--check' in sys.argv)
