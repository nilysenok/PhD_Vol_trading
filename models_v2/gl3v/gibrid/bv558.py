"""A558. Same-day return pairs on the entire observed session."""
import sys
import subprocess
import pandas as pd
import numpy as np
from .parts522 import ENDS, OUT as PRIOR, read, digest, XG
from .krug39_41_core import PRICE
from .round_report import save

OUT = PRIOR.parent / 'a558'
KEY = ['ticker','date']


def matrix(end):
    if end not in ENDS or not PRICE.resolve().is_relative_to(XG.resolve()):
        raise ValueError('scope')
    import pyarrow.parquet as pq
    available = pq.read_schema(PRICE).names
    fields = KEY+['rv','jump']+(['bv'] if 'bv' in available else [])
    panel = pd.read_parquet(PRICE,columns=fields,filters=[('date','>=',pd.Timestamp('2014-01-01')),
                                                      ('date','<=',pd.Timestamp(end))])
    if (panel.empty or panel.isna().any().any() or panel.duplicated(KEY).any()
            or panel.ticker.nunique()!=17 or panel.date.max()>pd.Timestamp(end)
            or not panel.date.dt.normalize().equals(panel.date)
            or not np.isfinite(panel[fields[2:]]).all().all()
            or panel[fields[2:]].lt(0).any().any() or panel.jump.gt(panel.rv).any()):
        raise ValueError('matrix schema, values or coverage')
    return panel.sort_values(KEY).reset_index(drop=True)


def rebuild(bars):
    t = bars.timestamp
    if (len(t)<2 or t.isna().any() or not t.is_monotonic_increasing or t.duplicated().any()
            or not np.isfinite(bars.close).all() or bars.close.le(0).any()):
        raise ValueError('invalid bars')
    day = t.dt.normalize().rename('date')
    r = np.log(bars.close/bars.close.shift()).iloc[1:]
    d = day.iloc[1:]
    rv = r.pow(2).groupby(d).sum()
    terms = (r*r.shift()).abs().where(d.eq(d.shift()),0.)
    bv = terms.groupby(d).sum()*(np.pi/2)
    jump = (rv-bv).clip(lower=0.)
    return pd.DataFrame(dict(rv=rv,jump=jump,bv=bv,c=rv-jump))


def compare(raw,own):
    if not raw.index.equals(own.index):
        raise ValueError(('keys',raw.index.symmetric_difference(own.index)))
    if not np.isfinite(own).all().all() or own.lt(0.).any().any():
        raise ValueError('derived data')
    measures = {'n':len(raw),'zeros':int(raw.rv.eq(0.).sum()),
                'has_bv':int('bv' in raw),'first':str(raw.index[0].date()),'last':str(raw.index[-1].date())}
    issues = pd.DataFrame(index=raw.index)
    for k in ('rv','jump','bv'):
        if k not in raw:
            continue
        measures['max_'+k] = (own[k]-raw[k]).abs().max()
        issues[k] = ~np.isclose(own[k],raw[k],rtol=1.e-10,atol=1.e-14)
        issues[k+'_zero'] = own[k].eq(0.)!=raw[k].eq(0.)
    issues['identity'] = ~np.isclose(own.c+own.jump,own.rv,rtol=1.e-10,atol=1.e-14)
    issues['zero_parts'] = raw.rv.eq(0.) & (own.c.ne(0.) | own.jump.ne(0.))
    issues['indicator'] = own.jump.gt(0.)!=raw.jump.gt(0.)
    measures.update({'fail_'+k:int(v) for k,v in issues.sum().items()})
    return measures,issues[issues.any(axis=1)]


def audit(check):
    prior = pd.read_csv(PRIOR/'sources.csv').set_index(['end','ticker'],verify_integrity=True)
    records,errors,manifest,history = [],[],[],{}
    for end in ENDS:
        x = matrix(end)
        sha = digest(x[KEY+['rv']])
        for ticker,group in x.groupby('ticker'):
            ref = prior.loc[(end,ticker)]
            if sha!=ref.rv_sha:
                raise ValueError('matrix digest')
            bars = read(ticker,end)
            bar_sha = digest(bars)
            if (bar_sha!=ref.sha256 or len(bars)!=ref.rows
                    or bars.timestamp.max().normalize()>pd.Timestamp(end)):
                raise ValueError('bars digest or boundary')
            result = rebuild(bars)
            raw = group.drop(columns='ticker').set_index('date')
            counts,issue = compare(raw,result)
            for tag,frame in [('input',raw),('output',result)]:
                if (ticker,tag) in history:
                    before = history[ticker,tag]
                    pd.testing.assert_frame_equal(before,frame.loc[:before.index[-1]],check_exact=True)
                history[ticker,tag] = frame
            records.append(dict(end=end,ticker=ticker,**counts))
            if len(issue):
                errors.append(issue.reset_index().assign(end=end,ticker=ticker))
            manifest.append(dict(end=end,ticker=ticker,rv_sha=sha,rows=len(bars),sha256=bar_sha,
                                 source_sha=digest(group),derived_sha=digest(result.reset_index())))
    if len(records)!=85:
        raise ValueError('coverage')
    table = pd.DataFrame(records)
    bad = pd.concat(errors) if errors else pd.DataFrame(columns=['end','ticker','date','issue'])
    for name,value in [('summary',table),('sources',pd.DataFrame(manifest)),('issues',bad)]:
        save(OUT/f'{name}.csv',value.to_csv(index=False),check)
    print(table.groupby('end').n.sum())
    print(table.filter(regex='^max_').max(),len(bad),'issues')
    if len(bad):
        raise ValueError('A558: reject')


if __name__=='__main__':
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_bv558.py'],check=True)
    audit('--check' in sys.argv)
