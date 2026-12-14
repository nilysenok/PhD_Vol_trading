"""Registered secondary summaries only, from in-memory verified A publications.

D uses all ticker-dates for signs, exp>0 for activity. H rows already denote
active sessions. T entry observations use the date of the executed purchase.
All contributions are unscaled sums. P stays in the source publication.
"""
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

MONEY = 'gn gi b dv u fee net'.split()
PATH = 'net minutes bars lo hi lc hc one three six evening first'.split()
FACTORS = ['regime','vol','liq']
TIME = ['year','quarter','ym','month','part']
KEYS = dict(D='i t d',T='i t entry',F='i t signal',H='i t d h',J='i t',
            L='i j d',P='i j part field',R='t d')
END = '2021-12-30'


def require(ok,field):
    if not ok:
        raise ValueError('A slices: '+field)


def same(x,y):
    require(abs(x-y)<=2e-12,'reconciliation')


def available(values):
    xs = [float(x) for x in values if pd.notna(x)]
    require(all(math.isfinite(x) for x in xs),'nonfinite observation')
    return xs


def distribution(values):
    """[observed, mean, q10, q50, q90]. Group size N is stored separately."""
    xs = available(values)
    n = len(xs)
    if not n:
        return [0,None,None,None,None]
    total = math.fsum(xs)
    xs.sort()
    return [n,total/n]+[xs[(a*n-1)//10] for a in (1,5,9)]


def counts(values):
    return dict(sorted(Counter(str(x) for x in values).items()))


def summary(b):
    h = 'h' in b
    active = b if h else b.loc[b.exp>0]
    net = b.net.to_numpy(float)
    up,down = net[net>0],net[net<0]
    out = dict(n=len(b),active=len(active),dates=int(active.d.nunique()),
               pos=len(up),neg=len(down),zero=len(b)-len(up)-len(down),
               positive=math.fsum(up),negative=math.fsum(down))
    for k in MONEY+([] if h else ['exp','rf','xs']):
        out[k] = math.fsum(b[k])
    if not h:
        for k in ('buy','sell','present','carry'):
            out[k] = int(b[k].sum())
        out['wins_active'] = int((active.net>0).sum())
    same(out['positive']+out['negative'],out['net'])
    return out


def trades(b):
    gross = b.net+b.fee
    out = dict(n=len(b),gross=math.fsum(gross),net=math.fsum(b.net),fee=math.fsum(b.fee),
               xs=math.fsum(b['xs']),K=math.fsum(b.loc[b.w5==0,'net']),removed=int(b.w5.sum()),
               lost=int(((gross>0)&(b.net<=0)).sum()),open=int(b.exit.isna().sum()))
    out['stats'] = {k:distribution(b[k]) for k in PATH}
    for k in ('lo_at','hi_at'):
        marks = [s.split('/') for s in b[k].dropna()]
        out[k] = dict(bar=distribution(int(ix) for ix,_ in marks),
                      kind=counts(kind for _,kind in marks))
    return out


def signals(b):
    return dict(n=len(b),selected=int(b.selected.sum()),reason=counts(b.reason),
                status=counts(b.status),opportunity=counts(b.opportunity),
                censored=int((b.entry.notna()&b.exit.isna()).sum()),
                wait=distribution(b.wait),fill=distribution(b['fill']))


def slice_by(b,fields,fn):
    result = {'all':fn(b)}
    for field in fields:
        result[field] = {str(k):fn(group) for k,group in b.groupby(field,sort=True,dropna=False)}
        values = list(result[field].values())
        require(sum(x['n'] for x in values)==len(b),'partition')
        for metric in ('net','xs','fee','K'):
            if metric in result['all']:
                same(math.fsum(x[metric] for x in values),result['all'][metric])
    return result


def clock(b):
    b['ym'] = b.d.str[:7]
    b['month'] = b.d.str[5:7]
    b['year'] = b.d.str[:4]
    b['quarter'] = b.year+'-Q'+((b.month.astype(int)+2)//3).astype(str)
    b['part'] = np.where(b.year<'2019','R1','R2')


def attach(b,context):
    x = b.merge(context,on=['t','d'],how='left',sort=False,validate='many_to_one',indicator=True)
    require((x['_merge']=='both').all(),'missing R')
    clock(x)
    return x


def stage_labels(b):
    phase = np.select([(b.buy==1)&(b.sell==1),b.buy==1,b.sell==1,b.carry>0],
                      ['both','buy','sell','middle'],default='flat')
    require(not ((phase=='flat') & ((b.net!=0)|(b.exp!=0))).any(),'unattributed day')
    return phase


def by_ticker_period(b,k):
    return {f'{t}/{time}':math.fsum(g.net) for (t,time),g in b.groupby(['t',k],sort=True)}


def dd_report(d,j,calendar):
    result = {}
    in_dd = pd.Series(False,index=d.index)
    def length(a,z):
        n = calendar.searchsorted(z,side='right')-calendar.searchsorted(a,side='right')
        return [int((pd.Timestamp(z)-pd.Timestamp(a)).days),int(n)]
    for v in j.itertuples(index=False):
        dd = float(v.dd)
        info = dict(dd=dd,sync=float(v.sync),other=float(v.other),
                    fall=None,rebound=None,censored=None)
        if dd:
            require(v.peak in calendar and v.bottom in calendar and v.peak<v.bottom,'J dates')
            censored = bool(pd.isna(v.recovery))
            end = END if censored else v.recovery
            require(censored or (end in calendar and end>v.bottom),'recovery')
            info.update(fall=length(v.peak,v.bottom),rebound=length(v.bottom,end),censored=censored)
            idx = (d.t==v.t)&(d.d>v.peak)&(d.d<=v.bottom)
            in_dd |= idx
            same(math.fsum(d.loc[idx,'net']),dd)
        else:
            require(all(pd.isna(k) for k in (v.peak,v.bottom,v.recovery)),'zero drawdown')
        same(dd,v.sync+v.other)
        result[v.t] = info
    net = d.pivot(index='d',columns='t',values='net').sort_index(axis=1)
    require(net.notna().all().all() and set(net)==set(result) and len(result)==17,'ticker calendar')
    losses = (net.to_numpy()<0).astype(np.int64)
    return dict(tickers=list(net.columns),paths=result,
                hist=np.bincount(losses.sum(axis=1),minlength=18).tolist(),
                pairs=(losses.T@losses).tolist(),phase=slice_by(d.loc[in_dd],['stage'],summary))


def trade_table(t,f,context):
    filled = f.loc[f.status=='filled',['t','entry','route']]
    t = t.merge(filled,on=['t','entry'],how='outer',indicator=True,validate='one_to_one')
    require((t['_merge']=='both').all(),'entry linkage')
    t = t.drop(columns='_merge').sort_values(['entry','t']).reset_index(drop=True)
    t['width'] = t.width.astype(int)
    t['d'] = t.entry.astype('string').str[:10]
    t['clock'] = t.entry.astype('string').str[11:16]
    t['censor'] = np.where(t.exit.isna(),'open','closed')
    t['minutes'] = (pd.to_datetime(t.exit)-pd.to_datetime(t.entry)).dt.total_seconds()/60
    t['sign'] = np.select([t.net>0,t.net<0],['positive','negative'],default='zero')
    t['overnight'] = np.where(t.nights>=2,'2+',t.nights.astype(int).astype(str))
    return attach(t,context).sort_values(['d','t','entry'])


def book(d,t,f,h,j,context):
    d = attach(d,context).sort_values(['d','t'])
    require(len(d)==len(context),'D panel')
    d['stage'] = stage_labels(d)
    f = f.sort_values(['signal','t']).copy()
    f['year_route'] = f.signal.astype('string').str[:4]+'/'+f.route.astype('string')
    f['yr_reason_status'] = (f.year_route+'/'+f.reason.astype('string')+'/'
                             +f.status.astype('string')+'/'+f.opportunity.astype('string'))
    t = trade_table(t,f,context)
    for flag,field in [('buy','entry'),('sell','exit')]:
        dates = [(row.t,getattr(row,field)[:10]) for row in t.itertuples(index=False)
                 if pd.notna(getattr(row,field))]
        days = list(d.loc[d[flag]==1,['t','d']].itertuples(index=False,name=None))
        require(sorted(days)==sorted(dates),'stage linkage')
    h = h.sort_values(['d','t','h']).copy()
    h['h'] = h.h.astype(int)
    h['part'] = np.where(h.d<'2019','R1','R2')
    h['part_h'] = h.part+'/'+h.h.astype(int).astype(str)
    day = slice_by(d,['t','stage']+TIME+FACTORS,summary)
    for info in day['t'].values():
        info['day_fraction'] = info['wins_active']/info['active'] if info['active'] else None
    day['net_t_quarter'] = by_ticker_period(d,'quarter')
    day['net_t_year'] = by_ticker_period(d,'year')
    hours = slice_by(h,['part','h','part_h'],summary)
    order = slice_by(f,['year_route','yr_reason_status'],signals)
    trade = slice_by(t,['route','clock','t','overnight','censor','sign','width']+TIME+FACTORS,trades)
    for k in MONEY:
        same(day['all'][k],hours['all'][k])
    for k in ('net','xs','fee'):
        same(day['all'][k],trade['all'][k])
    require(day['all']['buy']==len(t) and day['all']['sell']==int(t.exit.notna().sum()),'transitions')
    return dict(D=day,H=hours,F=order,T=trade,J=dd_report(d,j,pd.Index(sorted(d.d.unique()))))


def reduce(tables):
    """Pure reduction. The caller verifies A manifests before supplying the tables."""
    require(set(tables)==set(KEYS),'inventory')
    for key,fields in KEYS.items():
        b = tables[key]
        cols = fields.split()
        require(not b.duplicated(cols).any() and not b[cols].isna().any().any(),'keys '+key)
        require(pd.MultiIndex.from_frame(b[cols]).is_monotonic_increasing,'order '+key)
        if 'd' in cols:
            require(b.d.between('2015-01-01',END).all(),'period')
    context = tables['R'].copy()
    for k in FACTORS:
        require(context[k].dropna().isin([-1,0,1]).all(),'sign')
        context[k] = context[k].astype('Int64').astype('string').fillna('NA')
    ids = set(range(12))
    require(set(tables['D'].i)==set(tables['J'].i)==ids,'books')
    require(all(set(tables[key].i)<=ids for key in 'TFH'),'unknown ID')
    output = {}
    for i in sorted(ids):
        selected = [tables[k].loc[tables[k].i==i] for k in 'DTFHJ']
        output[str(i)] = book(*selected,context)
    overlap = Counter()
    for row in tables['L'].itertuples(index=False):
        require(row.overlap==1 and 0<=row.i<row.j<12,'L')
        for part in ('R','R1' if row.d<'2019' else 'R2'):
            overlap[row.i,row.j,part] += 1
    fields = ['gn','gi','b','dv','fee','net','xs','common','overlap']
    require(set(tables['P'].field)==set(fields) and len(tables['P'])==66*3*len(fields),'P inventory')
    observed = set()
    for row in tables['P'].itertuples(index=False):
        if row.field=='overlap':
            key = row.i,row.j,row.part
            require(row.n==overlap[key],'overlap count')
            observed.add(key)
    require(observed=={(i,j,k) for i in ids for j in ids if j>i for k in ('R','R1','R2')},'P pairs')
    return output


def save(path,result):
    """Publish to a new .json or .json.gz file, return SHA256 and length for the caller's journal."""
    path = Path(path)
    require(path.name.endswith(('.json','.json.gz')),'extension')
    payload = json.dumps(result,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    if path.suffix=='.gz':
        payload = gzip.compress(payload,compresslevel=5,mtime=0)
    if shutil.disk_usage(path.parent).free<len(payload)+65536:
        raise OSError('reserve space for ERROR')
    with path.open('xb') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    digest = hashlib.sha256(payload).hexdigest()
    require(path.stat().st_size==len(payload) and hashlib.sha256(path.read_bytes()).hexdigest()==digest,'saved SHA')
    return {'sha256':digest,'bytes':len(payload)}
