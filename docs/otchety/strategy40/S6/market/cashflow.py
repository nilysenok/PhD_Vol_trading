"""Saved path reductions using the independent MARKET A and COUNTER B implementations."""
import gc
import math
import pandas as pd

from envelope import SYMBOLS,require

PATHS = ('REF118','BASE','LEFT','RIGHT','OLD','DAY','T')
COST = 'i period net gross rf u fee xs limit'.split()
S = 'i p n removed open open_removed top k positive share'.split()


def first(i,tables,flow):
    from revision_market_author_book import bind,panel,trades,iso
    from revision_market_author import drawdown,context
    from revision_counter_author import concentration,commissions
    _,frames,rate = bind(tables)
    d,h = panel(i,frames,rate,tables['dni'])
    entries = [(r.i,iso(r.entry),iso(r.exit),r.own) for r in flow.itertuples() if r.own=='filled']
    f = pd.DataFrame(entries,columns=['t','entry','exit','status'])
    if tables['trades'].empty:
        tables['trades'] = tables['trades'].astype({'vhod':'datetime64[ns]','vyhod':'datetime64[ns]'})
    t = trades(i,tables,frames,d,f)
    u,s = concentration(i,t)
    result = dict(D=d,H=h,T=t,U=u,S=s,C=commissions(i,d),J=drawdown(i,d))
    if i==0:
        result['R'] = context(frames)
    return result


def second(i,tables,flow):
    from revision_market_check_core import daily
    from revision_market_check_labels import labels,drawdowns
    from revision_market_check_paths import campaigns
    frames = {k:v.reset_index(drop=True) for k,v in tables['positions'].groupby('ticker')}
    require(sorted(frames)==SYMBOLS,'basket')
    calendar = list(tables['source_calendar'].date)
    d,h,bars = daily(i,tables,frames,calendar)
    t = campaigns(i,tables,frames,bars,d)
    del bars
    need = {(r.t,pd.Timestamp(r.entry)) for r in t.itertuples()}
    require(need=={(r.i,r.entry) for r in flow.itertuples() if r.own=='filled'},'entry link')
    u,s = ranked(i,t)
    result = dict(D=d,H=h,T=t,U=u,S=s,C=costs(i,d),J=drawdowns(d))
    if i==0:
        result['R'] = labels(frames,calendar)
    return result


def ranked(i,t):
    from revision_counter_check_rank import U
    ordered = t.sort_values(['net','entry','t'],ascending=[False,True,True],kind='stable')
    n = len(ordered)
    u = ordered[['i','t','entry']].copy()
    u['rank'] = range(1,n+1)
    records = []
    for p,w in ((1,.01),(5,.05),(10,.10)):
        m = min(n,max(1,round(n*w)))
        u['top'+str(p)] = (u['rank']<=m).astype('int64')
        a = ordered.iloc[:m]
        if p==5:
            require((u.top5==ordered.w5).all(),'wrong W5')
        mass = math.fsum(ordered.loc[ordered.net>0,'net'])
        top = math.fsum(a.net)
        records.append([i,p,n,m,int(ordered.exit.isna().sum()),int(a.exit.isna().sum()),top,
                        math.fsum(ordered.net.iloc[m:]),mass,top/mass if mass>0 else None])
    return u[U],pd.DataFrame(records,columns=S)


def costs(i,d):
    items = []
    d = d.sort_values(['d','t'])
    for period in ['R']+list(map(str,range(2015,2022))):
        x = d if period=='R' else d[d.d.str[:4]==period]
        sums = {field:math.fsum(x[field]) for field in ('net','rf','u','fee','xs')}
        gross = sums['net']+sums['fee']
        q = sums['u']
        limit = (sums['xs']+sums['fee'])/q if q else None
        require(not q or abs((limit-.0005)*q-sums['xs'])<=2e-12,'fee identity')
        items.append(dict(i=i,period=period,**sums,gross=gross,limit=limit))
    return pd.DataFrame(items,columns=COST)


def reduce(role,inputs,flow,progress):
    need = sorted(PATHS)
    require(set(flow.p)<=set(need) and role in ('author','independent'),'policy IDs')
    panels = {}
    operation = first if role=='author' else second
    for i,name in enumerate(PATHS):
        progress('BEGIN',name=name)
        tables = inputs(name)
        part = flow.loc[flow.p==name]
        rows = operation(i,tables,part)
        for k,f in rows.items():
            panels.setdefault(k,[]).append(f)
        del tables
        gc.collect()
        progress('DONE',name=name)
    result = {k:pd.concat(v,ignore_index=True) for k,v in panels.items()}
    for key in ('D','J','R','H','T'):
        from revision_market_check02 import publishable
        result[key] = publishable(key,result[key])
    for key in ('U','S','C'):
        from revision_counter_check import publication
        result[key] = publication(key,result[key])
    return result
