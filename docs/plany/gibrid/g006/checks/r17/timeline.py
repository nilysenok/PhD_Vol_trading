"""Pure timeline gates: no filesystem, no historical loader."""
from datetime import date
from model import fit,issue

NAMES=tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
BREAK='2015-01-20'

def quarter(s):return s[:4]+'Q'+str((int(s[5:7])-1)//3+1)

def blocks(year):
    if year not in (2016,2018):raise ValueError('only early branches')
    out=[]
    for y in range(2015,year):
        for q in range(1,5):
            c=f'{y}-{1+3*(q-1):02d}-01'
            stop=f'{y+1}-01-01'if q==4 else f'{y}-{1+3*q:02d}-01'
            out.append((f'{y}Q{q}',c,stop))
    return out+[(str(year),f'{year}-01-01',f'{year+1}-01-01')]

def training(history,cut,ticker,branch):
    rows=[];seen=set()
    for r in history:
        if r['branch']!=branch or r['ticker']!=ticker:continue
        key=r['s']
        if key in seen:raise ValueError('duplicate archived query version')
        seen.add(key)
        if r['s']>=cut or r['tp']>=cut:continue
        if r['s']<'2015-01-01'or not r['real']or not r['ready_T']:continue
        if quarter(r['s'])!=quarter(r['tp']):continue
        if ticker=='IRAO'and r['tp']==BREAK:continue
        if r['Y']<0 or min(r[k]for k in ('B','XP','T'))<=0:raise ValueError('invalid mature archived row')
        rows.append(r)
    return sorted(rows,key=lambda r:r['s'])

def evaluate_mask(r,c,stop):
    return bool(r['real']and c<=r['s']<stop and c<=r['tp']<stop and r['Y']>0)

def structural(row,result):
    return bool(result['ready_meta']and row['ready_T']and result['varb']>0 and row['B']!=row['XP'])

def query_fit(history,queries,cut,branch):
    models={n:fit(training(history,cut,n,branch))for n in NAMES}
    output=[];seen=set()
    for q in queries:
        key=q['ticker'],q['s']
        if key in seen:raise ValueError('duplicate query')
        seen.add(key)
        if q['s']<cut:raise ValueError('query predates parameter cut')
        f=models[q['ticker']];output.append(dict(**q,answer=issue(f,{k:v for k,v in q.items()if k in ('B','XP','T','ready_T','s','ticker')})))
    return models,output

def admit(models):return all(f.ready for f in models.values())

def target(days,values,s,h=22):
    if len(days)!=len(values)or sorted(set(days))!=list(days):raise ValueError('invalid personal axis')
    if s not in days:return None
    j=days.index(s)+h
    return (days[j],values[j])if j<len(days)else None
