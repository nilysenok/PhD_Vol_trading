"""R18+A common training keys, no input reader and no implicit data access."""
from math import isfinite
from model import fit
from composition import NAMES


def quarter(s):return s[:4]+'Q'+str((int(s[5:7])-1)//3+1)

def blocks(year):
    if year not in (2016,2018):raise ValueError('early branches only')
    out=[]
    for y in range(2015,year):
        for k in range(1,5):
            c=f'{y}-{1+3*(k-1):02d}-01';stop=f'{y+1}-01-01'if k==4 else f'{y}-{1+3*k:02d}-01'
            out.append((f'{y}Q{k}',c,stop))
    return out+[(str(year),f'{year}-01-01',f'{year+1}-01-01')]


def history(rows,cut,ticker,branch):
    selected=[];keys=set()
    for r in rows:
        if r['branch']!=branch or r['ticker']!=ticker:continue
        # First restrict to actual past; no validation of unseen future J/readiness.
        if r['s']>=cut or r['tp']>=cut:continue
        if r['s']<'2015-01-01'or not r['real']or not r['ready_T']:continue
        if quarter(r['s'])!=quarter(r['tp']):continue
        if ticker=='IRAO'and r['tp']=='2015-01-20':continue
        if not isfinite(float(r['Y']))or r['Y']<0:continue
        if r['s']in keys:raise ValueError('duplicate archived query')
        keys.add(r['s'])
        if 'z'not in r or not isfinite(float(r['z'])):raise ValueError('STOP_INPUT missing historical z')
        selected.append(r)
    return sorted(selected,key=lambda r:r['s'])


def fit_history(rows,cut,ticker,branch):return fit(history(rows,cut,ticker,branch))

def structural(row):
    a=row['answer']
    return bool(a['ready_meta']and a['ready_T']and a['varz']>0 and row['B']!=row['XP'])

def support_query(rows,models):
    fit_all=all(models[n].ready for n in NAMES)
    uh={r['ticker']for r in rows if structural(r)and r['answer']['eta']!=0 and r['answer']['z']!=r['answer']['z_next']}
    qh=sum(structural(r)for r in rows)
    return dict(fit_all=fit_all,Qh=qh,Uh_names=sorted(uh),Uh_rows=sum(structural(r)and r['answer']['eta']!=0 and r['answer']['z']!=r['answer']['z_next']for r in rows))

def prepare_barrier(statuses):
    reasons=[]
    for branch,y,need in [('E2016',2016,3),('E2018',2018,9)]:
        group=[r for r in statuses if r['branch']==branch]
        if len(group)!=(5 if y==2016 else 13):raise ValueError('all18 prerequisite')
        inner=[r for r in group if r['block']!=str(y)]
        outer=next(r for r in group if r['block']==str(y))
        supported=sum(r['fit_all']and r['Uh_rows']>0 for r in inner)
        if supported<need:reasons.append(branch+':inner_joint_support')
        if not outer['fit_all']or len(outer['Uh_names'])<9:reasons.append(branch+':outer_joint_support')
    return dict(admitted=not reasons,status='PREPARE_PASS'if not reasons else'PREPARE_UNAVAILABLE',reasons=reasons,loss_attempts=0)
