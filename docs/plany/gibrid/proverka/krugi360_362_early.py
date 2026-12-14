"""Independent training-only jump-state mixture, K363–365. No evaluation reads."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import json
import subprocess
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked345early',Path(__file__).with_name('krugi345_347_early.py'))
early=importlib.util.module_from_spec(spec);spec.loader.exec_module(early)
ROOT=early.ROOT;CHOICE=ROOT/'early_360/CHOICE.json';CARD=ROOT/'kartochki/K363_365_krugi360_362.md'


def history_states(raw,n):
    p=raw.loc[raw.date.ge('2014-01-01')].copy()
    valid=np.isfinite(p.rv)&p.rv.gt(0)&np.isfinite(p.jump)&p.jump.ge(0)&p.jump.le(p.rv)
    if n==362:valid &= np.isfinite(p.rsv_neg)
    p=p.loc[valid].copy()
    if n==360:p['g']=np.where(p.jump.eq(0),0,np.where(p.jump.lt(p.rv/2),1,2))
    elif n==362:p['g']=2*p.jump.gt(0).astype(int)+p.rsv_neg.gt(p.rv/2).astype(int)
    elif n==361:
        p['large']=p.jump.ge(p.rv/2)
        q=p.groupby('date').agg(count=('ticker','nunique'),large=('large','sum'))
        q=q.loc[q['count'].eq(17)].copy();q['g']=np.select([q.large.eq(0),q.large.eq(1),q.large.le(5)],[0,1,2],default=3)
        return q[['g']].reset_index().sort_values('date')
    else:raise ValueError(n)
    return p[['ticker','date','g']].sort_values(['ticker','date']).reset_index(drop=True)


def attach(query,history,n):
    g=np.full(len(query),-1,dtype=int);source=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
    for ticker,ix in query.groupby('ticker',sort=False).indices.items():
        p=history if n==361 else history.loc[history.ticker.eq(ticker)]
        p=p.sort_values('date')
        pos=np.searchsorted(p.date.to_numpy(),query.iloc[ix].date.to_numpy(),side='left')-1
        valid=pos>=0;rows=ix[valid];at=pos[valid]
        if len(rows):
            source[rows]=p.date.to_numpy()[at];g[rows]=p.g.to_numpy()[at]
    valid=~pd.isna(source);age=np.zeros(len(query));age[valid]=(query.date.to_numpy()[valid]-source[valid])/np.timedelta64(1,'D')
    g[age>7]=-1
    assert (source[valid]<query.date.to_numpy()[valid]).all()
    return g,source


@lru_cache(None)
def panel(end,h,n):
    assert end in ('2016-12-31','2018-12-31')
    raw=early.states.source(end);p=early.states.training(end,h).copy();p=p.loc[p.date.ge('2014-01-01')].reset_index(drop=True)
    target=raw[['ticker','date','rv','jump']].rename(columns={'date':'tp','jump':'target_jump','rv':'target_rv'})
    p=p.merge(target,on=['ticker','tp'],how='left',validate='one_to_one')
    np.testing.assert_array_equal(p.y,p.target_rv)
    p=p.loc[np.isfinite(p.target_jump)&p.target_jump.ge(0)&p.target_jump.le(p.y)].reset_index(drop=True)
    p['g'],p['source_date']=attach(p,history_states(raw,n),n)
    assert p.tp.le(end).all() and p.date.le(end).all()
    return p


def average(frame,prior,strength):
    count=len(frame);positive=frame.J.gt(0);count_s=int(positive.sum())
    return np.array([(frame.C.sum()+strength*prior[0])/(count+strength),
                     (positive.sum()+strength*prior[1])/(count+strength),
                     (frame.loc[positive,'J'].sum()+strength*prior[2])/(count_s+strength)])


def train(frame,n):
    p=frame.copy();R=np.minimum(p.y/p.B,8.);p['J']=R*p.target_jump/p.y;p['C']=R-p.J
    positive=p.J.gt(0);prior=np.array([p.C.mean(),positive.mean(),p.loc[positive,'J'].mean() if positive.any() else 0.])
    group={g:average(p.loc[p.g.eq(g)],prior,17.) for g in range(3 if n==360 else 4)}
    papers={ticker:average(block,prior,22.) for ticker,block in p.groupby('ticker',sort=True)}
    rows=[]
    for ticker,base in papers.items():
        block=p.loc[p.ticker.eq(ticker)]
        for g in range(-1,3 if n==360 else 4):
            conditional=base if g==-1 else average(block.loc[block.g.eq(g)],group[g],22.)
            rows.append(dict(ticker=ticker,g=g,C0=float(base[0]),P0=float(base[1]),S0=float(base[2]),C1=float(conditional[0]),P1=float(conditional[1]),S1=float(conditional[2])))
    return dict(prior=prior.tolist(),groups={str(k):v.tolist() for k,v in group.items()},table=rows)


def totals(query,model):
    table=pd.DataFrame(model['table']).set_index(['ticker','g'])
    result=table.reindex(pd.MultiIndex.from_frame(query[['ticker','g']])).reset_index()
    assert np.isfinite(result[['C0','P0','S0','C1','P1','S1']]).all().all()
    q=result
    T=np.column_stack([q.C0+q.P0*q.S0,q.C1+q.P0*q.S0,q.C1+q.P1*q.S0,q.C1+q.P1*q.S1])
    assert np.isfinite(T).all() and (T>0).all()
    return T


def compute():
    records=[]
    for period,year in [('full',2016),('T2019',2018)]:
        for h in (1,5,22):
            for n in (360,361,362):
                p=panel(f'{year}-12-31',h,n);tr,va=early.split(p,year);model=train(tr,n);T=totals(va,model)
                base=early.m17(va,va.B.to_numpy()*T[:,0]);aug=early.m17(va,va.B.to_numpy()*T[:,3])
                row=dict(period=period,h=h,round=n,active=aug<base,base=base,augmented=aug,ntrain=len(tr),nval=len(va),last_train=str(tr.tp.max().date()),first_val=str(va.date.min().date()),model=model)
                records.append(row);print('EARLY360',period,h,n,base,aug,'active',aug<base,flush=True)
    path=Path(__file__).with_name('CHOICE_360_INDEPENDENT.json');path.write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
    return records


def compare(records):
    assert subprocess.check_output(['git','show','9627994b0:docs/plany/gibrid/early_360/CHOICE.json'],cwd=ROOT.parents[2])==CHOICE.read_bytes()
    stored=json.loads(CHOICE.read_text());maximum=0.;table_delta=0.;count=0
    for r in records:
        item=stored[r['period']][str(r['h'])][str(r['round'])]
        for col in ('active','ntrain','nval','last_train','first_val'):assert r[col]==item[col],(r['period'],r['h'],r['round'],col)
        np.testing.assert_allclose([r['base'],r['augmented']],[item['base'],item['conditional']],rtol=2e-12,atol=2e-13)
        maximum=max(maximum,abs(r['base']-item['base']),abs(r['augmented']-item['conditional']))
        for row in r['model']['table']:
            own=[row['C1'],row['P1'],row['S1']];saved=item['table'][row['ticker']][str(row['g'])]
            np.testing.assert_allclose(own,saved,rtol=1e-12,atol=1e-14)
            table_delta=max(table_delta,float(abs(np.asarray(own)-saved).max()));count+=3
        assert set(item['table'])=={row['ticker'] for row in r['model']['table']}
    result=dict(status='PASS',choices=18,table_scalars=count,max_validation_difference=maximum,max_table_difference=table_delta,
        choice_sha256=hashlib.sha256(CHOICE.read_bytes()).hexdigest(),card_sha256=hashlib.sha256(CARD.read_bytes()).hexdigest(),no_evaluation_opened=True,
        training_ends=['2015-12-31','2017-12-31'],validation_years=[2016,2018])
    Path(__file__).with_name('EARLY_360_362_CHECK.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return stored


if __name__=='__main__':compare(compute())
