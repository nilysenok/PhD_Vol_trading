"""K580 text facts from registered summaries only; no new panel views."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]

def main():
    p=R/'deep_577/ANALIZ.md';text=p.read_text();line=' '.join(text.split())
    def token(v,d=6):
        x=f'{abs(v):.{d}f}'.replace('.',',');assert x in text,x
    v=pd.read_csv(R/'proverka/early_577/validation.csv').set_index(['branch','block','h','k'])
    c=pd.read_csv(R/'proverka/early_577/coef.csv')
    for branch,year,cut,L,n2,n0,n1 in [('full','2016','2016-01-01',220,87,40,47),('T2019','2018','2018-01-01',688,321,194,127)]:
        rows=c[c.cut.eq(cut)&c.h.eq(22)&c.k.eq(22)&c.model.eq('P')]
        assert len(rows)==17
        for field,value in [('b0',L),('b2',n2),('b3',n0),('b4',n1)]:assert rows[field].eq(value).all()
        assert rows.b11.nunique()==1;token(rows.b11.iloc[0])
        q=v.loc[(branch,year,22,22)];token(q.model-q.v0);token(q.model-q.diagonal)
        q=v.loc[(branch,year,22,5)];assert q.model>q.v0
        z=c[c.cut.eq(cut)&c.h.eq(22)&c.k.eq(5)&c.model.eq('P')];assert z.b11.lt(0).all()
    for k in (5,22,63):
        assert v.loc[('full','2015Q1',22,k),'model']==v.loc[('full','2015Q1',22,k),'v0']
        assert v.loc[('full','2015Q2',22,k),'model']==v.loc[('full','2015Q2',22,k),'v0']
        q=v.loc[('full','2016',22,k)];assert q.model>q.v0
    admit=pd.read_csv(R/'proverka/ADMISSION_577.csv');assert not admit.passed.any()
    scores={n:pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo']).m17 for n in (152,576,577)}
    token(scores[577].loc[('T2019',22,'H577_P22')])
    for per in ('full','T2019','full_bez2022'):token(scores[577].loc[(per,22,'H577_P22')]-scores[576].loc[(per,22,'H576_P22')])
    d=pd.read_csv(R/'deep_577/DELTA_GROUPS.csv',dtype={'key':str});d=d[d.rule.eq('H577_P22')&d.h.eq(22)]
    for per,axis,n in [('T2019','ticker',11),('T2019','month',7),('full','ticker',14),('full','month',77),('full','year',7),('full','shock',1)]:assert int(d[d.period.eq(per)&d.axis.eq(axis)].dq.lt(0).sum())==n
    for per,axis,key in [('T2019','ticker','LSRG'),('T2019','ticker','IRAO'),('T2019','month','2019-03'),('T2019','month','2019-12'),('full','year','2022'),('full','shock','rest')]:
        a=d[d.period.eq(per)&d.axis.eq(axis)&d.key.eq(key)];assert len(a)==1;token(a.dq.item())
    overall=scores[577].loc[('full',22,'H577_P22')]-scores[576].loc[('full',22,'H576_P22')]
    rest=d[d.period.eq('full')&d.axis.eq('shock')&d.key.eq('rest')].dq.item();assert rest<overall<0
    for per in ('full','T2019'):token(scores[577].loc[(per,22,'H577_P22')]-scores[152].loc[(per,22,'H152_P22')],5)
    g=pd.read_csv(R/'deep_577/GROUPS.csv');g=g[g.rule.eq('H577_P22')&g.h.eq(22)]
    assert g[g.period.eq('T2019')&g.axis.eq('ticker')].dq.lt(0).sum()==5
    s=pd.read_csv(R/'deep_577/SUMMARY.csv').set_index(['rule','period','h']).loc[('H577_P22','full',22)]
    token((s.rmse-s.rmse0)*1e4,5);token((s.mae-s.mae0)*1e4,5)
    token(scores[577].loc[('full_bez2022',22,'H577_P22')]);token(scores[152].loc[('full_bez2022',22,'H152_P22')])
    token(s['mean']/s.mean0,5);token(s.lrv/s.lrv0,5);assert s['mean']/s.mean0<np.sqrt(s.lrv/s.lrv0)
    q=pd.read_csv(R/'g006/significance/r577/summary.csv').set_index(['rule','period','h']).loc[('H577_P22','full',22)];token(q.p2);token(q.p2_hln);token(q.p_boot,4)
    for k in (5,22,63):
        hits=[scores[577].loc[(per,h,f'H577_P{k}')]<={('full',1):.292,('full',5):.469,('full',22):.678,('T2019',1):.207,('T2019',5):.293,('T2019',22):.310}[per,h] for per in ('full','T2019') for h in (1,5,22)]
        assert hits==[False,True,True,False,False,False]
    assert 'Сумма сдвигов самих прогнозов' in line and 'может отличаться от нуля' in line
    assert 'не чистая оценка пользы общей нагрузки' in line and 'без информации о будущих датах других бумаг' in line
    print('PASS577 ANALIZ all registered counts/early slopes/deltas/groups/DM numbers and limits;sha256',hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':main()
