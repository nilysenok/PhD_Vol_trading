"""K578 registered text facts only; no new panel diagnostics."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1]

def main():
    p=R/'deep_575/ANALIZ.md';text=p.read_text();line=' '.join(text.split())
    def token(v,d=6):
        x=f'{abs(v):.{d}f}'.replace('.',',');assert x in text,x
    v=pd.read_csv(R/'proverka/early_575/validation.csv').set_index(['branch','block','h','k'])
    parts=pd.read_csv(R/'proverka/early_575/decomposition.csv').set_index(['branch','h','rule'])
    coef=pd.read_csv(R/'proverka/early_575/coef.csv')
    for branch,year,cut,n1,total in [('full','2016','2016-01-01',472,4722),('T2019','2018','2018-01-01',1135,12678)]:
        q=v.loc[(branch,year,22,5)]
        token(q.unbounded-q.model);token(q.diagonal-q.model);token(q.model-q.v0)
        z=coef[coef.cut.eq(cut)&coef.h.eq(22)&coef.k.eq(5)&coef.model.eq('P')]
        assert len(z)==17 and z.b5.lt(0).all()
        z=coef[coef.cut.eq(cut)&coef.h.eq(22)&coef.k.eq(63)&coef.model.eq('P')]
        assert z.b1.sum()==n1 and z[['b0','b1']].sum().sum()==total
        q=v.loc[(branch,year,22,22)];token(q.model-q.diagonal)
        assert (q.model<q.diagonal)==(branch=='T2019')
    token(parts.loc[('T2019',22,'P5'),'personal']);token(parts.loc[('T2019',22,'I'),'personal'])
    q=v.loc[('T2019','2018',22,63)];assert q.model>q.diagonal and q.model>q.unbounded
    scores={n:pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo']).m17 for n in (152,574,575)}
    for k in (5,22,63):
        hits=[scores[575].loc[(per,h,f'H575_P{k}')]<={('full',1):.292,('full',5):.469,('full',22):.678,('T2019',1):.207,('T2019',5):.293,('T2019',22):.310}[per,h] for per in ('full','T2019') for h in (1,5,22)]
        assert hits==[False,True,True,False,False,False]
    d=pd.read_csv(R/'deep_575/DELTA_GROUPS.csv',dtype={'key':str});d=d[d.rule.eq('H575_P22')&d.h.eq(22)]
    for per in ('full','T2019'):token(scores[575].loc[(per,22,'H575_P22')]-scores[574].loc[(per,22,'H574_P22')])
    for per,axis,count in [('T2019','month',6),('T2019','ticker',9),('full','ticker',3),('full','year',5)]:assert int(d[d.period.eq(per)&d.axis.eq(axis)].dq.lt(0).sum())==count
    for axis,key in [('month','2019-05'),('month','2019-12'),('ticker','IRAO'),('ticker','MTLR')]:
        q=d[d.period.eq('T2019')&d.axis.eq(axis)&d.key.eq(key)];assert len(q)==1;token(q.dq.item())
    group=pd.read_csv(R/'deep_575/GROUPS.csv',dtype={'key':str});g=group[group.rule.eq('H575_P22')&group.h.eq(22)]
    token(scores[575].loc[('T2019',22,'H575_P22')]-scores[152].loc[('T2019',22,'H152_P22')],5)
    for per,axis,count in [('T2019','ticker',4),('T2019','month',3),('T2019','shock',0),('full','ticker',11),('full','month',54),('full','year',6)]:assert int(g[g.period.eq(per)&g.axis.eq(axis)].dq.lt(0).sum())==count
    years=g[g.period.eq('full')&g.axis.eq('year')].set_index('key');assert years.dq.idxmin()=='2022' and years.dq.idxmax()=='2020'
    token(scores[575].loc[('full_bez2022',22,'H575_P22')]);token(scores[152].loc[('full_bez2022',22,'H152_P22')])
    s=pd.read_csv(R/'deep_575/SUMMARY.csv').set_index(['rule','period','h']).loc[('H575_P22','full',22)]
    token((s.rmse-s.rmse0)*1e4,5);token((s.mae-s.mae0)*1e4,5)
    token(s['mean']/s.mean0,5);token(s.lrv/s.lrv0,5)
    assert s['mean']/s.mean0<np.sqrt(s.lrv/s.lrv0)
    q=pd.read_csv(R/'g006/significance/r575/summary.csv').set_index(['rule','period','h']).loc[('H575_P22','full',22)]
    token(q.p2);token(q.p2_hln);token(q.p_boot,4)
    joint=pd.read_csv(R/'deep_575/JOINT.csv').set_index(['k','period','h'])
    token(joint.loc[(22,'T2019',22),'c23'],4);token(joint.loc[(22,'T2019',22),'c13'],4)
    for k in (5,22,63):
        bound=scores[152].loc[('T2019',22,'H152_P22')]-joint.loc[(k,'T2019',22),'oracle'];token(bound);assert bound>.310
    assert 'не 17 независимых подтверждений' in line and 'несовпадение фактического времени сделок' in line
    assert 'Вывод не распространяется на непрерывную смесь' in line and 'оценки не являются допустимыми прогнозами' in line
    stop=(R/'g006/knowledge/STOP575.md').read_text();assert 'repeat' in stop and 'tri_' in stop and 'до формирования весов' in stop
    print('PASS575 ANALIZ all registered early/final/delta/sign/support/DM/JOINT figures and limits;STOP575 documented;sha256',hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':main()
