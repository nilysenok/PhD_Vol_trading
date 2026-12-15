"""Reconcile only the numerical claims in the K589 analysis."""
from claims586 import reduced
from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
r=p.parent
read=lambda path,key:pd.read_csv(path,float_precision='round_trip').set_index(key)
def run():
 reduced()
 text=(r/'deep_586/ANALIZ.md').read_text()
 def verify(value,literal):
    assert f'{value:.{len(literal.split(".")[1])}f}'==literal,(value,literal)
    assert literal.replace('.',',').replace('-','−') in text,literal
 v=read(p/'early_586/validation.csv',['branch','block','h','k'])
 for b,y,u,d,x in [('full','2016','0.000022','0.001329','0.002823'),('T2019','2018','0.000925','0.002152','0.007024')]:
    a=v.loc[(b,y,22,5)]
    verify(a.diagonal-a.model,u);verify(a.model-a.v0,d)
    a=v.loc[(b,y,22,22)]
    verify(a.model-a.diagonal,x)
 q={n:read(r/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,585,586)}
 def score(n,period,h,k=22):return q[n].loc[period,h,f'H{n}_P{k}']
 for period,h,s,u in [('T2019',22,-1,'0.002411'),('full',22,1,'0.001380'),('full_bez2022',22,1,'0.000909'),('full',5,-1,'0.001798'),('full_bez2022',5,1,'0.000723')]:
    verify(s*(score(586,period,h)-score(585,period,h)),u)
 delta=pd.read_csv(r/'deep_586/DELTA_GROUPS.csv',dtype={'key':str},float_precision='round_trip')
 g=delta[delta.rule.eq('H586_P22')&delta.h.eq(22)]
 for period,axis,n in [('T2019','ticker',13),('T2019','month',9),('T2019','shock',4),('full','year',4),('full','ticker',6)]:
    rows=g[g.period.eq(period)&g.axis.eq(axis)]
    assert rows.dq.lt(0).sum()==n
    if axis=='shock':assert len(rows)==4
 for period,axis,k,u in [('T2019','ticker','IRAO','-0.000836'),('T2019','month','2019-07','-0.000717'),('T2019','shock','single','-0.001209'),('full','shock','many','-0.000847'),('full','shock','rest','0.002247')]:
    verify(g[g.period.eq(period)&g.axis.eq(axis)&g.key.eq(k)].dq.item(),u)
 summary=read(r/'deep_586/SUMMARY.csv',['rule','period','h'])
 z=summary.loc[('H586_P22','full',22)]
 verify(summary.loc[('H586_P22','T2019',22),'dq'],'0.01319')
 verify(-z.dq,'0.00874')
 verify(score(586,'full_bez2022',22),'0.503990');verify(score(152,'full_bez2022',22),'0.501325')
 verify((z.rmse-z.rmse0)*10000,'3.01427');verify((z.mae-z.mae0)*10000,'1.44926')
 verify(z['mean']/z.mean0,'1.02942');verify(z.lrv/z.lrv0,'1.19708');assert z.lrv/z.lrv0>(z['mean']/z.mean0)**2
 dm=read(p/'SUMMARY_586.csv',['rule','period','h']).loc[('H586_P22','full',22)]
 verify(dm.p2,'0.224794');verify(dm.p2_hln,'0.22923');verify(dm.p_boot,'0.1071')
 for k in (5,22,63):
    assert score(586,'full',1,k)>score(585,'full',1)
    for h,vf,vt in [(1,.292,.207),(5,.469,.293),(22,.678,.310)]:
        assert (score(586,'full',h,k)<=vf)==(h!=1) and score(586,'T2019',h,k)>vt
 print('PASS all ANALIZ numerical claims, contrasts, date/stock/shock partitions and uncertainty.')
if __name__=='__main__':run()
