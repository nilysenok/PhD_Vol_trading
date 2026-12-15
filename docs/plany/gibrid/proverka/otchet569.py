"""K572 text verification. Only published claims, no new model evaluations."""
from pathlib import Path
import pandas as pd

p=Path(__file__).parent
r=p.parent
text=(r/'deep_569/ANALIZ.md').read_text().replace('−','-')
def check(v,s):
    target=s.replace('.',',')
    assert target in text and f"{v:.{len(s.split('.')[1])}f}"==s,(v,s)
def read(file,keys):
    return pd.read_csv(file).set_index(keys)
v=read(p/'early_569/validation.csv',['branch','block','h','k'])
parts=read(p/'early_569/decomposition.csv',['branch','h','rule'])
gate=read(p/'ADMISSION_569.csv',['h','k'])
assert not gate.passed.any() and gate.loc[(22,22),['full_positive','T2019_positive']].tolist()==[6,6]
ref=read(p/'early_568/validation.csv',['branch','block','h','k'])
for branch,year,values in [('full','2016',['-0.000161','-0.000696','0.001062']),('T2019','2018',['-0.000614','-0.001273','-0.000455'])]:
    for k,target in zip((5,22,63),values):
        a=v.loc[(branch,year,22,k)]
        check(a.model-a.unbounded,target)
        if k in (5,22):assert a.model<min(a.diagonal,a.unbounded)
        assert parts.loc[(branch,22,f'P{k}'),'personal']>parts.loc[(branch,22,'I'),'personal']
    if branch=='full':check(v.loc[(branch,year,22,22),'model']-ref.loc[(branch,year,22,22),'model'],'0.052303')
print('early PASS',flush=True)
rez=lambda n:read(r/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17
scores,old=rez(569),rez(568)
delta=lambda t:scores[t,22,'H569_P22']-old[t,22,'H568_P22']
check(delta('full'),'0.011082')
check(delta('full_bez2022'),'0.002847')
check(-delta('T2019'),'0.009001')
df=pd.read_csv(r/'deep_569/DELTA_GROUPS.csv',dtype={'key':str})
for period,counts,targets in [('full',dict(month=41,ticker=2,year=3),{'2022-01':'0.010610'}),('T2019',dict(ticker=9,month=5,state=4),{'IRAO':'-0.004524','2019-12':'-0.008031','rest':'0.007053','single':'-0.008011'})]:
    d=df.loc[(df.period==period)&(df.rule=='H569_P22')&(df.h==22)]
    for axis,n in counts.items():
        g=d[d.axis==axis]
        assert int(g.dq.lt(0).sum())==n,(period,axis,n)
    for key,target in targets.items():
        check(d.loc[d.key==key,'dq'].item(),target)
print('groups PASS',flush=True)
d=read(r/'deep_569/SUMMARY.csv',['rule','period','h'])
b=d.loc[('H569_P22','T2019',22)]
check(b.dq,'0.004745')
z=d.loc[('H569_P22','full',22)]
check(z.dq,'0.001590')
check((z.rmse-z.rmse0)*10000,'1.450')
check((z.mae-z.mae0)*10000,'1.008')
a=read(r/'deep_569/GROUPS.csv',['rule','period','h','key'])
for period,key,value in [('full','many','-0.013479'),('full','rest','0.024183'),('T2019','rest','0.014319')]:
    check(a.loc[('H569_P22',period,22,key),'dq'],value)
for key in ['single','few']:assert a.loc[('H569_P22','T2019',22,key),'dq']<0
check(a.loc[('H569_P22','full',22,'up'),'dmse'],'0.000001693')
assert a.loc[('H569_P22','full',22,'down'),'dmse']<0
check(z.lrv/z.lrv0,'1.092');check(z['mean']/z.mean0,'0.995')
dm=read(p/'SUMMARY_569.csv',['rule','period','h']).loc[('H569_P22','full',22)]
check(dm.p2,'0.219463');check(dm.p2_hln,'0.223879');check(dm.p_boot,'0.1006')
assert abs(z.dm)<abs(z.dm0)
print('summary DM PASS',flush=True)
j=read(r/'deep_569/JOINT.csv',['period','h','k']).sort_index().loc[('T2019',22)]
for k,known in zip((5,22,63),['0.349851','0.349081','0.348118']):
    check(scores['T2019',22,'H569_P22']-b.dq-j.loc[k,'oracle'],known)
check(j.loc[5,'c23'],'0.0033')
print('JOINT PASS')
