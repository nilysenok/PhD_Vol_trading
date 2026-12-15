"""K573 text verification. Only published claims, no new model evaluations."""
from pathlib import Path
import pandas as pd

p=Path(__file__).parent
r=p.parent
text=(r/'deep_570/ANALIZ.md').read_text().replace('−','-')
def check(v,s):
    target=s.replace('.',',')
    assert target in text and f"{v:.{len(s.split('.')[1])}f}"==s,(v,s)
def read(file,keys):
    return pd.read_csv(file).set_index(keys)
v=read(p/'early_570/validation.csv',['branch','block','h','k'])
parts=read(p/'early_570/decomposition.csv',['branch','h','rule'])
gate=read(p/'ADMISSION_570.csv',['h','k'])
assert not gate.passed.any() and gate.loc[(1,63),'full_positive']==16 and gate.loc[(22,63),'full_positive']==4
ref=read(p/'early_569/validation.csv',['branch','block','h','k'])
for branch,year,values,prior in [('full','2016',['-0.000926','0.002251','0.000415'],'0.059538'),('T2019','2018',['-0.000350','0.000581','0.000482'],'0.009706')]:
    for k,target in zip((5,22,63),values):
        a=v.loc[(branch,year,22,k)]
        check(a.model-a.unbounded,target)
        if k==5:
            assert a.model>ref.loc[(branch,year,22,k),'model']
            assert parts.loc[(branch,22,f'P{k}'),'personal']>parts.loc[(branch,22,'I'),'personal']
    check(ref.loc[(branch,year,22,22),'model']-v.loc[(branch,year,22,22),'model'],prior)
z=read(p/'KKT_EARLY_570.csv',['cut','ticker','h','k','model'])
assert z.loc[('2015-01-01','MTSS',22,5,'P'),'rank']==11
print('early PASS',flush=True)
rez=lambda n:read(r/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17
scores,old=rez(570),rez(569)
delta=lambda t:scores[t,22,'H570_P22']-old[t,22,'H569_P22']
check(delta('full'),'-0.010652')
check(delta('full_bez2022'),'-0.002652')
check(delta('T2019'),'0.010074')
df=pd.read_csv(r/'deep_570/DELTA_GROUPS.csv',dtype={'key':str})
for period,counts,targets in [('full',dict(month=68,ticker=15,year=6,state=5),{'2022-01':'-0.010513'}),('T2019',dict(ticker=7,month=7,state=1),{'IRAO':'0.004678','2019-12':'0.008522','rest':'0.006893','single':'0.008504'})]:
    d=df.loc[(df.period==period)&(df.rule=='H570_P22')&(df.h==22)]
    for axis,n in counts.items():
        g=d[d.axis==axis]
        assert int(g.dq.lt(0).sum())==n,(period,axis,n)
    for key,target in targets.items():
        check((-1 if key=='rest' else 1)*d.loc[d.key==key,'dq'].item(),target)
print('groups PASS',flush=True)
d=read(r/'deep_570/SUMMARY.csv',['rule','period','h'])
z=d.loc[('H570_P22','full',22)]
check((z.rmse-z.rmse0)*10000,'2.648')
check((z.mae-z.mae0)*10000,'1.423')
a=read(r/'deep_570/GROUPS.csv',['rule','period','h','key'])
for key in ['single','few','rest','many']:assert a.loc[('H570_P22','T2019',22,key),'dq']>0
check(-a.loc[('H570_P22','full',22,'many'),'dq'],'0.026518')
check(a.loc[('H570_P22','full',22,'rest'),'dq'],'0.027369')
check(a.loc[('H570_P22','full',22,'up'),'dmse'],'0.000003118')
check(a.loc[('H570_P22','full',22,'up'),'dq'],'-0.007938')
check(z.lrv/z.lrv0,'1.1941');check(z['mean']/z.mean0,'1.0305')
dm=read(p/'SUMMARY_570.csv',['rule','period','h']).loc[('H570_P22','full',22)]
check(dm.p2,'0.223723');check(dm.p2_hln,'0.228158');check(dm.p_boot,'0.1062')
print('summary DM PASS',flush=True)
