"""K569 text verification. Only published claims, no new model evaluations."""
from pathlib import Path
import pandas as pd

p=Path(__file__).parent
r=p.parent
text=(r/'deep_566/ANALIZ.md').read_text().replace('−','-')
def check(v,s):
    target=s.replace('.',',')
    assert target in text and f"{v:.{len(s.split('.')[1])}f}"==s,(v,s)
def read(file,keys):
    return pd.read_csv(file).set_index(keys)
v=read(p/'early_566/validation.csv',['branch','block','h','k'])
parts=read(p/'early_566/decomposition.csv',['branch','h','rule'])
gate=read(p/'ADMISSION_566.csv',['h','k'])
diag=read(p/'early_566/diagnostics.csv',['branch','h','k'])
assert not gate.passed.any() and gate.loc[22,['full_quarters','T2019_quarters']].eq(0).all().all()
assert gate.loc[(22,22),['full_positive','T2019_positive']].tolist()==[11,7]
for branch,year,targets,count,rev,short in [('full','2016',['0.000947','-0.003883','-0.004789'],(2059,102,105),'0.004975','0.003059'),('T2019','2018',['0.000037','-0.002854','0.003865'],(1832,54,301),'0.003971','0.003050')]:
    for k,target in zip((5,22,63),targets):
        a=v.loc[(branch,year,22,k)]
        check(a.model-a.unbounded,target)
    d=diag.sort_index().loc[(branch,22,63)]
    assert (d.available.sum(),d.available.min(),d.eligible.min())==count
    a=v.loc[(branch,year,1,22)]
    check(a.model-a.unbounded,short)
    a=v.loc[(branch,year,22,22)]
    check(a.diagonal-a.model,rev)
a,b=parts.loc[('T2019',22,'P22')],parts.loc[('T2019',22,'I')]
check(b.personal,'0.250613');check(a.personal,'0.260436');assert a.market<b.market
print('early PASS',flush=True)
rez=lambda n:read(r/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17
scores,old=rez(566),rez(565)
delta=lambda t:scores[t,22,'H566_P22']-old[t,22,'H565_P22']
check(delta('full'),'-0.001803')
check(-delta('full_bez2022'),'0.000670')
check(delta('T2019'),'0.012865')
df=pd.read_csv(r/'deep_566/DELTA_GROUPS.csv',dtype={'key':str})
for period,counts,targets in [('full',dict(ticker=8,year=7,month=54,state=6),{'many':'-0.004050','single':'0.001735'}),('T2019',dict(shock=0,month=1),{'RTKM':'0.004040','2019-12':'0.004170'})]:
    d=df.loc[(df.period==period)&(df.rule=='H566_P22')&(df.h==22)]
    for axis,n in counts.items():
        g=d[d.axis==axis]
        assert int(g.dq.lt(0).sum())==n,(period,axis,n)
        if axis=='shock':assert len(g)==4 and g.dq.gt(0).all()
        if axis=='month' and period=='T2019':assert g.loc[g.dq.lt(0),'key'].item()=='2019-11'
    for key,target in targets.items():
        check(d.loc[d.key==key,'dq'].item(),target)
print('groups PASS',flush=True)
d=read(r/'deep_566/SUMMARY.csv',['rule','period','h'])
b=d.loc[('H566_P22','T2019',22)]
check(b.dq,'0.018787');assert b.fixed==12 and b.new==8
check(b.gain,'0.023800');check(b.harm,'0.042588')
z=d.loc[('H566_P22','full',22)]
assert z.fixed==201 and z.new==61
for name,target in dict(gain='0.063399',harm='0.062217',rmse0='0.005744',rmse='0.005914',mae0='0.000529',mae='0.000640',dm0='1.290',dm='1.216').items():
    check(z[name],target)
check((z.lrv/z.lrv0-1)*100,'13.44')
check((z['mean']/z.mean0-1)*100,'0.40')
dm=read(p/'SUMMARY_566.csv',['rule','period','h']).loc[('H566_P22','full',22)]
check(dm.p2,'0.223929');check(dm.p2_hln,'0.228364');check(dm.p_boot,'0.1045')
print('summary DM PASS',flush=True)
j=read(r/'deep_566/JOINT.csv',['period','h','k']).sort_index().loc[('T2019',22)]
for k,known in zip((5,22,63),['0.353879','0.351271','0.351386']):
    rule=f'H566_P{k}'
    assert [scores['full',h,rule]<=goal for h,goal in [(1,.292),(5,.469),(22,.678)]]==[False,True,True]
    assert all(scores['T2019',h,rule]>goal for h,goal in [(1,.207),(5,.293),(22,.310)])
    check(scores['T2019',22,'H566_P22']-b.dq-j.loc[k,'oracle'],known)
check(j.loc[63,'c13'],'0.2324')
assert j[['c12','c13','c23']].stack().idxmin()==(63,'c13')
print('targets JOINT PASS')
