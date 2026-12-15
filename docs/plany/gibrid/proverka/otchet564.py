"""Recheck published K567 statements using verified tables only."""
from pathlib import Path
import pandas as pd
p=Path(__file__).parent
r=p.parent
text=(r/'deep_564/ANALIZ.md').read_text().replace('−','-')
def check(v,s):
    target=s.replace('.',',')
    assert target in text and f"{v:.{len(s.split('.')[1])}f}"==s,(v,s)
def read(file,keys):
    return pd.read_csv(file).set_index(keys)
v=read(p/'early_564/validation.csv',['branch','block','h','k'])
parts=read(p/'early_564/decomposition.csv',['branch','h','rule'])
gate=read(p/'ADMISSION_564.csv',['h','k'])
assert not gate.passed.any()
assert gate.loc[(22,63),['full_positive','T2019_positive']].tolist()==[3,8]
assert gate.loc[(1,22),['full_positive','T2019_positive']].tolist()==[10,9]
for branch,year,targets in [('full','2016',['0.000386','-0.001510','0.000723']),('T2019','2018',['-0.001012','0.001072','-0.000102'])]:
    for k,target in zip((5,22,63),targets):
        a=v.loc[(branch,year,22,k)]
        check(a.model-a.unbounded,target)
    a=v.loc[(branch,year,1,22)]
    assert a.model<a.unbounded and ((a.model>a.control)==(year=='2016'))
a=v.loc[('T2019','2018',22,63)]
check(a.model-a.v0,'-0.024368')
a,b=parts.loc[('full',22,'P63')],parts.loc[('full',22,'I')]
check(a.personal-b.personal,'0.001663');check(b.market,'0.143965');check(a.market,'0.095544')
print('early PASS',flush=True)
rez=lambda n:read(r/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17
scores,old=rez(564),rez(563)
check(scores['T2019',22,'H564_P63'],'0.392840')
check(old['T2019',22,'H563_P22']-scores['T2019',22,'H564_P63'],'0.012291')
check(scores['full',22,'H564_P63']-old['full',22,'H563_P22'],'0.017404')
def group(ref,period,counts,targets):
    df=pd.read_csv(r/f'deep_564/{ref}.csv',dtype={'key':str})
    d=df.loc[(df.period==period)&(df.rule=='H564_P63')&(df.h==22)]
    for axis,n in counts.items():
        g=d[d.axis==axis]
        assert int(g.dq.lt(0).sum())==n,(ref,period,axis,n)
        if axis=='state':assert len(g)==7
        if axis=='month':assert len(g)==(12 if period=='T2019' else 108)
    for key,target in targets.items():
        x=d.loc[d.key==key,'dq'].item()
        check(abs(x) if target[0]!='-' else x,target)
        if key in ['2019-12','MTLR','IRAO']:assert x<0
        else:assert x>0
group('DELTA_GROUPS','T2019',dict(ticker=11,month=6,shock=4),{'2019-12':'0.008764','MTLR':'0.005834'})
group('DELTA_GROUPS','full',dict(ticker=1,year=4),{'2022':'0.013818'})
group('GROUPS','T2019',dict(ticker=8,month=5,shock=3),dict(rest='0.006692',IRAO='-0.001172',MGNT='0.001769'))
group('GROUPS','full',dict(year=3,ticker=5,month=55,state=0),{})
print('groups PASS',flush=True)
d=read(r/'deep_564/SUMMARY.csv',['rule','period','h'])
b=d.loc[('H564_P63','T2019',22)]
check(b.dq,'0.001389');assert b.fixed==14 and b.new==5
z=d.loc[('H564_P63','full',22)]
assert z.fixed==167 and z.new==52 and z['mean']<z.mean0
for name,target in dict(gain='0.049370',harm='0.058747',rmse0='0.005744',rmse='0.005926',mae0='0.000529',mae='0.000635',dm0='1.290',dm='1.205').items():
    check(z[name],target)
check((z.lrv/z.lrv0-1)*100,'7.45')
dm=read(p/'SUMMARY_564.csv',['rule','period','h'])
check(dm.loc[('H564_P63','full',22),'p2'],'0.228072')
check(dm.xs(('full',1),level=['period','h']).p2.min(),'0.010545')
for k in (5,22,63):
    rule=f'H564_P{k}'
    assert all(scores['full',h,rule]<=goal for h,goal in [(5,.469),(22,.678)])
    assert all(scores['T2019',h,rule]>goal for h,goal in [(1,.207),(5,.293),(22,.310)])
print('summary DM targets PASS')
