"""Проверка уже открытых сводок и контраста с H517_P22."""
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
DOC=HERE.parent
d=pd.read_csv(HERE/'early_520/spells.csv')
assert (d.starts==d.E+d.censored).all()
assert d.groupby('branch').starts.sum().to_dict()=={'full':80,'T2019':208}
assert d.groupby('branch').censored.sum().eq(1).all()
print(d.groupby('branch')[['R','E','starts','repeats','censored']].sum())
v=pd.read_csv(HERE/'early_520/validation.csv')
accepted=[]
for key,group in v.groupby(['h','k']):
    good=True
    for branch in ['full','T2019']:
        own=group[group.branch==branch]
        outer=own.block.isin(['2016','2018'])
        improved=own.model<own.control
        good &= outer.sum()==1 and improved[outer].all() and improved[~outer].mean()>.5
    if good:
        accepted.append(key)
assert accepted==[(1,63),(5,22)]
print('PASS early acceptance',accepted)
def scores(n):
    return pd.read_csv(DOC/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo']).m17
own=scores(520)
base=scores(517)
assert len(own)==36
for key,y in own.sort_index().items():
    ref=base.loc[key[0],key[1],'H517_P22']
    print(key,y,ref,y-ref)

g=pd.read_csv(DOC/'deep_520/GROUPS.csv',dtype={'key':str})
s=pd.read_csv(DOC/'deep_520/SUMMARY.csv')
for name in ['H520_P5','H520_P22','H520_P63']:
    for period in ['full','T2019']:
        z=s[(s.rule==name)&s.h.eq(22)&s.period.eq(period)].iloc[0]
        print(name,period,'fixed/new',z.fixed,z.new,'rmse/mae',1.e4*(z.rmse-z.rmse0),1.e4*(z.mae-z.mae0))
        if period=='full':
            print('dm mean/lrv',100*(z['mean']/z.mean0-1),100*(z.lrv/z.lrv0-1))
        for axis,q in g[(g.rule==name)&g.h.eq(22)&g.period.eq(period)].groupby('axis'):
            dq=q.set_index('key').dq
            print(name,period,axis,int((dq<0).sum()),len(dq),dq.idxmin(),dq.idxmax())

text=(DOC/'deep_520/ANALIZ.md').read_text()
def token(x,n):
    t=f'{abs(x):.{n}f}'.replace('.',',')
    assert t in text,t


def difference(period,h,k):
    return own.loc[period,h,'H520_P'+str(k)]-base.loc[period,h,'H517_P22']


for period in ['full','full_bez2022','T2019']:
    diff=difference(period,22,5)
    assert diff>0
    token(diff,6)
for period in ['full','T2019']:
    assert all(difference(period,h,5)<0 for h in (1,5))
    assert -4e-6<difference(period,1,63)<0
assert -1.5e-6<difference('T2019',22,22)<-.5e-6
token(difference('full',5,22),6)
assert difference('full',5,22)>0
token(own.loc['full',22,'H520_P22'],6)
token(base.loc['full',22,'H517_P22'],6)
row=s[(s.rule=='H520_P22')&s.h.eq(22)&s.period.eq('full')].iloc[0]
token(row.dq,5)
for u in ['rmse','mae']:
    token(1e4*(row[u]-row[u+'0']),3)
for u in ['mean','lrv']:
    token(100*(row[u]/row[u+'0']-1),2)
stats=pd.read_csv(DOC/'g006/checks/d0/SUMMARY_520.csv').set_index(['rule','h','period'])
z=stats.loc['H520_P22',22,'full']
token(z.p2,6)
token(z.p2_hln,6)
token(z.p_boot,4)
print('PASS selected numeric claims against H517_P22 and H152, D0 probabilities')
