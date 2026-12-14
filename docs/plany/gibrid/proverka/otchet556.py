"""Audit only registered K559 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_556/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_556/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_556/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_556/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_555/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)


e=ROOT/'proverka/early_556'
v=pd.read_csv(e/'validation.csv')
a=v[v.block.str.len()==4].set_index(['branch','h','k'])
z=pd.read_csv(e/'stability.csv')
dec=pd.read_csv(e/'decomposition.csv').set_index(['branch','h','rule'])
assert z.donors.eq(16).all() and (z.close.min(),z.close.max())==(4,8)
token(abs(z.m63-z.v63).mean(),6)
for b in ['full','T2019']:
    zz=z[z.branch==b]
    assert zz.groupby('h').zero.sum().eq(int(b=='full')).all()
    token(zz.loc[zz.h==22,'mean_r'].mean(),3)
    token(zz.loc[zz.h==22,'max_shift'].max(),6)
    for h in (1,22):
        row=a.loc[b,h,5]
        token(abs(row.model-row.unbounded),6)
    for h in (1,5,22):
        row=a.loc[b,h,22];assert row.model>row.unbounded
    diff=dec.loc[b,22,'P22']-dec.loc[b,22,'I']
    if b=='full':assert diff.personal>0
    else: token(-diff.personal,6);token(diff.total,6)
print("PASS early")
d=pd.read_csv(ROOT/'deep_556/DELTA_GROUPS.csv',dtype={'key':str}).query('h==22 and rule=="H556_P22"')
for period,w in [('full',dict(ticker=0,month=51,year=4,state=4,shock=0)),('T2019',dict(ticker=11,month=9,state=4))]:
    a=d[d.period==period]
    for axis,n in w.items():assert (a.loc[a.axis==axis,'dq']<0).sum()==n,(axis,n)
    assert a.axis.eq('state').sum()==(7 if period=='full' else 6)
    b=a.set_index('key')
    for key in (['LSRG','SBER','many','2022','2022-01'] if period=='full' else ['2019-01','2019-12','AFLT','IRAO','single','few','many','rest']):token(abs(b.at[key,'dq']),6)
    if period=='full':
        t=a.query('axis=="ticker"').set_index('key')
        assert t.dq.idxmin()=='LSRG' and t.dq.idxmax()=='SBER'
r='H556_P22'
for t,h in [('T2019',1),('T2019',5),('T2019',22),('full',1),('full',5),('full',22),('full_bez2022',22)]:
    token(abs(score.loc[(t,h,r),'m17']-old.loc[(t,h,'H555_P22'),'m17']),6)
y=s.loc[r,'full',22]
for x in [y.dq,y.gain,y.harm,y.rmse0,y.rmse,y.mae0,y.mae]:token(x,6)
assert y.fixed==146 and y.new==77
for x in [y.dm,y.dm0]:token(x,3)
for x in [y['mean']/y.mean0,y.lrv/y.lrv0]:token(100*abs(x-1),2)
p=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_556.csv').query('period=="full" and rule==@r').set_index('h')
for x in [p.at[22,'p2'],p.at[22,'p2_hln']]:token(x,6)
token(p.at[22,'p_boot'],4)
print('Analysis PASS')
