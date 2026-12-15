"""Audit only registered K561 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_558/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_558/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_558/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_558/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_557/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)


e=ROOT/'proverka/early_558'
v=pd.read_csv(e/'validation.csv',float_precision='round_trip')
a=v[v.block.str.len()==4].set_index(['branch','h','k'])
z=pd.read_csv(e/'diagnostics.csv')
for b in ['full','T2019']:
    zz=z[z.branch.eq(b)&z.k.eq(22)]
    token(zz.loc[zz.h.eq(1),'sd_x'].mean(),4)
    token(zz.loc[zz.h.eq(22),'sd_x'].mean()*1e6,2)
    row=a.loc[b,1,22]
    token(row.diagonal-row.model,6)
    assert row.model>row.v0
    row=a.loc[b,5,63]
    if b=='full':assert row.model>row.v0
    else:token(row.v0-row.model,6)
    for k in [5,22,63]:
        row=a.loc[b,22,k]
        assert 0<row.v0-row.model<5e-9
print("PASS early")
d=pd.read_csv(ROOT/'deep_558/DELTA_GROUPS.csv',dtype={'key':str}).query('h==22 and rule=="H558_P22"')
for period,w in [('full',dict(ticker=13,month=59,year=6,state=3)),('T2019',dict(ticker=8,month=8,state=2))]:
    a=d[d.period==period]
    for axis,n in w.items():assert (a.loc[a.axis==axis,'dq']<0).sum()==n,(axis,n)
    assert a.axis.eq('state').sum()==(7 if period=='full' else 6)
    b=a.set_index('key')
    for key in (['2022','many','rest'] if period=='full' else ['2019-12','rest']):token(abs(b.at[key,'dq']),6)
    if period=='T2019':
        for axis,lo,hi in [('ticker','AFLT','MTLR'),('month','2019-11','2019-12')]:
            t=a[a.axis.eq(axis)].set_index('key')
            assert t.dq.idxmin()==lo and t.dq.idxmax()==hi
        token(b.loc[['single','few','many'],'dq'].sum(),6)
    else:assert b.loc['rest','dmse']>0 and b.loc['rest','dmae']>0
r='H558_P22'
for t in ('full','T2019','full_bez2022','extended'):
    for k in (5,22,63):token(score.loc[(t,22,'H558_P'+str(k)),'m17'],6)
for t,h in [('T2019',1),('T2019',5),('T2019',22),('full',1),('full',5),('full',22),('full_bez2022',22)]:
    token(abs(score.loc[(t,h,r),'m17']-old.loc[(t,h,'H557_P22'),'m17']),6)
y=s.loc[r,'full',22]
z=s.loc[r,'T2019',22]
token(-y.dq,6);token(z.dq,6)
for m,p in [(y,3),(z,5)]:
    token(1e4*(m.rmse-m.rmse0),p)
    token(1e4*(m.mae-m.mae0),p)
assert y.fixed==238 and y.new==47
for x in [y.dm,y.dm0]:token(x,3)
for x in [y['mean']/y.mean0,y.lrv/y.lrv0]:token(100*(x-1),2)
p=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_558.csv').query('h==22 and rule==@r').set_index('period')
for x in [p.at['full','p2'],p.at['full','p2_hln'],p.at['full_bez2022','p2']]:token(x,6)
token(p.at['full','p_boot'],4)
b=pd.read_csv(ROOT/'krug_558/DM_BENCHMARKS.csv').query('period=="full" and h==22 and pravilo==@r and benchmark=="harj"').iloc[0]
token(b.p2_holm3_harj,6);token(b.p2_holm9,6)
print('Analysis PASS')
