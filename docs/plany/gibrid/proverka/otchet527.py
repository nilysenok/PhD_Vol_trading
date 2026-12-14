"""K530 textual claims from registered audits only."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_527/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_527/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_527/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_527/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_525/REZ.csv').set_index(['period','h','pravilo'])
diag=pd.read_csv(ROOT/'proverka/early_527/diagnostics.csv')
val=pd.read_csv(ROOT/'proverka/early_527/validation.csv')
errors=[]


def token(value,precision=6):
    t=f'{abs(value):.{precision}f}'.replace('.',',')
    if t not in text:errors.append((value,t))


annual=val.block.isin(['2016','2018'])
good=(val.model<val.control)&(val.model<val.diagonal)
assert good[annual&val.k.eq(63)].all()
assert good[annual&val.k.eq(5)&val.h.eq(5)].all()
for year,k,h,success in [('full',63,1,2),('full',63,5,2),('full',63,22,2),('T2019',63,22,5),('full',5,5,0),('T2019',5,5,4)]:
    assert good[~annual&val.branch.eq(year)&val.k.eq(k)&val.h.eq(h)].sum()==success
for row in val[annual&val.h.eq(22)&val.k.eq(63)].itertuples():
    token(row.diagonal-row.model,9)
assert not good[annual&val.h.eq(22)&val.k.eq(22)].any()
assert diag.query('branch=="T2019" and k==63').changed.sum()==12478
for k in (22,63):
    for period in ('full','T2019','full_bez2022'):
        dq=score.loc[(period,22,f'H527_P{k}'),'m17']-old.loc[(period,22,'H525_P22'),'m17']
        assert (dq>0)==(k==63 and period!='T2019')
        token(dq)
f=s.loc[('H527_P63','full',22)]
t=s.loc[('H527_P63','T2019',22)]
assert f.dq<0 and f.rmse>f.rmse0 and f.mae>f.mae0
token(f.dq,5)
for value in [(f.rmse-f.rmse0)*10000,(f.mae-f.mae0)*10000]:
    token(value,3)
for value in [100*(f['mean']/f.mean0-1),100*(f.lrv/f.lrv0-1)]:
    token(value,1)
assert f.fixed==227 and f.new==59 and t.fixed==10 and t.new==12
q=g.loc[g.rule.eq('H527_P63')&g.h.eq(22)]
for period,axis,wins,n in [('full','year',6,9),('full','month',55,108),('full','ticker',16,17),('full','state',3,7),
                           ('T2019','ticker',4,17),('T2019','month',4,12),('T2019','state',2,6)]:
    x=q.loc[q.period.eq(period)&q.axis.eq(axis)].set_index('key').dq
    assert len(x)==n and x.lt(0).sum()==wins,(period,axis,x)
    if period=='full' and axis=='month':
        assert x.idxmin()=='2022-01' and x.idxmax()=='2022-04'
    if period=='T2019' and axis=='ticker':
        assert x.idxmin()=='PHOR' and x.idxmax()=='MTLR'
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_527.csv').set_index(['rule','period','h']).loc[('H527_P63','full',22)]
token(d.p2)
token(d.p2_hln)
token(d.p_boot,4)
assert not errors,errors
print('PASS K530 diagnostics, H525_P22, DEEP, D0 and DM arithmetic')
