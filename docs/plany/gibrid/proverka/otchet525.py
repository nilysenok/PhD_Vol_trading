"""K528 registered claims from independent audits."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_525/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_525/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_525/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_525/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_517/REZ.csv').set_index(['period','h','pravilo'])
diag=pd.read_csv(ROOT/'proverka/early_525/diagnostics.csv')
val=pd.read_csv(ROOT/'proverka/early_525/validation.csv').query('block in ["2016","2018"]').set_index(['block','k','h'],verify_integrity=True)
errors=[]


def token(value,precision=6):
    t=f'{abs(value):.{precision}f}'.replace('.',',')
    if t not in text:errors.append((value,t))


for year,k in [('2016',22),('2018',22),('2018',5)]:
    q=val.loc[(year,k,22)]
    assert q.control>q.model
    token(q.control-q.model)
q=diag.query('branch=="T2019" and k==22')
assert q.changed.sum()==12478 and q.available.sum()==12478
assert diag.query('k==63').n.sum()<diag.query('k==22').n.sum()
for period in ('full','T2019','full_bez2022'):
    if period!='full_bez2022':
        for h in (1,5,22):
            dq=score.loc[(period,h,'H525_P22'),'m17']-old.loc[(period,h,'H517_P22'),'m17']
            assert (dq>0)==(period=='T2019' and h==22)
            token(dq)
    dq=score.loc[(period,22,'H525_P5'),'m17']-old.loc[(period,22,'H517_P22'),'m17']
    assert (dq<0)==(period=='T2019')
    token(dq)
f=s.loc[('H525_P22','full',22)]
t=s.loc[('H525_P22','T2019',22)]
other=s.loc[('H525_P5','full',22)]
assert f.dq<0 and f.rmse>f.rmse0 and f.mae>f.mae0 and other.rmse>other.rmse0
token(f.dq,5)
for value in [(f.rmse-f.rmse0)*10000,(f.mae-f.mae0)*10000,(other.rmse-other.rmse0)*10000]:
    token(value,3)
assert round(100*(f['mean']/f.mean0-1))==6 and round(100*(f.lrv/f.lrv0-1))==25
assert f.fixed==228 and f.new==60 and t.fixed==10 and t.new==12
q=g.loc[g.rule.eq('H525_P22')&g.h.eq(22)]
for period,axis,wins,n in [('full','year',6,9),('full','month',55,108),('full','ticker',16,17),('full','state',3,7),
                           ('T2019','ticker',4,17),('T2019','month',4,12),('T2019','state',2,6)]:
    x=q.loc[q.period.eq(period)&q.axis.eq(axis)].set_index('key').dq
    assert len(x)==n and x.lt(0).sum()==wins,(period,axis,x)
    if period=='full' and axis=='month':
        assert x.idxmin()=='2022-01' and x.idxmax()=='2022-04'
    if period=='T2019' and axis=='ticker':
        assert x.idxmin()=='PHOR' and x.idxmax()=='MTLR'
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_525.csv').set_index(['rule','period','h']).loc[('H525_P22','full',22)]
token(d.p2)
token(d.p2_hln)
token(d.p_boot,4)
assert not errors,errors
print('PASS K528 diagnostics, H517_P22, DEEP, D0 and DM arithmetic')
