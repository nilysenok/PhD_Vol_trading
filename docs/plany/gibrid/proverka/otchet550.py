"""Audit only registered K553 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_550/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_550/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_550/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_550/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_549/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)


e=ROOT/'proverka/early_550'
a=pd.read_csv(e/'diagnostics.csv').query('h==22 and k==22')
d=pd.read_csv(e/'validation.csv')
b=d.query('h==22 and k==22 and block in ["2016","2018"]')
r=pd.read_csv(e/'transfer.csv').query('h==22 and k==22')
u=pd.read_csv(e/'decomposition.csv').query('h==22 and rule in ["P22","P63"]')
assert not (d.block.str.len().eq(4)&d.model.lt(d[['control','v0','diagonal']].min(axis=1))).any()
for name,count,reordered,n in [('full',2,2708,3910),('T2019',4,2804,3944)]:
    z=a[a.branch==name];assert z.reordered.sum()==reordered and z.available.sum()==n and (z.j!=z.common).sum()==count
    val=b[b.branch==name].iloc[0]
    for v in [val.diagonal,val.model,r[r.branch==name].m17.mean()-val.model]:token(v,6)
    for row in u[u.branch==name].itertuples():
        token(row.personal,6)
        if name=='T2019':token(row.market,6)
g=pd.read_csv(ROOT/'deep_550/DELTA_GROUPS.csv',dtype={'key':str})
def group(k,p,axis):
    return g[(g.rule=='H550_P'+str(k))&(g.period==p)&(g.h==22)&(g.axis==axis)].set_index('key').dq
def effect(k,p,h,sign):
    v=score.loc[(p,h,'H550_P'+str(k)),'m17']-old.loc[(p,h,'H549_P5'),'m17']
    assert v*sign>0
    token(abs(v),6)
f='full';t='T2019'
for k in (5,63):
    effect(k,t,22,-1);effect(k,f,22,1)
effect(63,'full_bez2022',22,1)
for p in (f,t):
    for h in (1,5):effect(63,p,h,-1)
assert group(5,t,'ticker').lt(0).sum()==12
for p,axis,n in [(t,'ticker',10),(t,'month',8),(t,'state',4),(f,'year',2),(f,'month',50),(f,'ticker',8)]:assert group(63,p,axis).lt(0).sum()==n
assert len(group(63,t,'state'))==6
for v in [-group(63,t,'month')['2019-04'],-group(63,t,'ticker')['LKOH'],group(63,t,'ticker')['LSRG'],-group(63,f,'shock')['many'],group(63,f,'shock')['rest']]:token(v,6)
x=s.loc[('H550_P63',f,22)];y=s.loc[('H550_P63',t,22)]
for v in (-x.dq,y.dq,x.rmse0,x.rmse,x.mae0,x.mae):token(v,6)
assert (x.fixed,x.new,y.fixed,y.new)==(217,53,9,15)
for v in (x.dm0,x.dm):token(v,3)
for v in (x['mean']/x.mean0,x.lrv/x.lrv0):token(100*(v-1),2)
print('PASS 550 ANALIZ early, groups, signed effects, p and DM interpretation')
