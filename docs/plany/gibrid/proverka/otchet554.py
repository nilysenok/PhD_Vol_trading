"""Audit only registered K557 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_554/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_554/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_554/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_554/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_553/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)


f='full';t='T2019';name='H554_P63'
stats=pd.read_csv(ROOT/'proverka/SUPPORT_554.csv')
for h,m in zip([1,5,22],[20577,20581,20376]):
    mask=stats.h.eq(h)
    a=stats[mask&stats.period.eq(t)]
    assert a.n.sum()==4284 and a.grid.sum()==2261 and a.active.sum()==1989 and a.dates.tolist()==[0,31,41,45]
    assert stats[mask&stats.period.eq(f)].active.sum()==m
g=pd.read_csv(ROOT/'deep_554/DELTA_GROUPS.csv',dtype={'key':str})
def axis(p,k):return g[(g.rule==name)&(g.h==22)&(g.period==p)&(g.axis==k)].set_index('key').dq
for p,signs in [(f,[-1,1,1]),(t,[-1,-1,-1]),('full_bez2022',[1,-1,1])]:
    for h,sign in zip([1,5,22],signs):
        v=score.loc[(p,h,name),'m17']-old.loc[(p,h,'H553_P22'),'m17']
        assert v*sign>0;token(abs(v),6)
for p,k,num in [(t,'month',9),(t,'state',3),(t,'ticker',13),(f,'month',56),(f,'ticker',3),(f,'year',4),(f,'state',3)]:
    assert axis(p,k).lt(0).sum()==num
for p,k,num in [(t,'state',6),(f,'state',7),(f,'year',9),(f,'month',108)]:assert len(axis(p,k))==num
assert axis(f,'shock').gt(0).all()
for v in [-axis(t,'ticker')['LSRG'],axis(t,'ticker')['HYDR'],-axis(t,'shock')['rest'],axis(t,'shock')['single'],axis(f,'shock')['many'],axis(f,'year')['2022'],axis(f,'month')['2022-01'],axis(f,'ticker')['MTSS'],-axis(f,'ticker')['MTLR']]:token(v,6)
base=pd.read_csv(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo'])
assert s.loc[name].dq.gt(0).all()
for p in (f,t,'extended','full_bez2022'):
    token(score.loc[(p,22,name),'m17']-base.loc[(p,22,'H152_P22'),'m17'],6)
x=s.loc[name,f,22]
assert x.fixed==175 and x.new==91
for v in (x.rmse0,x.rmse,x.mae0,x.mae):token(v,6)
for v in (x.dm0,x.dm):token(v,3)
for v in (1-x['mean']/x.mean0,x.lrv/x.lrv0-1):token(v*100,2)
r=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_554.csv').set_index(['rule','period','h']).loc[name,f,22]
token(r.p2,6);token(r.p2_hln,6);token(r.p_boot,4)
print('PASS ANALIZ 554 signed changes, support, groups and significance')
