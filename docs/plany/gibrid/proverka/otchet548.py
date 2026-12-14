"""Registered K551 narrative from independently checked aggregates only."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_548/ANALIZ.md').read_text().replace('−','-')
score=pd.read_csv(ROOT/'krug_548/REZ.csv').set_index(['period','h','pravilo'])
oldscore=pd.read_csv(ROOT/'krug_547/REZ.csv').set_index(['period','h','pravilo'])
summary=pd.read_csv(ROOT/'deep_548/SUMMARY.csv').set_index(['rule','period','h'])
groups=pd.read_csv(ROOT/'deep_548/DELTA_GROUPS.csv',dtype={'key':str})


def token(x,precision):
    value=f'{x:.{precision}f}'.replace('.',',');assert value in text,(value,precision)


v=pd.read_csv(ROOT/'proverka/early_548/validation.csv',dtype={'block':str})
p=pd.read_csv(ROOT/'proverka/early_548/decomposition.csv').set_index(['branch','h','rule']).sort_index()
previous=pd.read_csv(ROOT/'early_547/validation.csv',dtype={'block':str}).query('k==63').set_index(['branch','block','h']).sort_index()
for branch,year in [('full','2016'),('T2019','2018')]:
    q=v[v.branch.eq(branch)&v.block.eq(year)&v.h.eq(22)]
    assert len(q)==3 and q.model.gt(q.diagonal).all()
    token((q.diagonal-q.v0).iloc[0],6)
    for key in ('I','P22'):token(p.loc[(branch,22,key),'personal'],6)
    if branch=='T2019':token(p.loc[(branch,22,'I'),'market']-p.loc[(branch,22,'P22'),'market'],6)
    wins=[]
    for h in (1,5,22):
        for k in (5,22,63):
            q=v[v.branch.eq(branch)&v.h.eq(h)&v.k.eq(k)&v.block.ne(year)]
            other=previous.loc[[(branch,b,h) for b in q.block],'model'].to_numpy()
            count=((q.model<q.control)&(q.model<q.v0)&(q.model<q.diagonal)&(q.model<other)).sum()
            wins.append(int(count))
    assert max(wins)==(0 if branch=='full' else 1)
for period in ('full','T2019'):
    for h in (1,5):
        assert all(score.loc[(period,h,f'H548_P{k}'),'m17']>oldscore.loc[(period,h,'H547_P63'),'m17'] for k in (5,22,63))
rule='H548_P63';q=groups[groups.rule.eq(rule)&groups.h.eq(22)]
for period in ('full','T2019'):
    d=score.loc[(period,22,rule),'m17']-oldscore.loc[(period,22,'H547_P63'),'m17']
    token(abs(d),6)
    z=q[q.period.eq(period)]
    if period=='full':
        for axis,count in [('month',68),('year',4),('ticker',6)]:assert z[z.axis.eq(axis)].dq.lt(0).sum()==count
        for axis,key in [('year','2022'),('month','2022-01'),('shock','rest'),('shock','many')]:token(z.loc[z.axis.eq(axis)&z.key.eq(key),'dq'].item(),6)
    else:
        assert z[z.axis.eq('month')].dq.lt(0).sum()==6 and z[z.axis.eq('ticker')].dq.lt(0).sum()==8
        shock=z[z.axis.eq('shock')];assert len(shock)==4 and shock.dq.lt(0).all()
        for axis,key in [('ticker','HYDR'),('state','0')]:token(-z.loc[z.axis.eq(axis)&z.key.eq(key),'dq'].item(),6)
d=score.loc[('full_bez2022',22,rule),'m17']-oldscore.loc[('full_bez2022',22,'H547_P63'),'m17'];assert d<0;token(-d,6)
f=summary.loc[(rule,'full',22)];t=summary.loc[(rule,'T2019',22)]
assert f.dq<0 and t.dq>0;token(-f.dq,6);token(t.dq,6)
for x in (f.rmse0,f.rmse,f.mae0,f.mae):token(x,6)
assert f.fixed==148 and f.new==117 and t.fixed==3 and t.new==19
for x in (100*(f['mean']/f.mean0-1),100*(f.lrv/f.lrv0-1)):token(x,2)
for x in (f.dm0,f.dm):token(x,3)
assert f.dm<f.dm0
token(t.rmse-t.rmse0,8);token(t.mae0-t.mae,8)
print('PASS K551 ANALIZ: early C/D/U/personal, quarters,548-vs547 groups and548P63-vs152 QLIKE/RMSE/MAE/tails/DM; no new cuts')
