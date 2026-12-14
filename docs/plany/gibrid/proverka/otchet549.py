"""K552 published narrative from independently checked aggregates only."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_549/ANALIZ.md').read_text().replace('−','-')
score=pd.read_csv(ROOT/'krug_549/REZ.csv').set_index(['period','h','pravilo'])
oldscore=pd.read_csv(ROOT/'krug_548/REZ.csv').set_index(['period','h','pravilo'])
summary=pd.read_csv(ROOT/'deep_549/SUMMARY.csv').set_index(['rule','period','h'])
groups=pd.read_csv(ROOT/'deep_549/DELTA_GROUPS.csv',dtype={'key':str})


missing=[]
def token(x,precision):
    value=f'{x:.{precision}f}'.replace('.',',')
    if value not in text:missing.append((value,precision))


v=pd.read_csv(ROOT/'proverka/early_549/validation.csv',dtype={'block':str})
p=pd.read_csv(ROOT/'proverka/early_549/decomposition.csv').set_index(['branch','h','rule']).sort_index()
d=pd.read_csv(ROOT/'proverka/early_549/diagnostics.csv')
for branch,year,changes,names in [('full','2016',162,15),('T2019','2018',169,11)]:
    for key in ('I','P63'):
        for col in ('market','personal'):token(p.loc[(branch,22,key),col],6)
    delta=p.loc[(branch,22,'P5'),'personal']-p.loc[(branch,22,'I'),'personal'];token(abs(delta),6)
    assert (delta<0)==(branch=='full')
    z=d[d.branch.eq(branch)&d.h.eq(22)&d.k.eq(22)]
    assert z.changed.sum()==changes and z.changed.gt(0).sum()==names
    q=v[v.branch.eq(branch)&v.block.eq(year)&v.h.eq(22)&v.k.eq(5)].iloc[0];token(q.v0-q.control,6)
    counts=[]
    for h in (1,5,22):
        for k in (5,22,63):
            q=v[v.branch.eq(branch)&v.h.eq(h)&v.k.eq(k)&v.block.ne(year)]
            counts.append(int((q.model.lt(q.control)&q.model.lt(q.v0)&q.model.lt(q.diagonal)).sum()))
    assert max(counts)==1
for h in (1,5,22):
    for k in (5,22,63):
        name=f'H549_P{k}'
        assert score.loc[('T2019',h,name),'m17']>oldscore.loc[('T2019',h,'H548_P63'),'m17']
        assert score.loc[('full_bez2022',h,name),'m17']>oldscore.loc[('full_bez2022',h,'H548_P63'),'m17']
assert min(score.loc[('full',1,f'H549_P{k}'),'m17']-oldscore.loc[('full',1,'H548_P63'),'m17'] for k in (5,22,63))>=.0067
rule='H549_P5';z=groups[groups.rule.eq(rule)&groups.h.eq(22)]
for period in ('full','T2019','full_bez2022'):
    delta=score.loc[(period,22,rule),'m17']-oldscore.loc[(period,22,'H548_P63'),'m17'];token(abs(delta),6)
for period,counts in [('full',dict(ticker=12,year=4,month=36)),('T2019',dict(ticker=4,month=4))]:
    q=z[z.period.eq(period)]
    for axis,names in counts.items():assert q[q.axis.eq(axis)].dq.lt(0).sum()==names
    if period=='full':
        for axis,key,sign in [('month','2022-01',-1),('shock','many',-1),('shock','rest',1)]:token(sign*q.loc[q.axis.eq(axis)&q.key.eq(key),'dq'].item(),6)
    else:token(q.loc[q.axis.eq('shock')&q.key.eq('rest'),'dq'].item(),6)
f=summary.loc[(rule,'full',22)];t=summary.loc[(rule,'T2019',22)]
assert f.fixed==229 and f.new==63 and t.fixed==8 and t.new==16
assert f.dq<0 and t.dq>0;token(-f.dq,6);token(t.dq,6)
for x in (f.rmse0,f.rmse,f.mae0,f.mae):token(x,6)
for x in (100*(f['mean']/f.mean0-1),100*(f.lrv/f.lrv0-1)):token(x,2)
for x in (f.dm0,f.dm):token(x,3)
assert f.dm<f.dm0
assert not missing,missing
print('PASS K552 ANALIZ: early stages/choice counts/quarters,three periods vs548P63,registered groups and P5-vs152 QLIKE/RMSE/MAE/tails/DM; no new cuts')
