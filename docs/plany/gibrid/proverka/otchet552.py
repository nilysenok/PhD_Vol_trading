"""K552 published narrative from independently checked aggregates only."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_552/ANALIZ.md').read_text().replace('−','-')
score=pd.read_csv(ROOT/'krug_552/REZ.csv').set_index(['period','h','pravilo'])
oldscore=pd.read_csv(ROOT/'krug_551/REZ.csv').set_index(['period','h','pravilo'])
summary=pd.read_csv(ROOT/'deep_552/SUMMARY.csv').set_index(['rule','period','h'])
groups=pd.read_csv(ROOT/'deep_552/DELTA_GROUPS.csv',dtype={'key':str})


missing=[]
def token(x,precision):
    value=f'{x:.{precision}f}'.replace('.',',')
    if value not in text:missing.append((value,precision))


v=pd.read_csv(ROOT/'proverka/early_552/validation.csv',dtype={'block':str})
p=pd.read_csv(ROOT/'proverka/early_552/decomposition.csv').set_index(['branch','h','rule']).sort_index()
d=pd.read_csv(ROOT/'proverka/early_552/diagnostics.csv')
r=pd.read_csv(ROOT/'proverka/early_552/ray.csv').set_index(['branch','h'])
u=pd.read_csv(ROOT/'proverka/early_552/unbounded.csv',dtype={'block':str})
v=v.merge(u,on=['branch','block','h','k'])
for branch,year,quarters,total in [('full','2016',0,4),('T2019','2018',3,12)]:
    z=r.loc[(branch,22)]
    token(z.sse_E,6);token(z.sse_P5,6);assert z.sse_P5<z.sse_E
    q=v[v.branch.eq(branch)&v.block.eq(year)&v.h.eq(22)]
    q5=q[q.k.eq(5)].iloc[0];token(q5.model-q5.diagonal,6);assert q5.model>q5.diagonal
    assert p.loc[(branch,22,'P5'),'personal']<p.loc[(branch,22,'I'),'personal']
    assert p.loc[(branch,22,'P5'),'market']>p.loc[(branch,22,'I'),'market']
    q22=q[q.k.eq(22)].iloc[0];token(q22.model-q22.loss,6)
    if branch=='full':assert q22.loss>q22.control
    else:
        q63=q[q.k.eq(63)].iloc[0]
        for val in (q63.model,q63.loss,z.q_norm):token(val,6)
        assert q63.model>q63.loss and q63.model>z.q_norm
    q=v[v.branch.eq(branch)&v.h.eq(1)&v.k.eq(5)]
    win=q.model.lt(q.control)&q.model.lt(q.v0)&q.model.lt(q.diagonal)&q.model.lt(q.loss)
    assert win[q.block.eq(year)].item() and win[q.block.ne(year)].sum()==quarters and q.block.ne(year).sum()==total
for branch,name,pct in [('full','VTBR',52.1),('T2019','MOEX',40.3)]:
    q=d[d.branch.eq(branch)&d.h.eq(22)&d.k.eq(63)]
    assert q.loc[q.max_share.idxmax(),'ticker']==name
    assert round(q.max_share.max()*100,1)==pct
for h,sign in [(1,-1),(5,1)]:
    for period in ('full','T2019'):
        for k in (5,22,63):
            assert sign*(score.loc[(period,h,f'H552_P{k}'),'m17']-oldscore.loc[(period,h,'H551_P63'),'m17'])>0
rule='H552_P63';z=groups[groups.rule.eq(rule)&groups.h.eq(22)]
for period in ('full','T2019','full_bez2022'):
    token(abs(score.loc[(period,22,rule),'m17']-oldscore.loc[(period,22,'H551_P63'),'m17']),6)
for period,counts in [('full',dict(ticker=10,year=6,month=62,state=3)),('T2019',dict(ticker=8,month=5,state=4))]:
    q=z[z.period.eq(period)]
    for axis,names in counts.items():assert q[q.axis.eq(axis)].dq.lt(0).sum()==names
    if period=='full':
        for key in ('rest','many'):token(q.loc[q.axis.eq('shock')&q.key.eq(key),'dq'].item(),6)
    else:
        for axis,key in [('month','2019-12'),('ticker','MTLR'),('ticker','VTBR')]:token(q.loc[q.axis.eq(axis)&q.key.eq(key),'dq'].item(),6)
f=summary.loc[(rule,'full',22)];t=summary.loc[(rule,'T2019',22)]
assert f.fixed==206 and f.new==67
token(-f.dq,6)
for val in (f.rmse0,f.rmse,f.mae0,f.mae):token(val,6)
for val in (100*(f['mean']/f.mean0-1),100*(f.lrv/f.lrv0-1)):token(val,2)
for val in (f.dm0,f.dm):token(val,3)
assert f.dm<f.dm0;token(pd.read_csv(ROOT/'krug_552/ZNACH.csv').set_index(['period','h','pravilo']).loc[('full',22,rule),'p2'],6)
token(score.loc[('T2019',22,rule),'m17'],6)
assert not missing,missing
print('PASS552 ANALIZ: early four controls/quarters/SSE/QLIKE/weighted concentration, matched551groups and 152loss/tails/RMSE/MAE/DM; no new cuts')
