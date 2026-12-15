"""Registered K576 report scalar/group statements, without new panel slices."""
from pathlib import Path
import hashlib
import pandas as pd
R=Path(__file__).resolve().parents[1]

def main():
    p=R/'deep_573/ANALIZ.md';text=p.read_text();line=' '.join(text.split())
    def token(v,d=6):
        x=f'{abs(v):.{d}f}'.replace('.',',');assert x in text,x
    v=pd.read_csv(R/'proverka/early_573/validation.csv').set_index(['branch','block','h','k'])
    parts=pd.read_csv(R/'proverka/early_573/decomposition.csv').set_index(['branch','h','rule'])
    a=pd.read_csv(R/'proverka/ADMISSION_573.csv');assert not a.passed.any()
    for branch,year in [('full','2016'),('T2019','2018')]:
        q=v.loc[(branch,year,22,5)]
        if branch=='full':token(q.model-q.v0)
        else:token(parts.loc[(branch,22,'P5'),'personal']-parts.loc[(branch,22,'I'),'personal'])
        token(parts.loc[(branch,22,'P5'),'market']-parts.loc[(branch,22,'I'),'market'])
        assert q.model<q.unbounded
        assert (q.model<q.diagonal)==(branch=='T2019')
    q=v.loc[('full','2016',22,5)];token(q.unbounded-q.model);token(q.model-q.diagonal)
    scores={n:pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo']).m17 for n in (152,572,573)}
    goal={'full':{1:.292,5:.469,22:.678},'T2019':{1:.207,5:.293,22:.310}}
    for k in (5,22,63):
        hits=[scores[573].loc[(per,h,f'H573_P{k}')]<={('full',1):.292,('full',5):.469,('full',22):.678,('T2019',1):.207,('T2019',5):.293,('T2019',22):.310}[per,h] for per in ('full','T2019') for h in (1,5,22)]
        assert hits==[False,True,True,False,False,False]
    group=pd.read_csv(R/'deep_573/GROUPS.csv',dtype={'key':str});g=group[group.rule.eq('H573_P22')&group.h.eq(22)]
    gg=g.set_index(['period','axis','key'])
    for axis,key in [('month','2019-12'),('ticker','MTLR'),('ticker','SBER'),('shock','rest')]:token(gg.loc[('T2019',axis,key),'dq'])
    total=scores[573].loc[('T2019',22,'H573_P22')]-scores[152].loc[('T2019',22,'H152_P22')]
    token(total);assert total<0
    december=gg.loc[('T2019','month','2019-12'),'dq'];token(total-december)
    assert (total-december)>0
    assert int(g[g.period.eq('T2019')&g.axis.eq('ticker')].dq.lt(0).sum())==8
    assert int(g[g.period.eq('T2019')&g.axis.eq('month')].dq.lt(0).sum())==5
    d=pd.read_csv(R/'deep_573/DELTA_GROUPS.csv',dtype={'key':str});d=d[d.rule.eq('H573_P22')&d.h.eq(22)]
    token(scores[573].loc[('T2019',22,'H573_P22')]-scores[572].loc[('T2019',22,'H572_P22')])
    token(d[d.period.eq('T2019')&d.axis.eq('month')&d.key.eq('2019-12')].dq.item())
    assert int(d[d.period.eq('T2019')&d.axis.eq('ticker')].dq.lt(0).sum())==9
    token(scores[573].loc[('T2019',1,'H573_P22')]-scores[572].loc[('T2019',1,'H572_P22')])
    shock=g[g.period.eq('T2019')&g.axis.eq('shock')].set_index('key')
    assert shock.loc['rest','dq']>0 and shock.drop('rest').dq.sum()<0
    assert shock.loc['rest','dmae']+shock.drop('rest').dmae.sum()>0
    assert shock.loc['rest','dmse']+shock.drop('rest').dmse.sum()<0
    s=pd.read_csv(R/'deep_573/SUMMARY.csv').set_index(['rule','period','h'])
    q=s.loc[('H573_P22','T2019',22)];token((q.rmse-q.rmse0)*1e4,5);token((q.mae-q.mae0)*1e4,5)
    for axis,count in [('ticker',10),('month',46),('year',5)]:assert int(g[g.period.eq('full')&g.axis.eq(axis)].dq.lt(0).sum())==count
    years=g[g.period.eq('full')&g.axis.eq('year')].set_index('key');assert years.dq.idxmin()=='2022' and years.dq.idxmax()=='2020'
    token(scores[573].loc[('full_bez2022',22,'H573_P22')]);token(scores[152].loc[('full_bez2022',22,'H152_P22')])
    q=s.loc[('H573_P22','full',22)];token(q['mean']/q.mean0,5);token(q.lrv/q.lrv0,5)
    q=pd.read_csv(R/'g006/significance/r573/summary.csv').set_index(['rule','period','h']).loc[('H573_P22','full',22)]
    token(q.p2);token(q.p2_hln);token(q.p_boot,4)
    assert 'даже при постоянном x' in line.lower() and 'не измеряет чистый эффект признака' in line
    assert 'суммировать эти объяснения нельзя' in line and 'Диагностические группы используют исход' in line
    note=(R/'krug_573/STOP_BENCH.md').read_text()
    assert 'exit status 2' in note and 'range(93,573)' in note and '573–575' in note
    assert 'новых правил не открывает' in note
    print('PASS573 ANALIZ all registered early/final/deltas/groups/DM numbers and limits;STOP_BENCH documented as CLI-only interruption;sha256',hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':main()
