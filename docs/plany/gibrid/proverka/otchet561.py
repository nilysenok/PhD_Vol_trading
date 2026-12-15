"""K564 scientific narrative: only previously registered aggregate exports."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1];text=(R/'deep_561/ANALIZ.md').read_text()
ISSUES=[]
def token(value,digits):
    value=f'{value:.{digits}f}'.replace('.',',').replace('-','−')
    if value not in text.replace('-','−'):ISSUES.append(value)

def main():
    v=pd.read_csv(R/'proverka/early_561/validation.csv').set_index(['branch','block','h','k'])
    old=pd.read_csv(R/'proverka/early_560/validation.csv').set_index(['branch','block','h','k'])
    wins=v.model.lt(v.control)&v.model.lt(v.v0)&v.model.lt(v.diagonal)&v.model.lt(v.unbounded)&v.model.lt(old.model)
    assert len(v)==162 and not wins.any()
    d=pd.read_csv(R/'proverka/early_561/decomposition.csv').set_index(['branch','h','rule'])
    diag=pd.read_csv(R/'proverka/early_561/diagnostics.csv')
    for branch,year,floors in [('full','2016',[300,132,173]),('T2019','2018',[110,34,45])]:
        token(v.loc[(branch,year,22,22),'model'],6)
        for k,floor in zip([5,22,63],floors):
            assert d.loc[(branch,22,f'P{k}'),'personal']>d.loc[(branch,22,'I'),'personal']
            q=diag[diag.branch.eq(branch)&diag.h.eq(22)&diag.k.eq(k)]
            assert q.floor_P.sum()==floor and len(q)==17
        assert diag[diag.branch.eq(branch)].groupby(['h','k']).changed.apply(lambda x:(x>0).sum()).eq(17).all()
    delta=pd.read_csv(R/'deep_561/DELTA_GROUPS.csv',dtype={'key':str})
    score=pd.read_csv(R/'krug_561/REZ.csv').set_index(['period','h','pravilo']);prev=pd.read_csv(R/'krug_560/REZ.csv').set_index(['period','h','pravilo'])
    for period in ['full','T2019','full_bez2022']:token(abs(score.loc[(period,22,'H561_P22'),'m17']-prev.loc[(period,22,'H560_P22'),'m17']),6)
    token(score.loc[('T2019',22,'H561_P22'),'m17']-.310,6)
    for period in ['full','T2019']:
        q=delta[delta.period.eq(period)&delta.h.eq(22)&delta.rule.eq('H561_P22')].set_index(['axis','key'])
        for axis,n in ({'ticker':11,'month':5} if period=='T2019' else {'ticker':4,'month':48,'year':4,'state':5}).items():assert q.xs(axis).dq.lt(0).sum()==n
        targets=[('month','2019-12'),('ticker','MTLR'),('ticker','AFLT'),('shock','few'),('shock','rest'),('state','0')] if period=='T2019' else [('year','2022'),('month','2022-01'),('month','2022-04'),('shock','many'),('shock','rest')]
        for ix in targets:token(q.loc[ix,'dq'],6)
    summary=pd.read_csv(R/'deep_561/SUMMARY.csv').set_index(['rule','period','h']);s=summary.loc[('H561_P22','full',22)]
    for c in ['gain','harm','rmse0','rmse','mae0','mae']:token(s[c],6)
    token(s.dm0,3);token(s.dm,3);token(s.lrv0*1e5,3);token(s.lrv*1e5,3)
    dm=pd.read_csv(R/'krug_561/ZNACH.csv').set_index(['period','h','pravilo']);token(dm.loc[('full',22,'H561_P22'),'p2'],6)
    assert 'Никакой вариант не принят' in text and 'предварительные' in text
    assert not ISSUES,ISSUES
    print('PASS561 ANALIZ registered early criteria/floors, matched groups/years/months,baseline RMSE/MAE,DM variance/statistic/p; provisional status remains explicit')
if __name__=='__main__':main()
