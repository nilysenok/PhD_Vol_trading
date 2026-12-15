"""K563 report assertions, bound only to independently checked registered aggregates."""
from pathlib import Path
import pandas as pd

R=Path(__file__).resolve().parents[1]
text=(R/'deep_560/ANALIZ.md').read_text()


def token(x,d):
    value=f'{x:.{d}f}'.replace('.',',')
    assert value.replace('-', '−') in text.replace('-', '−'),(value,d)


def main():
    e=R/'proverka/early_560'
    v=pd.read_csv(e/'validation.csv').set_index(['branch','block','h','k'])
    extra=pd.read_csv(e/'extra.csv').set_index(['branch','block','h','k'])
    severity=pd.read_csv(e/'severity.csv')
    for b,y in [('full','2016'),('T2019','2018')]:
        z=v.xs((b,y),level=['branch','block'])
        if b=='full':assert z.model.gt(z.control).all()
        ix=(b,y,22,22);token(v.loc[ix,'model']-extra.loc[ix,'loss'],6)
        ix=(b,y,22,5);assert v.loc[ix,'model']>v.loc[ix,'unbounded']
        s=severity[severity.branch.eq(b)&severity.h.eq(22)&severity.k.eq(63)]
        assert len(s)==17 and s.hits.gt(0).all()
        token(s.size0.mean(),5);token(s.size_p.mean(),5)
        assert s.brier.mean()>s.brier0.mean()
        token(s.false_loss.sum(),3)
    d=pd.read_csv(R/'deep_560/DELTA_GROUPS.csv',dtype={'key':str})
    score=pd.read_csv(R/'krug_560/REZ.csv').set_index(['period','h','pravilo'])
    old=pd.read_csv(R/'krug_559/REZ.csv').set_index(['period','h','pravilo'])
    for k,n in [(5,11),(22,10),(63,9)]:
        q=d[d.period.eq('T2019')&d.h.eq(22)&d.rule.eq(f'H560_P{k}')&d.axis.eq('ticker')]
        assert q.dq.lt(0).sum()==n
    for period in ['full','T2019','full_bez2022']:
        token(abs(score.loc[(period,22,'H560_P22'),'m17']-old.loc[(period,22,'H559_P22'),'m17']),6)
    for period,counts in [('full',{'ticker':4,'year':3,'month':48}),('T2019',{'month':5})]:
        q=d[d.period.eq(period)&d.h.eq(22)&d.rule.eq('H560_P22')]
        for axis,n in counts.items():assert q.loc[q.axis.eq(axis),'dq'].lt(0).sum()==n
        if period=='T2019':
            assert q[q.axis.eq('ticker')].set_index('key').dq.idxmin()=='HYDR'
            q=q.set_index('key');token(abs(q.loc['2019-12','dq']),7)
            token(abs(q.loc['few','dq']),6);token(q.loc['rest','dq'],6)
    s=pd.read_csv(R/'deep_560/SUMMARY.csv').set_index(['rule','period','h'])
    q=s.loc[('H560_P22','full',22)]
    for x in [-q.dq,q.gain,q.harm]:token(x,6)
    token(1e4*(q.rmse-q.rmse0),3);token(1e4*(q.mae-q.mae0),3)
    token(100*(q['mean']/q.mean0-1),2);token(100*(q.lrv/q.lrv0-1),2)
    token(q.dm0,3);token(q.dm,3)
    z=s.loc[('H560_P22','T2019',22)];token(z.dq,5)
    groups=pd.read_csv(R/'deep_560/GROUPS.csv',dtype={'key':str})
    z=groups[groups.rule.eq('H560_P22')&groups.period.eq('T2019')&groups.h.eq(22)]
    assert z.loc[z.axis.eq('ticker'),'dq'].lt(0).sum()==3
    assert z.loc[z.axis.eq('month'),'dq'].lt(0).sum()==2
    d0=pd.read_csv(R/'g006/checks/d0/SUMMARY_560.csv').set_index(['rule','h','period'])
    z=d0.loc[('H560_P22',22,'full')]
    token(z.p2,6);token(z.p2_hln,6);token(z.p_boot,4)
    print('PASS560 ANALIZ early severity/size/Brier/false loss; matched groups,baseline errors,DM-HLN-bootstrap;no new diagnostics')


if __name__=='__main__':main()
