"""K566 narrative bound to registered early and independently audited aggregate CSVs only."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1]
TEXT=(R/'deep_563/ANALIZ.md').read_text().replace('−','-');ISSUES=[]
def token(x,d=6):
    value=f'{x:.{d}f}'.replace('.',',')
    if value not in TEXT:ISSUES.append(value)
def main():
    home=R/'proverka/early_563';v=pd.read_csv(home/'validation.csv').set_index(['branch','block','h','k']);extra=pd.read_csv(home/'extra.csv').set_index(['branch','block','h','k'])
    diag=pd.read_csv(home/'diagnostics.csv');admission=pd.read_csv(R/'proverka/ADMISSION_563.csv')
    assert len(v)==162 and len(extra)==108 and len(admission)==9 and not admission.passed.any()
    assert diag.violations.sum()==2
    for branch in ['full','T2019']:
        d=diag[diag.branch.eq(branch)]
        expected=2 if branch=='full' else 0
        assert d[d.h.eq(1)].violations.sum()==expected
        assert d[d.h.ne(1)].violations.sum()==0 and d[d.h.ne(1)].changed5.sum()==0
        assert d[d.h.eq(1)].changed5.sum()==expected
        for h in [1,5,22]:
            q=d[d.h.eq(h)];assert q.score_p.sum()>q.score_v.sum()
    for branch,year,counts in [('full','2016',(215,158,50,7)),('T2019','2018',(479,311,161,7))]:
        d=diag[diag.branch.eq(branch)&diag.h.eq(22)]
        assert tuple(int(d[c].sum()) for c in ['tail','common','personal','unknown'])==counts
        for c in ['score_p','score_v']:token(d[c].sum(),5)
        token(d.n_eff.min(),2);token(d.n_eff.median(),2)
        p22=v.loc[(branch,year,22,22)];p63=v.loc[(branch,year,22,63)]
        if year=='2018':token(abs(p22.model-p22.unbounded))
        token(abs(p63.model-p63.unbounded));token(p63.model-extra.loc[(branch,year,22,63),'loss'])
    def scores(n):return pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo']).m17
    score,old,base=scores(563),scores(562),scores(152)
    for period in ['full','full_bez2022','T2019']:
        token(score.loc[(period,22,'H563_P22')]-old.loc[(period,22,'H562_P22')])
    groups=pd.read_csv(R/'deep_563/DELTA_GROUPS.csv',dtype={'key':str})
    for period,counts,targets in [('full',{'ticker':13,'month':61,'year':5,'state':4},[('year','2022'),('month','2022-01'),('shock','many')]),('T2019',{'ticker':9,'month':8},[('month','2019-12'),('ticker','MTLR'),('ticker','SBER'),('shock','few'),('shock','rest')])]:
        q=groups[groups.rule.eq('H563_P22')&groups.h.eq(22)&groups.period.eq(period)].set_index(['axis','key'])
        assert groups.ref.eq('H562_P22').all()
        for axis,count in counts.items():assert q.xs(axis).dq.lt(0).sum()==count,(period,axis,count)
        for key in targets:token(q.loc[key,'dq'])
    summary=pd.read_csv(R/'deep_563/SUMMARY.csv').set_index(['rule','period','h']);q=summary.loc[('H563_P22','full',22)]
    for c in ['gain','harm','rmse0','rmse','mae0','mae']:token(q[c])
    assert q.fixed==236 and q.new==46
    token(q.mean0,8);token(q['mean'],8);token(q.lrv0*1e5,3);token(q.lrv*1e5,3);token(q.dm0,3);token(q.dm,3)
    d0=pd.read_csv(R/'g006/checks/d0/SUMMARY_563.csv').set_index(['rule','h','period']);token(d0.loc[('H563_P22',22,'full'),'p2'])
    for k in [5,22,63]:
        name=f'H563_P{k}';hits=[score.loc[(p,h,name)]<=goal for p,goals in [('full',[.292,.469,.678]),('T2019',[.207,.293,.310])] for h,goal in zip([1,5,22],goals)]
        assert hits==[False,True,True,False,False,False]
    joint=pd.read_csv(R/'deep_563/JOINT.csv').set_index(['k','period','h'])
    for k in [5,22,63]:token(base.loc[('T2019',22,'H152_P22')]-joint.loc[(k,'T2019',22),'oracle'])
    assert 'Не граница для всех смесей' in TEXT and 'Никакого принятия или отбора по p' in TEXT
    assert not ISSUES,ISSUES
    print('PASS563 registered early projection/weighted SSE/support/n_eff,matched groups,baseline metrics,DM/Holm,goals and JOINT scalar-selection bound; all numeric narrative tokens checked')
if __name__=='__main__':main()
