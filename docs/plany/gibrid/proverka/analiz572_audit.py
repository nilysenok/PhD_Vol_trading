"""Only registered scalar and group aggregates mentioned in ANALIZ572."""
from pathlib import Path
import hashlib
import pandas as pd
R=Path(__file__).resolve().parents[1]

def main():
    p=R/'deep_572/ANALIZ.md';text=p.read_text();line=' '.join(text.split())
    def token(v,d=6):
        x=f'{abs(v):.{d}f}'.replace('.',',')
        assert x in text,x
    v=pd.read_csv(R/'proverka/early_572/validation.csv').set_index(['branch','block','h','k'])
    c=pd.read_csv(R/'proverka/early_572/calibration.csv').set_index(['branch','block','h','k'])
    parts=pd.read_csv(R/'proverka/early_572/decomposition.csv').set_index(['branch','h','rule'])
    diagnostics=pd.read_csv(R/'proverka/early_572/diagnostics.csv')
    admit=pd.read_csv(R/'proverka/ADMISSION_572.csv').set_index(['branch','h','k'])
    for branch,year in [('full','2016'),('T2019','2018')]:
        for k in (5,22,63):
            q=v.loc[(branch,year,22,k)];token(q.model-q.diagonal)
            assert parts.loc[(branch,22,f'P{k}'),'personal']>parts.loc[(branch,22,'I'),'personal']
        q=c.loc[(branch,year,22,22)];token(q.brier-q.brier_t)
    assert tuple(c.loc[('full','2016',22,22),['s_count','n']])==(56,3507)
    assert tuple(c.loc[('T2019','2018',22,22),['s_count','n']])==(78,3698)
    assert diagnostics.query('h==22 and k==22').groupby('branch').better_t.sum().to_dict()=={'T2019':9,'full':8}
    assert admit.loc[('T2019',1,5),'ok'] and admit.loc[('T2019',1,5),'quarters']==0
    assert not admit['pass'].any()
    scores={n:pd.read_csv(R/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo']).m17 for n in (152,571,572)}
    d=pd.read_csv(R/'deep_572/DELTA_GROUPS.csv',dtype={'key':str});d=d[d.rule.eq('H572_P22')&d.h.eq(22)]
    for period in ('full','T2019','full_bez2022'):
        token(scores[572].loc[(period,22,'H572_P22')]-scores[571].loc[(period,22,'H571_P22')])
    for per,expected in [('full',{'year':4,'month':50,'state':5,'ticker':9}),('T2019',{'month':4,'state':1,'ticker':9})]:
        for axis,count in expected.items():assert int(d[d.period.eq(per)&d.axis.eq(axis)].dq.lt(0).sum())==count
    for per,axis,key in [('full','month','2022-01'),('T2019','month','2019-03'),('T2019','ticker','IRAO'),('T2019','shock','single')]:
        q=d[d.period.eq(per)&d.axis.eq(axis)&d.key.eq(key)];assert len(q)==1;token(q.dq.item())
    group=pd.read_csv(R/'deep_572/GROUPS.csv',dtype={'key':str})
    g=group[group.rule.eq('H572_P22')&group.h.eq(22)].set_index(['period','axis','key'])
    for per,axis,key in [('full','shock','many'),('full','shock','rest'),('full','direction','up')]:token(g.loc[(per,axis,key),'dq'])
    token(g.loc[('full','direction','up'),'dmse'],9)
    t=g.loc['T2019'].xs('shock');assert t.dq.lt(0).sum()==1 and t.loc['many','dq']<0 and t.loc['many','n']==6
    s=pd.read_csv(R/'deep_572/SUMMARY.csv').set_index(['rule','period','h']).loc[('H572_P22','full',22)]
    token((s.rmse-s.rmse0)*1e4,3);token((s.mae-s.mae0)*1e4,3)
    token(s['mean']/s.mean0,5);token(s.lrv/s.lrv0,5)
    q=pd.read_csv(R/'g006/significance/r572/summary.csv').set_index(['rule','period','h']).loc[('H572_P22','full',22)]
    token(q.p2);token(q.p2_hln);token(q.p_boot,4)
    token(scores[572].loc[('T2019',22,'H572_P22')]-scores[152].loc[('T2019',22,'H152_P22')],5)
    joint=pd.read_csv(R/'deep_572/JOINT.csv').set_index(['k','period','h'])
    for k in (5,22,63):
        best=scores[152].loc[('T2019',22,'H152_P22')]-joint.loc[(k,'T2019',22),'oracle'];token(best);assert best>.310
    token(joint.loc[(5,'T2019',22),'c13'],4)
    assert 'разбиения складывать нельзя' in line and 'дискретного выбора' in line
    assert 'Эталон равномерного расположения выходов не гарантирует' in line
    assert 'До вердикта предварительно' in line
    print('PASS572 ANALIZ all registered early/final/delta/Brier/support/admission/DM/JOINT numbers and limits;sha256',hashlib.sha256(p.read_bytes()).hexdigest())
if __name__=='__main__':main()
