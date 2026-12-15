from pathlib import Path
import pandas as pd
root=Path(__file__).parent
d=root.parent/'deep_568'
text=(d/'ANALIZ.md').read_text()
def num(y,k=6):
    token=f'{abs(y):.{k}f}'.replace('.',',')
    assert token in text,token
    print(token,end=' ')
for name in ['GROUPS','DELTA_GROUPS']:
    g=pd.read_csv(d/f'{name}.csv').query("h==22 and rule=='H568_P22'")
    wins=g[g.dq<0].groupby(['period','axis']).size()
    v=g.set_index(['period','key','axis'])
    if name=='GROUPS':
        assert wins['T2019','month']==3 and wins['T2019','ticker']==4
        assert (g.query("period=='T2019' and axis=='shock'").dq>0).all()
        for key in ['many','rest']:num(v.loc[('full',key,'shock'),'dq'])
        num(v.loc[('T2019','rest','shock'),'dq'])
        num(v.loc[('full','up','direction'),'dq']);num(v.loc[('full','up','direction'),'dmse'],9)
    else:
        assert [wins['full',x] for x in ('year','month','state','ticker')]==[6,65,4,13]
        assert [wins['T2019',x] for x in ('month','state','ticker')]==[8,4,10]
        assert len(g.query("period=='T2019' and axis=='state'"))==6
        num(v.loc[('full','2022-01','month'),'dq'])
        for key,axis in [('rest','shock'),('single','shock'),('MTLR','ticker'),('RTKM','ticker'),('2019-12','month')]:
            num(v.loc[('T2019',key,axis),'dq'])
s=pd.read_csv(d/'SUMMARY.csv').query("h==22 and rule=='H568_P22' and period=='full'").iloc[0]
num(s.dq)
for key in ('mae','rmse'):num(1e4*(s[key]-s[key+'0']),3)
num(s['mean']/s.mean0,3);num(s.lrv/s.lrv0,3)
dm=pd.read_csv(root/'D0_568/SUMMARY_568.csv').query("h==22 and rule=='H568_P22' and period=='full'").iloc[0]
num(dm.p2);num(dm.p2_hln);num(dm.p_boot,4)
def scores(n):
    return pd.read_csv(root.parent/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo']).m17
a,b=scores(568),scores(567)
for p,h in [('full',22),('full_bez2022',22),('full',5),('full_bez2022',5),('T2019',22)]:
    num(a[p,h,'H568_P22']-b[p,h,'H567_P22'])
assert 0<a['T2019',5,'H568_P5']-b['T2019',5,'H567_P22']<.5e-6
def external(f):
    df=pd.read_csv(root/f'early_568/{f}.csv')
    return df[df.block.str.len().eq(4)].set_index(['branch','h','k'])
v=external('validation');c=external('calibration')
for branch,counts in [('full',(3317,95,2716)),('T2019',(3242,40,2629))]:
    w=c.loc[branch,22,5]
    assert (w.n,w.s_count,w.k_count)==counts
    if branch=='T2019':
        num(w.s_count/w.n,5);num(w.ps,5)
    z=v.loc[branch,22,22]
    num(z.diagonal-z.model)
    assert z.diagonal>z.model and v.loc[(branch,22,5),'model']>v.loc[(branch,22,5),'diagonal']
    assert v.loc[(branch,1,22),'model']==v.loc[(branch,1,22),'diagonal']
    for k in (5,22):
        w=c.loc[branch,22,k]
        assert w.brier>w.brier_t
    num(w.brier_t);num(w.brier)
z=v.xs((22,63),level=['h','k'])
assert (z.model-z.diagonal).prod()<0
print('PASS quantitative claims ANALIZ 568')
