"""K565. Verify only published, independently checked aggregates, no extra diagnostics."""
from pathlib import Path
import pandas as pd

home=Path(__file__).resolve().parent
r=home.parent
text=(r/'deep_562/ANALIZ.md').read_text().replace('−','-')
def check(x,target,d=6):
    fmt=f'{x:.{d}f}'
    assert fmt==target and fmt.replace('.',',') in text,(x,target)
def rez(j):
    return pd.read_csv(r/f'krug_{j}/REZ.csv').set_index(['period','h','pravilo']).m17
v=pd.read_csv(home/'early_562/validation.csv').set_index(['branch','block','h','k'])
a=pd.read_csv(home/'ADMISSION_562.csv')
assert not a.passed.any() and a.full_quarters.eq(0).all()
assert a.filter(regex='changed').eq(17).all().all()
assert len(v)==162
d=pd.read_csv(home/'early_562/diagnostics.csv')
assert d.filter(regex='max_').lt(1).all().all()
for b,y,loss,t,v0,t5,v63 in [('full','2016','0.436170','0.000173','-0.000090','0.000184','0.001836'),
                            ('T2019','2018','0.475207','-0.000053','0.000028','-0.000054','0.000148')]:
    rows=v.xs((b,y),level=['branch','block'])
    assert ((rows.model-rows.control)*(1 if y=='2016' else -1)>0).all()
    z=rows.loc[(22,22)]
    check(z.model,loss);check(z.model-z.diagonal,t);check(z.model-z.unbounded,v0)
    z=rows.loc[(22,5)];check(z.model-z.diagonal,t5)
    z=rows.loc[(22,63)];check(z.model-z.unbounded,v63)
    assert (d.loc[(d.branch==b)&(d.h==22)&(d.k==63),'beta']>0).sum()==9
print('Early PASS')
s=rez(562);old=rez(561)
def delta(p,k,h=22):return s[p,h,f'H562_P{k}']-old[p,h,'H561_P22']
check(delta('full',22),'-0.003144');check(delta('full_bez2022',22),'-0.001229')
check(delta('T2019',22),'-0.000067');check(-delta('T2019',63),'0.002621')
assert all(delta('T2019',22,h)>0 for h in (1,5))
d=pd.read_csv(r/'deep_562/DELTA_GROUPS.csv',dtype={'key':str})
def group(p,k,counts,targets):
    m=d[(d.period==p)&(d.h==22)&(d.rule==f'H562_P{k}')]
    assert m.ref.eq('H561_P22').all()
    for ax,n in counts.items():
        col=m[m.axis==ax].dq
        assert col.lt(0).sum()==n,(ax,n)
        if ax=='state':assert len(col)==(7 if p=='full' else 6)
    for key,t in targets.items():check(m[m.key==key].dq.item(),t)
group('full',22,dict(year=5,month=42,ticker=10,state=3),dict(many='-0.006547',rest='0.005724'))
group('T2019',22,dict(month=3,ticker=6),dict(single='-0.002247',rest='0.003622'))
group('T2019',63,dict(month=8,ticker=14,state=3),dict(MTLR='-0.001698',HYDR='0.001695',rest='-0.003478',few='0.002507'))
group('full',63,dict(year=5,ticker=13,month=66),{'2022':'-0.004565','2022-01':'-0.003764'})
print('Matched groups PASS')
z=pd.read_csv(r/'deep_562/SUMMARY.csv').set_index(['rule','period','h'])
q=z.loc[('H562_P22','full',22)]
check(s['full',22,'H562_P22'],'0.601995');check(s['full',22,'H562_P5'],'0.601995')
check(-q.dq,'0.002305');check(q.gain,'0.060157');check(q.harm,'0.057852')
assert q.fixed==199 and q.new==27
check(q.rmse0,'0.005744');check(q.rmse,'0.005893');check(q.mae0,'0.000529');check(q.mae,'0.000633')
check(q.mean0,'0.00012779',8);check(q['mean'],'0.00012878',8)
check(q.lrv0*1e5,'2.281',3);check(q.lrv*1e5,'2.549',3);check(q.dm0,'1.290',3);check(q.dm,'1.230',3)
check(pd.read_csv(home/'SUMMARY_562.csv').set_index(['rule','period','h']).loc[('H562_P22','full',22),'p2'],'0.218748')
check(s['full',22,'H562_P63'],'0.597980');check(s['T2019',22,'H562_P63'],'0.393264')
check(s['T2019',22,'H562_P63']-.310,'0.083264')
for k in (5,22,63):
    assert z.loc[(f'H562_P{k}','T2019',22),'dq']>0
    assert [s['full',h,f'H562_P{k}']<=goal for h,goal in zip((1,5,22),(.292,.469,.678))]==[False,True,True]
print('Baseline metrics, DM, targets PASS')
