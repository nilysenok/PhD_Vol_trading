"""K570 text verification. Only published claims, no new model evaluations."""
from pathlib import Path
import pandas as pd

p=Path(__file__).parent
r=p.parent
text=(r/'deep_567/ANALIZ.md').read_text().replace('−','-')
def check(v,s):
    target=s.replace('.',',')
    assert target in text and f"{v:.{len(s.split('.')[1])}f}"==s,(v,s)
def read(file,keys):
    return pd.read_csv(file).set_index(keys)
v=read(p/'early_567/validation.csv',['branch','block','h','k'])
parts=read(p/'early_567/decomposition.csv',['branch','h','rule'])
gate=read(p/'ADMISSION_567.csv',['h','k'])
assert not gate.passed.any() and gate.loc[(1,5),'full_positive']==8
for branch,year,values in [('full','2016',['0.000038','-0.000330','-0.002569']),('T2019','2018',['-0.000498','0.000000','0.003849'])]:
    for k,target in zip((5,22,63),values):
        a=v.loc[(branch,year,22,k)]
        check(a.model-a.unbounded,target)
    a=v.loc[(branch,year,1,5)]
    assert a.model<a.unbounded
co=pd.read_csv(r/'deep_567/COEF.csv')
d=co[(co.k==22)&(co.model=='P')]
assert d[d.cut=='2018-01-01'].b12.eq(0).sum()==51
d=d[d.h==22]
assert d[d.cut=='2016-01-01'].b12.eq(0).sum()==15
assert d[d.cut.str.startswith('2019')].b12.eq(0).sum()==68
assert d[d.cut.between('2017','2025-12-31')].b12.eq(0).all()
q=pd.read_csv(p/'COVER_567.csv')
q=q[q.h==22].drop_duplicates(['period','cut','ticker'])
q=q.merge(d[['ticker','cut','b12']],on=['ticker','cut'],validate='many_to_one')
assert q[q.period=='T2019'].b12.eq(0).all()
x=q[(q.period=='full')&q.b12.ne(0)]
assert x.cut.eq('2016-01-01').all() and set(x.ticker)=={'MGNT','MTLR'}
print('early and cuts PASS, first quarter full exceptions MGNT and MTLR',flush=True)
rez=lambda n:read(r/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17
scores,old=rez(567),rez(566)
delta=lambda t:scores[t,22,'H567_P22']-old[t,22,'H566_P22']
check(delta('full'),'0.001172')
check(-delta('full_bez2022'),'0.000222')
check(-delta('T2019'),'0.000908')
df=pd.read_csv(r/'deep_567/DELTA_GROUPS.csv',dtype={'key':str})
for period,counts,targets in [('full',dict(month=58),{'2022-01':'0.001408'}),('T2019',dict(ticker=11,month=8,state=5),{'AFLT':'-0.000451','LSRG':'0.000211','rest':'-0.000930','few':'0.000336'})]:
    d=df.loc[(df.period==period)&(df.rule=='H567_P22')&(df.h==22)]
    for axis,n in counts.items():
        g=d[d.axis==axis]
        assert int(g.dq.lt(0).sum())==n,(period,axis,n)
    for key,target in targets.items():
        check(d.loc[d.key==key,'dq'].item(),target)
print('groups PASS',flush=True)
d=read(r/'deep_567/SUMMARY.csv',['rule','period','h'])
b=d.loc[('H567_P22','T2019',22)]
check(b.dq,'0.017880')
z=d.loc[('H567_P22','full',22)]
check(-z.dq,'0.000010')
check(z.gain,'0.062063');check(z.harm,'0.062053')
check((z.rmse-z.rmse0)*10000,'1.644')
check((z.mae-z.mae0)*10000,'1.096')
a=read(r/'deep_567/GROUPS.csv',['rule','period','h','key'])
for period,key,sign,value in [('full','many',-1,'0.018625'),('full','rest',1,'0.026609'),('T2019','rest',1,'0.017691')]:
    check(sign*a.loc[('H567_P22',period,22,key),'dq'],value)
for key,sgn in [('up',1),('down',-1)]:
    assert (sgn*a.loc[('H567_P22','full',22,key),['dmse','dmae']]>0).all()
check(z.lrv/z.lrv0,'1.12196');check(z['mean']/z.mean0,'1.00003')
check(z.dm0,'1.290');check(z.dm,'1.218')
dm=read(p/'SUMMARY_567.csv',['rule','period','h']).loc[('H567_P22','full',22)]
check(dm.p2,'0.223200');check(dm.p2_hln,'0.227632');check(dm.p_boot,'0.1045')
print('summary DM PASS',flush=True)
check(x.loc[x.ticker=='MGNT','b12'].item(),'0.004682')
check(x.loc[x.ticker=='MTLR','b12'].item(),'-0.115099')
assert q.loc[q.period=='T2019','cut'].min()=='2018-01-01'
print('Corrected text 607ac3498 PASS')
