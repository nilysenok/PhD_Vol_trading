"""Audit only registered K547 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_544/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_544/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_544/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_544/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_543/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



e=ROOT/'proverka/early_544'
t=pd.read_csv(e/'transfer.csv')
i=pd.read_csv(e/'increments.csv')
assert set(i.query('changed>0').ticker)=={'IRAO','LSRG','OGKB','PHOR'}
assert t.query('h==5 and k!=63').better.eq(3).all()
assert t.query('h==22 and k==63').better.tolist()==[1,4]
for c in t.query('h==22 and k==22').itertuples():
    for x in (c.own,c.other,c.personal,c.other_personal):token(x,6)
for x in pd.read_csv(e/'decomposition.csv').query('h==22 and rule=="I"').total:token(x,6)
z=pd.read_csv(e/'diagnostics.csv').query('h==22 and k==22')
phor=z.query('ticker=="PHOR"')
assert (phor.gamma<0).all() and (phor.prior>0).all() and phor.iloc[1].episodes==53
token(-phor.iloc[0].gamma,5)
token(phor.iloc[0].prior,5)
lsrg=z.query('ticker=="LSRG"')
assert lsrg.episodes.tolist()==[30,71]
for x in lsrg.gamma-lsrg.prior:token(x,3)
delta=pd.read_csv(ROOT/'deep_544/DELTA_GROUPS.csv',dtype={'key':str}).query('rule=="H544_P22" and h==22')
for period,w in [('T2019',3),('full',24)]:
    ref=old.loc[(period,22,'H543_P63'),'m17']
    loss=score.loc[(period,22,'H544_P22'),'m17']-ref
    token(abs(loss),9)
    q=delta[delta.period==period]
    assert q.query('axis=="month"').dq.lt(0).sum()==w
    sh=q.query('axis=="shock"').set_index('key').dq
    names=q.query('axis=="ticker"').set_index('key').dq
    if period=='full':
        y=q.query('axis=="year"').set_index('key').dq
        token(y['2025'],9)
        assert names.lt(0).sum()==6 and y.lt(0).sum()==4 and sh.gt(0).all()
    else:
        token(-names['PHOR'],9)
        token(names['OGKB'],9)
        assert sh.drop('rest').eq(0).all()
print('PASS early and matched claims')
f=s.loc[('H544_P22','full',22)]
t=s.loc[('H544_P22','T2019',22)]
token(-f.dq,5)
token(t.dq,5)
assert f.fixed==136 and f.new==111 and f.dm<f.dm0
assert t.fixed==4 and t.new==19
for row in [f,t]:
    token(abs(row.rmse-row.rmse0)*1e4,3)
    token(abs(row.mae-row.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
q=g.query('rule=="H544_P22" and h==22 and period=="T2019"')
assert q.query('axis=="ticker"').dq.lt(0).sum()==5
assert q.query('axis=="shock"').dq.gt(0).all()
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_544.csv').set_index(['rule','period','h']).loc[('H544_P22','full',22)]
token(d.p2,5)
token(d.p2_hln,5)
token(d.p_boot,4)
print('PASS DEEP/D0')
