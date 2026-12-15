"""K568 narrative audit from registered, independently checked aggregates only."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1];P=R/'proverka'
text=(R/'deep_565/ANALIZ.md').read_text().replace('−','-')

def check(value,token):
    assert token.replace('.',',') in text and f'{value:.{len(token.split(".")[1])}f}'==token,(value,token)


def table(path,keys):return pd.read_csv(path).set_index(keys)
v=table(P/'early_565/validation.csv',['branch','block','h','k'])
parts=table(P/'early_565/decomposition.csv',['branch','h','rule'])
gate=table(P/'ADMISSION_565.csv',['h','k'])
assert not gate.passed.any() and gate.full_quarters.max()==0
assert gate.T2019_quarters.max()==4 and gate.loc[(1,5),'T2019_quarters']==4
for branch,year,tokens in [('full','2016',['-0.000048','-0.000280','-0.000450']),('T2019','2018',['-0.000028','0.001187','0.001362'])]:
    for k,token in zip((5,22,63),tokens):
        q=v.loc[(branch,year,22,k)];check(q.model-q.diagonal,token)
        assert parts.loc[(branch,22,f'P{k}'),'personal']>parts.loc[(branch,22,'I'),'personal']
    q=v.loc[(branch,year,22,5)];check(q.unbounded-q.model,'0.000217' if branch=='full' else '0.000080')
    q=v.loc[(branch,year,1,5)];assert q.model>q.unbounded
    q=v.loc[(branch,year,22,63)];assert q.model>q.unbounded
assert gate.loc[(22,63),['full_positive','T2019_positive']].tolist()==[10,12]
q=v.loc[('T2019','2018',22,22)];check(q.unbounded-q.model,'0.000428');assert q.model>q.diagonal
for rule,market,personal in [('I','0.230928','0.250613'),('P5','0.220654','0.255400')]:
    q=parts.loc[('T2019',22,rule)];check(q.market,market);check(q.personal,personal)
score=lambda n:table(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17
scores,old=score(565),score(564);rule='H565_P22'
for period,token in [('full','0.009023'),('full_bez2022','0.003668'),('T2019','0.001077')]:
    difference=scores[period,22,rule]-old[period,22,'H564_P22']
    assert (difference<0)==(period!='T2019')
    check(abs(difference),token)
for period,counts,targets in [('full',dict(ticker=14,month=56,year=5,state=4,shock=4),{'2022':'-0.005724'}),('T2019',dict(ticker=6,month=4,state=2),{'RTKM':'-0.001270','SBER':'0.000767','2019-01':'0.002067','2019-12':'-0.002461'})]:
    df=pd.read_csv(R/'deep_565/DELTA_GROUPS.csv',dtype={'key':str});g=df[df.period.eq(period)&df.rule.eq(rule)&df.h.eq(22)]
    for axis,n in counts.items():
        part=g[g.axis.eq(axis)];assert part.dq.lt(0).sum()==n,(period,axis)
        if axis=='state':assert len(part)==(7 if period=='full' else 6)
    for key,token in targets.items():check(g.loc[g.key.eq(key),'dq'].item(),token)
s=table(R/'deep_565/SUMMARY.csv',['rule','period','h'])
t=s.loc[(rule,'T2019',22)];f=s.loc[(rule,'full',22)]
check(t.gain,'0.026662');check(t.harm,'0.032585');assert t.fixed==16 and t.new==5
for name,token in dict(gain='0.058988',harm='0.059610',rmse0='0.005744',rmse='0.005884',mae0='0.000529',mae='0.000635',dm0='1.290',dm='1.222').items():check(f[name],token)
g=pd.read_csv(R/'deep_565/GROUPS.csv',dtype={'key':str});g=g[g.rule.eq(rule)&g.period.eq('T2019')&g.h.eq(22)&g.axis.eq('shock')]
assert g.loc[g.key.ne('rest'),'dq'].lt(0).all()
rest=g[g.key.eq('rest')].iloc[0];assert rest.n==4170;check(rest.dq,'0.011567');assert rest.dq>-g.loc[g.key.ne('rest'),'dq'].sum()
check((1-f['mean']/f.mean0)*100,'0.21');check((f.lrv/f.lrv0-1)*100,'10.95');assert f.dm<f.dm0
significance=table(P/'SUMMARY_565.csv',['rule','period','h']).loc[(rule,'full',22)]
for col,token in [('p2','0.221596'),('p2_hln','0.226021'),('p_boot','0.1024')]:check(significance[col],token)
for k in (5,22,63):
    r=f'H565_P{k}'
    assert scores['full',5,r]<=.469 and scores['full',22,r]<=.678 and scores['full',1,r]>.292
    for h,goal in [(1,.207),(5,.293),(22,.310)]:assert scores['T2019',h,r]>goal
print('PASS565 ANALIZ: all registered early/full contrasts,counts,groups,RMSE/MAE/tails,D0 and six target statuses; no new cuts')
