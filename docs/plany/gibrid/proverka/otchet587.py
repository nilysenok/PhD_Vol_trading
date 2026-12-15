"""Independent K590 ANALIZ claims, only registered early/final aggregates."""
from pathlib import Path
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
def run():
 text=(R/'deep_587/ANALIZ.md').read_text();norm=' '.join(text.split())
 read=lambda path,keys:pd.read_csv(path,float_precision='round_trip').set_index(keys)
 def claim(x,literal):
  digits=len(literal.split('.')[1]);assert f'{float(x):.{digits}f}'==literal,(x,literal)
  assert literal.replace('.',',').replace('-','−') in text,literal
 bits=pd.read_csv(P/'early_587/bits.csv').groupby('end')[['base','dup','rev']].sum()
 assert bits.loc['2016-12-31'].tolist()==[8564,239,240] and bits.loc['2018-12-31'].tolist()==[16393,419,434]
 diag=pd.read_csv(P/'early_587/diagnostics.csv');co=pd.read_csv(P/'early_587/coef.csv')
 for b,y,n in [('full','2016',3820),('T2019','2018',10983)]:
  d=diag[diag.branch.eq(b)&diag.h.eq(22)&diag.k.eq(22)];assert d.eligible.sum()==n
  c=co[co.cut.eq(y+'-01-01')&co.h.eq(22)&co.model.eq('P')];assert not c[[f'b{i}' for i in range(4)]].eq(0).any().any()
 a=diag[diag.branch.eq('full')&diag.h.eq(22)&diag.k.eq(22)].set_index('ticker');assert a.loc['LSRG','eligible']==6 and a.loc['PHOR','eligible']==10
 # The text must name the actual cut rather than ambiguous earliest early cut.
 assert '01.01.2016' in norm or '1 января 2016' in norm or '2016-01-01' in norm,'Specify cut2016: earliest internal cut2015 has0/0 eligible'
 v=read(P/'early_587/validation.csv',['branch','block','h','k'])
 a=v.loc['full','2016',22,22];claim(a.diagonal-a.model,'0.000280');claim(a.v0-a.model,'0.000408');claim(a.model-a.unbounded,'0.001585')
 claim(v.loc['T2019','2018',22,22]['model']-v.loc['T2019','2018',22,22].diagonal,'0.004291')
 annual=v.loc[v.index.get_level_values('block').isin(['2016','2018'])]
 for h in (1,5):assert (annual.loc[annual.index.get_level_values('h')==h,'model']>annual.loc[annual.index.get_level_values('h')==h,'diagonal']).all()
 adm=pd.read_csv(P/'ADMISSION_587.csv');assert not adm.passed.any() and not adm.full_personal.any() and not adm.T2019_personal.any();assert adm.full_quarters.max()==adm.T2019_quarters.max()==1
 rz={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,586,587)}
 def score(n,p,h,k=22):return rz[n].loc[p,h,f'H{n}_P{k}']
 for p,h,literal in [('T2019',22,'-0.001177'),('full',22,'0.000632'),('full_bez2022',22,'-0.000134'),('T2019',5,'-0.002186'),('T2019',1,'0.001986')]:
  delta=score(587,p,h)-score(586,p,h);assert np.sign(delta)==np.sign(float(literal));claim(abs(delta),literal.lstrip('-'))
 d=pd.read_csv(R/'deep_587/DELTA_GROUPS.csv',dtype={'key':str},float_precision='round_trip');d=d[d.rule.eq('H587_P22')&d.h.eq(22)]
 for period,axis,n in [('T2019','ticker',10),('T2019','month',7),('full','year',5),('full','month',61)]:assert d[d.period.eq(period)&d.axis.eq(axis)].dq.lt(0).sum()==n
 for p,ax,k,lit in [('T2019','ticker','LSRG','-0.001547'),('T2019','ticker','IRAO','0.001268'),('T2019','shock','few','-0.001345'),('T2019','shock','single','0.000555'),('T2019','month','2019-06','-0.001361'),('T2019','month','2019-05','0.001342'),('full','year','2022','0.000752')]:claim(d[d.period.eq(p)&d.axis.eq(ax)&d.key.eq(k)].dq.item(),lit)
 s=read(R/'deep_587/SUMMARY.csv',['rule','period','h']);x=s.loc['H587_P22','full',22];t=s.loc['H587_P22','T2019',22]
 claim(t.dq,'0.01202');claim(-x.dq,'0.00811');claim((x.rmse-x.rmse0)*10000,'3.00560');claim((x.mae-x.mae0)*10000,'1.47652');claim(x['mean']/x.mean0,'1.02729');claim(x.lrv/x.lrv0,'1.19266');assert x.lrv/x.lrv0>(x['mean']/x.mean0)**2
 g=pd.read_csv(R/'deep_587/GROUPS.csv',dtype={'key':str},float_precision='round_trip');g=g[g.rule.eq('H587_P22')&g.h.eq(22)&g.period.eq('T2019')]
 for axis,n in [('ticker',5),('month',3)]:assert g[g.axis.eq(axis)].dq.lt(0).sum()==n
 dm=read(P/'SUMMARY_587.csv',['rule','period','h']).loc['H587_P22','full',22]
 claim(dm.p2,'0.224895');claim(dm.p2_hln,'0.22933');claim(dm.p_boot,'0.1074')
 for k in (5,22,63):
  for h,full,test in [(1,.292,.207),(5,.469,.293),(22,.678,.310)]:assert (score(587,'full',h,k)<=full)==(h!=1) and score(587,'T2019',h,k)>test
 print('PASS every ANALIZ numerical claim, counts, contrasts and interpretation limits')
if __name__=='__main__':run()
