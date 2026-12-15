"""K593 numerical narrative audit; only registered and verified aggregates."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka';E=P/'early_590_checked'
def run():
 text=(R/'deep_590/ANALIZ.md').read_text();norm=' '.join(text.split())
 read=lambda path,keys:pd.read_csv(path,float_precision='round_trip').set_index(keys)
 def claim(value,literal):
  digits=len(literal.split('.')[1]);assert f'{float(value):.{digits}f}'==literal,(value,literal)
  assert literal.replace('.',',').replace('-','−') in text,literal
 proj=read(E/'proj.csv',['cut','h','k','ticker']);v=read(E/'validation.csv',['branch','block','h','k']);t=read(E/'transfer.csv',['branch','block','h','k']);support=pd.read_csv(E/'support.csv');c=pd.read_csv(E/'controls.csv');c.anchor=c.anchor.str.replace('A','',regex=False).astype(int);c=c.set_index(['branch','block','h','k','method','anchor']).loss
 for k in (5,22):
  z=proj.xs(('2015-04-01',22,k),level=['cut','h','k']);assert len(z)==17 and z.ready.eq(1).all() and z.n.min()==0 and z.n.max()==18
 assert proj.xs(('2015-04-01',22,63),level=['cut','h','k']).ready.eq(0).all()
 for block in ('2015Q1','2015Q2'):
  x=t.loc['full',block,22,63];assert x.new5==x.a5 and x.new22==x.a22
 for year,lo,hi in [('2016',56,147),('2018',551,651)]:
  for k in (5,22,63):assert proj.xs((year+'-01-01',22,k),level=['cut','h','k']).ready.eq(1).all()
  x=proj.xs((year+'-01-01',22,63),level=['cut','h','k']);assert x.n.min()==lo and x.n.max()==hi
  if year=='2016':assert x.D.eq(0).all();claim(x.I.mean(),'0.00743')
  else:claim(x.D.iloc[0],'0.01202')
  branch='full' if year=='2016' else 'T2019';s=support[support.branch.eq(branch)&support.h.eq(22)]
  if year=='2018':assert s[s.k.eq(63)].changed_r.sum()==3944 and s[s.k.eq(63)].flips.sum()==594
  assert s[s.k.eq(5)].flips.sum()==(145 if year=='2016' else 46) and s[s.k.eq(22)].flips.sum()==0 and s.clips.sum()==0
  for k,expected in [(5,'0.000808' if year=='2016' else '-0.000246'),(22,'0.000328' if year=='2016' else '-0.000086'),(63,'0.000000' if year=='2016' else '-0.000005')]:
   x=v.loc[branch,year,22,k]
   if float(expected):claim(x.model-x.diagonal,expected)
   else:assert abs(x.model-x.diagonal)<1e-14
   tr=t.loc[branch,year,22,k];assert tr.worst>=0
   both=tr.new5<tr.a5 and tr.new22<tr.a22;assert both==(year=='2018' and k==22)
   assert c.loc[branch,year,22,k,'W',5]<tr.a5 and c.loc[branch,year,22,k,'W',22]>tr.a22
  for k in (22,63):
   assert c.loc[branch,year,22,k,'WE',5]<c.loc[branch,year,22,k,'W',5]
   assert (c.loc[branch,year,22,k,'WE',22]<c.loc[branch,year,22,k,'W',22])==(year=='2018')
 for method,literal in [('X','0.501339'),('R','0.501715'),('G','0.501426'),('I','0.501448'),('D','0.501598')]:claim(c.loc['T2019','2018',22,22,method,22],literal)
 admission=pd.read_csv(P/'ADMISSION_590.csv');assert not admission.passed.any() and admission.full_quarters.max()==admission.T2019_quarters.max()==0
 score={n:read(R/f'krug_{n}/REZ.csv',['period','h','pravilo']).m17 for n in (152,589,590)}
 def q(n,period,h,k=22):return score[n].loc[period,h,f'H{n}_P{k}']
 for k in (5,22,63):
  for period,best in [('full',{1:.3598,5:.6255,22:.8010}),('T2019',{1:.2676,5:.3711,22:.3969})]:
   for h,value in best.items():assert q(590,period,h,k)<value
  for h,full,test in [(1,.292,.207),(5,.469,.293),(22,.678,.310)]:assert q(590,'full',h,k)<=full and q(590,'T2019',h,k)>test
 claim(q(590,'full',22)-q(589,'full',22),'0.001811');claim(q(589,'full_bez2022',22)-q(590,'full_bez2022',22),'0.002201');claim(q(590,'T2019',22)-q(589,'T2019',22),'0.001784')
 delta=pd.read_csv(R/'deep_590/DELTA_GROUPS.csv',dtype={'key':str},float_precision='round_trip');delta=delta[delta.rule.eq('H590_P22')&delta.h.eq(22)]
 assert delta[delta.period.eq('T2019')&delta.axis.eq('month')].dq.lt(0).sum()==8
 for period,axis,key,literal in [('full','year','2022','0.003790'),('full','year','2023','-0.002572'),('T2019','month','2019-12','0.002657'),('T2019','ticker','MTLR','0.001517'),('T2019','ticker','SBER','-0.000309')]:claim(delta[delta.period.eq(period)&delta.axis.eq(axis)&delta.key.eq(key)].dq.item(),literal)
 summary=read(R/'deep_590/SUMMARY.csv',['rule','period','h']);full=summary.loc['H590_P22','full',22];test=summary.loc['H590_P22','T2019',22];claim(test.dq,'0.000620');assert test.n==4284;claim(full.dq,'0.000923')
 g=pd.read_csv(R/'deep_590/GROUPS.csv',dtype={'key':str},float_precision='round_trip');g=g[g.rule.eq('H590_P22')&g.h.eq(22)]
 for period,axis,n in [('T2019','ticker',2),('T2019','month',7),('full','ticker',5),('full','month',48),('full','year',2)]:assert g[g.period.eq(period)&g.axis.eq(axis)].dq.lt(0).sum()==n
 for direction,n,literal in [('down',837,'0.000653'),('up',869,'-0.000033')]:
  row=g[g.period.eq('T2019')&g.axis.eq('direction')&g.key.eq(direction)].iloc[0];assert row.n==n;claim(row.dq,literal)
 for key,literal in [('many','-0.000131'),('rest','0.000684')]:claim(g[g.period.eq('full')&g.axis.eq('shock')&g.key.eq(key)].dq.item(),literal)
 dividend=read(R/'deep_590/DIVIDEND.csv',['period','h','rule','positive']);claim(dividend.loc['full',22,'H590_P22',1].dq,'-0.000002');claim(dividend.loc['T2019',22,'H590_P22',1].dq,'0.000009')
 assert full.fixed==17 and full.new==18;claim((full.rmse-full.rmse0)*10000,'0.00419');claim((full.mae-full.mae0)*10000,'0.00763')
 claim((1-full['mean']/full.mean0)*100,'0.31');claim((1-full.lrv/full.lrv0)*100,'0.14');assert full.lrv/full.lrv0>(full['mean']/full.mean0)**2
 dm=read(P/'SUMMARY_590.csv',['rule','period','h']).loc['H590_P22','full',22];claim(dm.p2,'0.198071');claim(dm.p2_hln,'0.202378');claim(dm.p_boot,'0.0854')
 print('PASS590 all ANALIZ registered numerical claims, signs, support and interpretation limits; inactive g2 caveat explicit')
if __name__=='__main__':run()
