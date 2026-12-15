"""K601 ANALIZ checks on already frozen independent tabular outputs."""
from pathlib import Path
import pandas as pd
D=Path(__file__).resolve().parent
def read(k):return pd.read_csv(D/(k+'598.csv'),float_precision='round_trip',dtype={'block':str,'key':str})
t=' '.join((D.parent/'deep_598/ANALIZ.md').read_text().split())
l=read('ledger');g=read('groups');z=read('gains');p=read('params');r=read('decision')
assert len(l)==756 and l.days.sum()*17==1078140 and len(p)==3060
assert len(r)==18 and not r.passed.any() and set(r[r.outer].apply(lambda a:(a.branch,a.signal,a.h),axis=1))=={('full','M',1),('full','M',5),('T2019','S',5)}
assert p.n.min()==30 and p.n.max()==406
assert len(read('received'))==180 and read('received').n.sum()==5904100
issues=[]
def near(v,n,k=6):
 if abs(v-n)>.5*10**(-k):issues.append((v,n,k))
def condition(flag,where):
 if not flag:issues.append(where)
for q in 'XP M S C MC'.split():
 x=l[(l.rule==q)&l.block.isin(['2016','2018'])].set_index(['block','h'],verify_integrity=True).sort_index()
 row=q+' '+' '.join(('%.4f'%x.loc[(y,h),'loss']).replace('0.',',',1) for y in ['2016','2018'] for h in [1,5,22])
 condition(row in t,row)
for i,y in enumerate(['2016','2018']):
 x=l[l.block==y].pivot(index='rule',columns='h',values='loss')
 condition((x.loc['S',[1,5]]<x.loc['XP',[1,5]]).all(),('S1/5',y))
 near(x.loc['S',22]-x.loc['XP',22],[.000042,.000034][i])
 m=l[(l.h==22)&(l.block==y)].set_index('rule')
 if i:
  for rule,rr,ma in [('M',7.9562,2.6307),('XP',7.9516,2.6691)]:
   near(m.loc[rule,'rmse']*1e4,rr,4);near(m.loc[rule,'mae']*1e4,ma,4)
  condition((m.loc['C',['rmse','mae']]>m.loc['XP',['rmse','mae']]).all(),'C absolute')
 u=g[(g.block==y)&(g.h==22)&(g.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 zz=z[(z.h==22)&(z.block==y)].set_index('signal')
 for ch in ['M','S','C']:
  f=u.XP-u[ch];wins=(f['ticker']>0).sum()
  winm=(f['month']>0).sum();wint=(f['t']>0).sum()
  print(y,ch,'wins',wins,winm,wint,'phase',f['t'].to_dict(),'gain',zz.loc[ch,'gain'])
  if ch=='M':
   condition(wins==[11,5][i] and f['t']['0']<0,('M',y))
   near(f['ticker']['MTLR'],[-.002047,-.003261][i])
   near(f['month'].sum(),[-.001753,-.005831][i])
   if i:near(f['month']['2018-03'],-.007309)
  if ch=='S':condition(wint==0 and (f['t']<0).all(),('S',y))
  if ch=='C':
   if not i:
    condition((f['ticker']<0).all(),'C 17')
    condition(zz.loc[ch,'up']==2672 and zz.loc[ch,'false_up']==2043,'C counts')
    near(zz.loc[ch,'cost'],-.006673)
   else:
    condition(wins==11 and wint==2,'C wins')
    near(zz.loc[ch,'best_s'],.000884);near(zz.loc[ch,'gain'],.000520)
    near(x.loc['U',22],.425096);near(x.loc[ch,22],.425403)
    joint=read('joint');mc=joint[(joint.block==y)&(joint.h==22)&(joint.rule=='MC')].iloc[0]
    near(mc.cross,.000496);near(mc.gain,-.004815)
 print('S vs XP',x.loc['XP']-x.loc['S'],'S vs R',x.loc['R']-x.loc['S'])
print('discrepancies',issues)
assert not issues
print('PASS')
