"""Names and lossless projections for comparison after both freezes."""
from score602 import *
def views():
 inp=load(D/'inputs602.csv.gz').rename(columns={'Me':'eM','We':'eW','Je':'eJ'}).drop(columns=['e','u'])
 hist=load(D/'dates602.csv.gz').rename(columns={'y':'r'}).merge(
      inp.drop(columns=['mask','eM','eJ','eW']).rename(columns={'day':'s'}),
      on=['branch','block','s','ticker'],validate='many_to_one')
 assert len(hist)==48906
 hist=hist.drop(columns='s')
 p=load(D/'params602.csv')
 p['nu0']=(1+p.z01)/(2+p.z00+p.z01)
 p['nu1']=(1+p.z11)/(2+p.z10+p.z11)
 p=p.drop(columns='lasts').rename(columns={'good':'ready',**{f'z{i}{j}':f'g{i}{j}' for i in range(2) for j in range(2)}})
 counts=load(D/'counts602.csv').rename(columns={'missing':'missing_x','table':'no_table','group':'no_group','changed':'different'})
 for f in (counts,p):
  f['rule']=f.pop('signal')+f.pop('ref')+'R'
 gains=load(D/'gains602.csv')
 effects=load(D/'effects602.csv').rename(columns={'fixed':'same','reaction':'recalc'})
 effects['difference']=effects.same+effects.recalc
 ledger=load(D/'ledger602.csv')
 dec=load(D/'decision602.csv').rename(columns={'namesB':'b_names','namesX':'x_names'})
 wins=[]
 for r in dec.itertuples():
  l=ledger[(ledger.branch==r.branch)&(ledger.h==r.h)&ledger.block.str.contains('Q')].pivot(index='block',columns='rule',values='loss')
  win=[]
  for prefix,refs in [('B',['B']),('X',['B','XP'])]:
   base=r.signal+prefix
   win.append(l[refs+[base+ctrl for ctrl in 'EUD']].min(axis=1)-l[base+'R']>1.e-10)
  assert (win[0]&win[1]).sum()==r.wins
  wins.append([w.sum() for w in win])
 dec[['b_wins','x_wins']]=wins
 return dict(inputs=inp,past=hist,params=p,counts=counts,gains=gains,transfer=effects,groups=load(D/'groups602.csv'),decision=dec)
if __name__=='__main__':
 for tag,frame in views().items():print(tag,len(frame),frame.iloc[0].to_dict())
