from base603 import *
def extra():
 cols=['branch','block','h','ticker']
 key=cols[:3]
 inputs=load(D/'inputs603.csv.gz')
 assert inputs.equals(load(D/'inputs602.csv.gz'))
 hist=load(D/'dates603.csv.gz')
 old=load(D/'dates602.csv.gz')
 assert hist[cols+['s','v']].equals(old[cols+['s','v']])
 np.testing.assert_allclose(hist.z,old.y/old.q,atol=1.e-14,rtol=1.e-14)
 labels=hist.merge(inputs.rename(columns={'day':'s'}),on=['branch','block','s','ticker'],validate='many_to_one')
 assert len(labels)==len(hist) and (4*labels.M+2*labels.J+labels.W==labels.k).all()
 inp=inputs.rename(columns={'Me':'eM','We':'eW','Je':'eJ'}).drop(columns=['e','u'])
 datekey=['branch','block','ticker','day']
 table('inputs_K605',inp,load(P/'early_602/inputs.csv.gz'),datekey)
 table('inputs',inp,load(A/'inputs.csv.gz'),datekey)
 table('past',hist.drop(columns='s'),load(A/'past.csv.gz'),cols+['v'])
 p=load(D/'params603.csv')
 p['status']=np.where(p.n<22,'short',np.where(p.ready,'ok','single'))
 c=load(D/'counts603.csv').rename(columns={'missing':'missing_x','changed':'different'})
 c=c.drop(columns=['no_table','empty']).merge(p[cols+['status']],on=cols,validate='many_to_one')
 table('counts',c,load(A/'counts.csv'),cols+['rule'])
 p=p.drop(columns=['lasts','total','shortfall','ready']).rename(columns={'hits':'high','level':'C'})
 cells=load(D/'cells603.csv').drop(columns=['raw'+s for s in SUB[:-1]])
 cells=cells.rename(columns=dict(n='nk',hits='hk',total='tk',shortfall='lk',w='wk',p='pk',u='uk',d='dk',rawPUD='A',**{'adj'+s:s for s in SUB}))
 table('params',p.merge(cells,on=cols,validate='one_to_many'),load(A/'params.csv'),cols+['k'])
 groups=load(D/'groups603.csv')
 table('groups',groups,load(A/'groups.csv'),rows+['axis','key'])
 table('gains',load(D/'gains603.csv'),load(A/'gains.csv'),key+['signal'])
 facets=load(D/'facets603.csv').drop(columns=['single','pairs','triple']).rename(columns={'gain':'total',**{'drop'+s:'out'+s for s in 'PUD'}})
 table('transfer',facets,load(A/'transfer.csv'),key)
 dec=load(D/'decision603.csv')
 ledger=load(D/'ledger603.csv')
 a=[]
 for r in dec.itertuples():
  l=ledger[(ledger.branch==r.branch)&(ledger.h==r.h)&ledger.block.str.contains('Q')].pivot(index='block',columns='rule',values='loss')
  u=l[['B','XP','C','A',r.signal+'E']].min(axis=1)-l[r.signal]>1.e-10
  v=l['PUD'.replace(r.signal,'')]-l.PUD>1.e-10
  a.append([u.sum(),v.sum()])
 dec[['alone','extra']]=a
 table('decision',dec,load(A/'decision.csv'),['branch','h','signal'])
 assert not fail,len(fail)
 print('PASS')
if __name__=='__main__':extra()
