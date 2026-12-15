from score642 import *
for src in (P/'early_642',D):
 def get(tag):return load(src/(tag+('.csv' if src!=D else '642.csv')))
 dec=get('decomposition')
 err=[np.max(abs(x)) for x in [dec.level+dec.sorting-dec.cost-dec.gain,dec.sorting-dec.within-dec.between,dec.sorting-dec.within_date-dec.between_date]]
 print('identities',err)
 assert max(err)<1.e-11
 p=get('params')
 avg=p.pi0+p.pi1+(p.piu if src!=D else p.pi2)
 assert (abs(avg-1)<1.e-12).all()
 p=p.rename(columns={'lo':'low','hi':'high'})
 assert (p.low>=0).all() and (p.high<=1.).all() and (p.high>=p.low).all()
 q=get('probability')
 assert (q.raised>=q.wrong).all()
 assert (q[['brier','static','brier_u','static_u','actual','expected']].to_numpy()>=0).all()
 print('bounds PASS')
print('support repeat')
sup=load(D/'support642.csv')
ref=load(D/'support640.csv')
for name in 'FPR':
 g=sup[sup.signal==name].reset_index(drop=True)
 for a,b in [('branch','branch'),('block','block'),('h','h'),('training','dates'),('ready','ready'),('transitions','pairs'),('available','active'),('eligible','second'),('minimum','minimum')]:
  assert np.array_equal(g[a],ref[b]),a
for name in ('bars','input'):
 assert (D/(name+'642.csv')).read_bytes()==(D/(name+'640.csv')).read_bytes()
print('PASS')
