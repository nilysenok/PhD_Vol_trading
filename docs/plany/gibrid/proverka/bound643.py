from score643 import *
from fractions import Fraction as Q
for a in [Q(0),Q(1,2),Q(1),Q(4,5)]:
 for b in [Q(-1,2),Q(0),Q(1,13),Q(1,2)]:
  ratio=1-a+a/(1+b)
  rev=a*b/(1+(1-a)*b)
  assert ratio==1-a*b/(1+b) and 1/ratio-1==rev and abs(rev)<=abs(b)
print('rational checks PASS')
for home in (P/'early_643',D):
 def get(tag):return load(home/(tag+('.csv' if home!=D else '643.csv')))
 dec=get('decomposition')
 err=[np.max(abs(x)) for x in [dec.level+dec.sorting-dec.cost-dec.gain,dec.sorting-dec.within-dec.between,dec.sorting-dec.within_date-dec.between_date]]
 print('identities',err)
 assert max(err)<1.e-11
 eff=get('effects') if home!=D else get('expanded').rename(columns={'event':'hit','signal':'rule'})
 ref=get('ledger').set_index(rows).loss
 errmax=0.
 for r in eff.itertuples():
  k=(r.branch,r.block,r.h)
  val=ref.loc[k+(r.rule[0]+'C',)]-ref.loc[k+(r.rule,)]
  errmax=max(errmax,abs(val-r.hit-r.rest))
 assert errmax<1.e-11
 print('all event and rest',len(eff),errmax)
print('PASS')
