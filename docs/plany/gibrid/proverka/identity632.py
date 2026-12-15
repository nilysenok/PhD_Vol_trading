from run632 import *
import run631,core631
def audit():
 names=['branch','block','h','rule']
 def load(k):return pd.read_csv(D/('freeze%d.csv'%k),dtype={'block':str}).set_index(names).sha256.to_dict()
 old=load(631);new=load(632)
 y=list(run631.generate(False));assert len(y)==18
 err=0.;peak=0.;n=q=0
 for (key,days,_,_,_,paths),(other,dates,_,_,_,prev) in zip(generate(False),y):
  assert key==other
  np.testing.assert_array_equal(days,dates)
  for h in H:
   for now,prior in [('MZ','MR'),('IZ','IE'),('BZ','BR')]:
    a=paths[h][:,:,RULES.index(now)]
    b=prev[h][:,:,core631.RULES.index(prior)]
    assert sha(a)==new[tuple(key.values())+(h,now)]
    assert sha(b)==old[tuple(key.values())+(h,prior)]
    worst=np.max(abs(a-b));fraction=np.max(abs(a-b)/(1.e-14+1.e-10*abs(b)))
    assert fraction<=1
    n+=1;q+=a.size;err=max(err,worst);peak=max(peak,fraction)
    print(key,h,now,prior,worst,fraction)
 assert n==162
 print('PASS Z',n,q,err,peak)
if __name__=='__main__':audit()
