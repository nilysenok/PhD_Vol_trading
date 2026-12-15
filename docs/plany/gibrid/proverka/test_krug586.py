"""K589 synthetic checks. Earlier K588 cases also run explicitly."""
import numpy as np,pandas as pd,itertools,math,unittest
import krug586 as a

def synthetic():
    x=np.full((2,51,5),np.nan)
    x[:,:5]=[[2,3,1,1,2],[2,4,1,2,4],[1,3,1,3,5],[2,2,1,2,2],[2,3,1,1,9]]
    return x

def literal(x):
    def bar(z):
        o,h,l,c,v=z
        return all(math.isfinite(t) for t in z) and 0<l<=min(o,c)<=max(o,c)<=h and v>=0
    use=[i for i in range(50) if bar(x[0,i]) and bar(x[1,i]) and bar(x[1,i+1])]
    volumes=[[int(x[d,i,4]) for i in use] for d in (0,1)]
    if len(use)<2 or min(map(sum,volumes))<=0:return None
    diff=[round(u*1000000/sum(volumes[1]))-round(e*1000000/sum(volumes[0])) for e,u in zip(*volumes)]
    body=[];zz=[];p=[]
    for i in use:
        o,h,l,c,_=x[1,i];den=math.log(h/l) or 1
        z=round(1e6*(math.log(c/l)-math.log(h/c))/den)
        zz.append(z);body.append(round(1e6*math.log(c/o)/den));p.append(z*np.sign(x[1,i+1,3]-c))
    def k(v,m):
        return sum((v[i]-v[j])*(m[i]-m[j]) for i,j in itertools.combinations(range(len(v)),2))
    loc=list(map(abs,zz))
    return [sum(zz)<0,k(loc,diff)>0,k(p,diff)>0,sum(body)<0,k(loc,diff[-1:]+diff[:-1])>0,sum(p)>0,len(use),len(use)]

class Cases(unittest.TestCase):
 def check(self,x):
    want=literal(x);got=a.measure(x)[0]
    if want is None:self.assertTrue(np.isnan(got).all())
    else:np.testing.assert_array_equal(got,want)
    return got
 def test_brute(self):
    for seq in itertools.product((1.,2.,3.),repeat=5):
        x=synthetic();x[1,:5,1]=3.;x[1,:5,3]=seq;x[0,:5,4]=[5,4,3,2,1]
        r=self.check(x);x[:,:,:4]*=2
        np.testing.assert_array_equal(self.check(x),r)
 def test_flat(self):
    x=synthetic();x[:,:5,:4]=2
    np.testing.assert_array_equal(self.check(x)[:6],0)
 def test_edge(self):
    x=synthetic();x[:,:5,:4]=[2,3,2,2];lo=self.check(x)
    x[:,:5,:4]=[2,2,1,2];hi=self.check(x)
    self.assertEqual(lo[3],hi[3]);self.assertEqual((lo[0],hi[0]),(1,0))
 def test_gap(self):
    x=synthetic();x[1,2]=np.nan
    self.assertEqual(self.check(x)[6],2);x[1,1]=np.nan;self.check(x)
 def test_mask_roll(self):
    x=synthetic();x[0,2]=np.nan;x[1,0,4]=80
    self.assertEqual(self.check(x)[6],3)
 def test_volume(self):
    x=synthetic();x[0,:,4]*=8
    self.assertEqual(self.check(x)[1],0)
    x[1,:5,4]=[0,1,0,0,0];self.check(x)
    x[1,1,4]=0;self.check(x)
    x[1,1,4]=1;x[0,:5,4]=0;self.check(x)
 def test_no_follow(self):
    x=synthetic();x[:,50]=x[:,0];np.testing.assert_array_equal(self.check(x),self.check(synthetic()))
 def test_invalid(self):
    for c,v in enumerate((0,.1,10,float('inf'),-1)):
        x=synthetic();x[1,2,c]=v
        self.assertEqual(self.check(x)[6],2)
 def test_integer(self):
    z=[1000000,-1000000]*25
    self.assertEqual(a.cross(z,z),2500000000000000)
    self.assertEqual(a.cross(z,[1]*50),0);self.assertEqual(a.cross([1,0],[1,0]),1)
 def test_mutate(self):
    date=pd.date_range('2015-01-01',periods=60)
    d=pd.DataFrame(dict(ticker='IRAO',date=date,rv=.01))
    bars=pd.DataFrame(np.tile(synthetic()[1,:5],(60,1)),columns=a.ORDER)
    bars['timestamp']=[t+pd.Timedelta(minutes=m) for t in date for m in a.AXIS[:5]]
    full=a.personal_features(d,bars)
    self.assertTrue(full.iloc[:41].isna().all().all());self.assertTrue(full.iloc[41:].notna().all().all())
    cut=date[52]
    short=a.personal_features(d[d.date<cut],bars[bars.timestamp<cut])
    self.assertEqual(short.attrs['invalid'],0)
    bars.loc[bars.timestamp>=cut,'low']=1000;d.loc[d.date>=cut,'rv']=0
    later=a.personal_features(d,bars)
    self.assertEqual(later.attrs['invalid'],40)
    for s in (full,later):pd.testing.assert_frame_equal(short,s.loc[short.index],check_exact=True)
    req=pd.DataFrame({'ticker':['IRAO'],'date':[cut]})
    pd.testing.assert_frame_equal(a.append({'IRAO':short},req),a.append({'IRAO':later},req),check_exact=True)
 def test_parent(self):
    fit=a.hierarchy([1.,2.,3.],[0,1,1],[1,1,1])
    np.testing.assert_array_equal(fit['P']['values'],fit['T']['values'])
if __name__=='__main__':unittest.main()
