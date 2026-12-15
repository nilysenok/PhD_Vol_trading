from core696 import *
from run592 import D,repo,P,pd,subprocess,read,hashlib,INPUT
card='docs/plany/gibrid/kartochki/K699_krug696.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','43c0dc8ed:'+card],cwd=D)
def check():
 assert 'Ran 6 tests' in (D/'TEST696_0.txt').read_text() and '\nOK\n' in (D/'TEST696_0.txt').read_text()
 for tag in ('freeze','source','params'):
  name=tag+'618.csv';sig=hashlib.sha256((D/name).read_bytes()).hexdigest()
  assert sig+'  '+name in (D/'SHA618.txt').read_text()
def frame(k):return pd.read_csv(D/(k+'618.csv'),dtype={'block':str},float_precision='round_trip')
def parts(y,end):
 return [pd.Period(y,freq='Y')] if y==end else list(pd.period_range(f'{y}Q1',f'{y}Q4',freq='Q'))
def write(tag,items):
 pd.DataFrame(items).to_csv(D/(tag+'696.csv'),mode='x',index=False)
def axes(raw):
 return [raw[raw.ticker==i].date.to_numpy(dtype='datetime64[D]') for i in NAMES]
def prepare():
 check()
 f=frame('freeze').set_index(['branch','block','h','rule'],verify_integrity=True).sort_index()
 result=[];keys=[];prior={};linked={}
 for branch,end in [('full',2016),('T2019',2018)]:
  raw=read(end)[['ticker','date']].copy()
  calendar=axes(raw);previous=set()
  for y in range(2015,end+1):
   cut=raw[raw.date.dt.year<=y].copy()
   a=panel(calendar,y)
   b=panel(axes(cut),y)
   for x,z in zip(a,b):np.testing.assert_equal(x,z)
   info,s,k,v=b
   assert not previous.intersection(s);previous.update(s)
   for tag,arr in [('s',s),('keep',k),('v',v)]:
    sha=hashlib.sha256(arr.tobytes()).hexdigest()
    assert linked.setdefault((tag,y),sha)==sha
   row=dict(branch=branch,year=y,**info);result.append(row);print(row,flush=True)
   n=0
   for p in parts(y,end):
    z=s[(s>=np.datetime64(p.start_time,'D'))&(s<=np.datetime64(p.end_time,'D'))];n+=len(z)
    for h in H:
     for code in ('T','XP'):
      item=f.loc[(branch,str(p),h,code)]
      assert item.days==len(z) and len(item.sha256)==64
      assert prior.setdefault((str(p),h,code),item.sha256)==item.sha256
      keys.append(dict(branch=branch,block=str(p),h=h,rule=code,n=len(z),sha=item.sha256))
   assert n==len(s)
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),frame('source'))
 assert len(keys)==108
 write('coverage',result);write('keys',keys);write('source',INPUT)
 print('PASS')
if __name__=='__main__':prepare()
