from core664 import *
from run592 import D,repo,P,read,INPUT,subprocess
from hashlib import sha256
card='docs/plany/gibrid/kartochki/K667_krug664.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','7644934ba:'+card],cwd=D)
assert 'Ran 7 tests' in (D/'TEST664_0.txt').read_text() and '\nOK\n' in (D/'TEST664_0.txt').read_text()
outputs=defaultdict(list)
def emit(tag,key,**data):
 outputs[tag].append(dict(**key,**data))
def block(br,period,d,x):
 events,joint=decode(d,x)
 nt=Counter()
 for name in ALL:
  key=dict(branch=br,block=str(period),ticker=name)
  es=events if name=='ALL' else [e for e in events if e.name==name]
  z=Counter()
  for e in es:
   status='limit' if e.reason=='end' else e.reason
   z[('live' if e.l else 'W')+'_'+status]+=1
   if name!='ALL':emit('episodes',key,origin=str(d[e.origin]),last=str(d[e.origin+e.a]),a=e.a,L=e.l,D=e.d,status=status)
  emit('counts',key,simultaneous=sum(joint.values()) if name=='ALL' else joint[name],episodes=len(es),origins=len(set(e.origin for e in es)),
   **{s+'_'+r:z[s+'_'+r] for s in ('W','live') for r in ('gap','right','replace','exit','limit')})
  buckets=risk(es)
  for (k,state),rows in buckets.items():
   count=Counter(y for o,y in rows)
   emit('risks',key,k=k,state=state,n=len(rows),origins=len({o for o,y in rows}),dates=len({d[o+k] for o,y in rows}),
    **{m:count[m] for m in ['stay','start','replace','exit']})
  for mode in ('row','date'):
   for item in hazards(buckets,mode=='date'):
    emit('hazard',key,k=item[0],weight=mode,**dict(zip(('p','b','t','conditional','first','replacement','left'),[float(y) if y is not None else None for y in item[1:]])))
  for h in [1,5,22]:
   q=stats(es,h+1,buckets)
   b=dict(h=h,min_origins=q['minimum'],first_dates=q['starts'],live_dates=q['occupied'],wait_ok=min(q['minimum'],q['starts'])>=2,live_ok=q['occupied']>=2)
   for label in ('start_lo','start_hi','live_lo','live_hi','unit_lo','unit_hi'):
    b[label.replace('unit','mass')]=q[label]
   emit('bounds',key,**b)
   if name=='ALL':emit('support',key,**b,wait_ok_names=nt[h,'W'],live_ok_names=nt[h,'L'],outer='Q' not in str(period))
   else:
    nt[h,'W']+=b['wait_ok'];nt[h,'L']+=b['live_ok']
def main():
 same={}
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  data=raw[raw.date.dt.year<y].copy()
  del raw
  for per in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]:
   limit=np.datetime64(per.start_time,'D')
   cut=data.loc[data.date<per.start_time].copy()
   d,x=statuses(cut,limit)
   assert max(d)<limit
   alter=data.copy();alter.loc[alter.date>=per.start_time,'rv']=1.234
   for other in (data,alter):
    d2,x2=statuses(other,limit)
    np.testing.assert_array_equal(d,d2);np.testing.assert_array_equal(x,x2)
    assert decode(d,x)==decode(d2,x2)
   digest=sha256(d.tobytes()+x.astype('i1').tobytes()).hexdigest()
   assert same.setdefault(limit,digest)==digest
   emit('cuts',dict(branch=br,block=str(per)),n=len(d),first=d[0],last=d[-1],status_sha=digest)
   block(br,per,d,x)
   print(br,per,d[-1],digest,flush=True)
 t=pd.DataFrame(outputs['support'])
 for (br,h),u in t.groupby(['branch','h']):
  a=u[~u.outer];b=u[u.outer]
  emit('summary',dict(branch=br,h=h),wait_ok=a.wait_ok.sum(),live_ok=a.live_ok.sum(),outer=bool(b.wait_ok.iat[0] and b.live_ok.iat[0]))
 print(pd.DataFrame(outputs['summary']))
 outputs['input']=INPUT
 for k,v in outputs.items():
  pd.DataFrame(v).to_csv(D/(k+'664.csv'),index=False,mode='x')
  print(k,len(v))
if __name__=='__main__':main()
