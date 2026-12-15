from run774 import *
from core775 import *
from pre728 import source
card='docs/plany/gibrid/kartochki/K778_krug775.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','ded350f73:'+card],cwd=D)
def output(tag,rec):
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 if tag=='gate':print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 put(D/f'{tag}775.csv',buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def stream():
 seal('SYNTH774.txt');seal('FREEZE774.txt')
 for t in ['files','support','gate']:
  assert hashlib.sha256((P/f'early_774/{t}.csv').read_bytes()).hexdigest() in (repo/card).read_text()
 prev=load(D/'support774.csv').set_index(['branch','block','h','signal']).sort_index()
 gate=load(D/'gate774.csv')
 assert len(gate)==18 and gate.fpassed.all()
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  a,rec=inputs(year)
  cal=[collect(*t) for t in rec];days=np.unique(a.date.to_numpy(dtype='datetime64[D]'))
  hs=history(cal,days)
  if year==2016:past=hs
  else:
   for (d,x),(dd,xx) in zip(past,hs):
    np.testing.assert_equal(d,dd[:len(d)])
    np.testing.assert_equal(x,xx[:len(x)])
  assert hashlib.sha256(np.concatenate([v for d,v in hs]).tobytes()).hexdigest()==load(D/'files774.csv').set_index('branch').loc[br,'sha256']
  _,seq,raw=source(year,br)
  pd.testing.assert_frame_equal(a,raw,check_exact=True)
  for b,s,F0 in seq:
   z=query(hs,s)
   for t in (s[0],s[-1]):check_trim(rec,hs,t)
   sha=hashlib.sha256(z.tobytes()).hexdigest()
   ref=prev.loc[br,b]
   assert len(ref)==9 and (ref.sha256==sha).all()
   yield dict(branch=br,block=b),ref,sha,s,z,a,hs,F0
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 assert pd.concat([load(src).query('year==@y') for y in [2016,2016,2018,2018]],ignore_index=True).equals(pd.DataFrame(INPUT))
def main():
 seal('SYNTH775.txt')
 assert (D/'TEST775_0.txt').read_text().endswith('OK\n')
 support=[];geoms=[];allcounts=[];gate=[];seen={}
 for tag,ref,sha,s,z,a,hs,F0 in stream():
  br,b=tag.values()
  good=dict.fromkeys('abc',True)
  for row in geo(z):
   geoms.append(dict(**tag,**row))
   if row['strong']<2:good[row['signal']]&=row['rank']==row['without']+1 and row['rms']>1e-6
  for h in H:
   y,v,m=label(a,s,h)
   cur=extract(s,v,y,y>0,h,z,hs,F0[h][:,:,1])
   train=seen.setdefault((br,h),[])
   c,d,info=counts(train,cut=s[0])
   cn,dn,_=counts([cur])
   for side,r in [('old',c),('new',cn)]:
    allcounts.extend(dict(**tag,h=h,side=side,**e) for e in r)
   for k in 'abc':
    t=ref.loc[h,k]
    assert (t.days,t.n,t.names)==tuple(info.values())[:3] and (not t.n or info['last']==t['last'])
    row=dict(**tag,h=h,signal=k,**info)
    ok=t.strict and good[k];strict=True
    for side,data,items in [('old',d[k],c),('new',dn[k],cn)]:
     row.update({side+'_'+u:x for u,x in data.items()})
     both=[u[k+'p']+u[k+'n'] for u in items]
     assert (min(both),sum(t0>0 for t0 in both))==(t[side+'_min'],t[side+'_names'])
     for sign in 'pn':
      ok=ok and data[sign+'_days']>=2 and data[sign+'_names']>=9
      strict=strict and data[sign+'_min']>=1
    support.append(dict(**row,active=int(ok),strict=int(ok and strict),sha256=sha))
   if 'Q' in b:train.append(extract(s,v,y,m,h,z,hs,F0[h][:,:,1]))
  print('done',br,b,flush=True)
 for (br,h,k),t in pd.DataFrame(support).groupby(['branch','h','signal']):
  info=dict(branch=br,h=h,signal=k)
  for pre,col in [('','active'),('f','strict')]:
   a=t[col].to_numpy()
   info[pre+'wins']=a[:-1].sum()
   info[pre+'outer']=a[-1]
   info[pre+'passed']=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))
  gate.append(info)
 for tag,x in [('geometry',geoms),('counts',allcounts),('support',support),('gate',gate)]:output(tag,x)
 print('PASS')
if __name__=='__main__':main()
