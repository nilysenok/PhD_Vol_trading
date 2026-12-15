from core766 import *
from run765 import D,P,repo,INPUT,subprocess,load,seal,hashlib,pd,gzip,put,signals
from pre728 import source
card='docs/plany/gibrid/kartochki/K769_krug766.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','d63928315:'+card],cwd=D)
def output(tag,rec):
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 if tag=='gate':print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 put(D/f'{tag}766.csv',buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def verify():
 seal('FREEZE765.txt')
 for tag,sha in [('files','e607a39e6383517dc351f606e8c27aa942ac76fc1eea1fe89897da2f0ee2a5d1'),('support','e9eb2db22a4796e2440507270f4a21eb5c477779bb47ca21fcadbc63865fd9fe'),('gate','3a4491882e846a6d761f0de266cb3284acf36a7497fcf788ebcf93c4385d0559')]:
  assert hashlib.sha256((P/f'early_765/{tag}.csv').read_bytes()).hexdigest()==sha
 g=load(D/'gate765.csv')
 assert len(g)==18 and g.passed.all() and g[g.signal!='S'].fpassed.all()
 return load(D/'support765.csv').set_index(['branch','block','h','signal']).sort_index()
def raw766(br,year):
 axes,seq,raw=source(year,br)
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 ref=load(src).query('year==@year').reset_index(drop=True)
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT[-17:]),ref,check_exact=True)
 path=repo.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
 cond=[('date','>=',pd.Timestamp(2014,1,1)),('date','<',pd.Timestamp(year+1,1,1)),('ticker','in',list(NAMES))]
 x=pd.read_parquet(path,columns=['ticker','date','rv','jump','bv'],filters=cond).sort_values(['ticker','date']).reset_index(drop=True)
 for nm,a in x.groupby('ticker'):
  assert hashlib.sha256(pd.util.hash_pandas_object(a,index=False).to_numpy().tobytes()).hexdigest()==ref.set_index('ticker').loc[nm,'sha']
 jump=x[['ticker','date','jump']].copy();del x
 z=join(raw,jump)
 data=gzip.decompress((D/f'daily765_{year}.gz').read_bytes())
 assert hashlib.sha256(data).hexdigest()==load(D/'files765.csv').set_index('branch').loc[br,'sha256']
 table=np.frombuffer(data,dtype='<i8').reshape(len(raw),32)
 hs=[(ds,table[raw.ticker==nm]) for nm,(ds,_) in zip(NAMES,axes)]
 return z,seq,hs
def main():
 seal('SYNTH766B.txt')
 assert (D/'TEST766_0.txt').read_text().endswith('OK\n')
 prev=verify();INPUT.clear()
 support=[];geo=[];counts=[];gate=[]
 for br,yend in [('full',2016),('T2019',2018)]:
  z,seq,hs=raw766(br,yend)
  if br=='full':first=z
  else:pd.testing.assert_frame_equal(first,z[z.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  hist={}
  for b,s,F in seq:
   tag=dict(branch=br,block=b)
   x=query(hs,s)
   sha=hashlib.sha256(x.tobytes()).hexdigest()
   assert (prev.loc[(br,b),'sha256']==sha).all()
   good={}
   for k in 'lsw':
    good[k]=True
    for st,(num,r,r0,u,t) in enumerate(geometry(x,k)):
     geo.append(dict(**tag,signal=k,strong=st,n=num,rank=r,without=r0,raw=u,rms=t))
     good[k]&=r==r0+1 and t>1e-6
   for h in H:
    y,v,m,pos,ordn=settle(z,s,h)
    allhist=hist.setdefault((h,''),[])
    a,c=aggregate(allhist,s[0])
    last=str(max(max(i[2]) for i in allhist)) if allhist else ''
    for k in 'lsw':
     key=dict(**tag,h=h,signal=k)
     r=prev.loc[br,b,h,k.upper()]
     assert (r.days,r.n,r.names)==(a['days'],c[:,0].sum(),a['names'])
     assert not r.n or r['last']==last
     row=dict(**key,days=r.days,n=r.n,names=r.names,last=last)
     ok=good[k] and (r.active if k=='s' else r.strict)
     exact=k!='s'
     use=usable(x,k)
     w=(y>0)&(x[:,:,signals[k.upper()]]!=0)
     assert (w<=use).all() and (r.new_days,r.new_names,r.new_min,r.personal)==(w.any(1).sum(),w.any(0).sum(),w.sum(0).min(),(y>0).sum(0).min())
     old=hist.setdefault((h,k),[])
     for side,parts in [('old',old),('new',[extract(s,v,use&(y>0),pos,ordn)])]:
      d,col=aggregate(parts,s[0] if side=='old' else None)
      row.update({side+'_'+nm:t for nm,t in d.items()})
      ok=ok and valid(d);exact=exact and col[:,1:].min()>0
      for nm,values in zip(NAMES,col):
       counts.append(dict(**key,side=side,ticker=nm,**dict(zip(['n','zero','positive','ordinary'],values))))
     row.update(active=int(ok),strict=int(ok and exact),sha256=sha)
     support.append(row)
     if 'Q' in b:old.append(extract(s,v,use&m,pos,ordn))
    if 'Q' in b:allhist.append(extract(s,v,m,pos,ordn))
   print('done',br,b,flush=True)
 for (br,h,k),t in pd.DataFrame(support).groupby(['branch','h','signal']):
  info=dict(branch=br,h=h,signal=k)
  for pre,col in [('','active'),('f','strict')]:
   a=t[col].to_numpy()
   info[pre+'wins']=a[:-1].sum()
   info[pre+'outer']=a[-1]
   info[pre+'passed']=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))
  gate.append(info)
 for tag,x in [('geometry',geo),('counts',counts),('support',support),('gate',gate)]:output(tag,x)
 print('PASS')
if __name__=='__main__':main()
