from core741 import *
from pre740 import D,P,repo,subprocess,pd,frozen,sha,load,paired,H,features,target,coverage
card='docs/plany/gibrid/kartochki/K744_krug741.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','963886fcd:'+card],cwd=D)
def output(tag,entries):
 x=pd.DataFrame(entries)
 path=D/f'{tag}741.csv'
 y=x[x.block.str.startswith('2015')].drop(columns='branch')
 pd.testing.assert_frame_equal(y.iloc[:len(y)//2].reset_index(drop=True),y.iloc[len(y)//2:].reset_index(drop=True),check_exact=True)
 buf=x.to_csv(index=False).encode()
 if path.exists():assert path.read_bytes()==buf
 else:x.to_csv(path,mode='x',index=False)
 print(tag,len(entries))
def run():
 frozen('SYNTH741.txt');frozen('ISSUED740.txt');frozen('PREFREEZE740.txt');frozen('PREFREEZE728.txt')
 assert '\nOK\n' in (D/'TEST741_0.txt').read_text()
 ref=load(D/'replay728.csv').set_index(['branch','block','h'])
 pars=load(D/'params740.csv').set_index(['branch','block','h','rule']).sort_index()
 sup=load(D/'support740.csv').set_index(['branch','block','h'])
 mask=load(D/'masks740.csv').set_index(['branch','block'])
 states=[];spec=[];special=[];pairs=[];axes=[];cov=[]
 for meta,days,z,parent,cuts,ax,raw,m,digest in paired():
  br,b=meta.values()
  assert mask.at[(br,b),'sha256']==digest
  cov.extend(coverage(meta,days,m))
  if b=='2015Q1':hist={h:[] for h in H}
  for j,h in enumerate(H):
   key=br,b,h
   base=dict(**meta,h=h)
   assert sha(z[0][:,:,j])==ref.at[key,'sha']
   f=parent[h][:,:,1]
   X=features(m,z,f,h)
   for ix,alt,mm in cuts:np.testing.assert_equal(features(mm,alt,f[[ix]],h),X[[ix]])
   old=pars.loc[key].loc[labels]
   q=sup.loc[key]
   data=dict(**base,T=0,n=0,names=0,last='',active=int(q.active))
   if hist[h]:
    s,i,v,x=map(np.concatenate,zip(*hist[h]))
    assert v.max()<days[0]
    data.update(T=len(np.unique(s)),n=len(s),names=len(np.unique(i)),last=str(v.max()))
    assert np.all(old['last']==data['last'])
    info,sv,extra,model=train(s,i,x,special=b=='2015Q2' and h==22)
    assert (old['rank']==info['r']).all()
    assert info['stable'] and info['zstable']
    theta=old.theta.to_numpy()
    data.update(**info,spread=np.ptp(abs(theta)))
    if extra:
     assert extra['valid']
     special.append(dict(**base,dim=extra['residual'],q=extra['q'],grank=extra['dim'],error=extra['distance']))
    for kind,a in sv.items():spec.extend(dict(**base,kind=kind,j=k,value=t) for k,t in enumerate(a,1))
    row,id0=np.nonzero(m[0]&np.isin(np.arange(17),np.unique(i)))
    a0,p0=analyse(model,days[row],id0,X[row,id0],theta)
    for t in a0:
     rec=old.loc[t['rule']]
     assert abs(rec.rms-t['rms'])<=1.e-9*(1+abs(rec.rms)) and rec.clipped==t['clipped'] and rec.identified
     axes.append(dict(**base,**t))
    for t in p0:
     pair=dict(**base,a=t.pop('left'),b=t.pop('right'),**t)
     pairs.append(pair)
   else:assert old['last'].isna().all()
   states.append(data)
   assert data['T']==q.training_days and data['names']==q.trained and (old.n==data['n']).all() and (old.training_days==data['T']).all()
   assert int(data['T']>=22 and data['names']==17 and q.personal>0)==q.active
   if 'Q' in b:
    _,v,use=target(ax,days,m[0],h)
    j0,k=np.nonzero(use)
    assert (v[use]<=days[-1]).all() and (days[j0]<v[use]).all()
    hist[h].append((days[j0],k,v[use],X[use]))
 pd.testing.assert_frame_equal(pd.DataFrame(cov),load(D/'coverage740.csv'),check_dtype=False,check_exact=True)
 for name,tab in zip(('summary','special','spectrum','axes','pairs'),(states,special,spec,axes,pairs)):output(name,tab)
 print(pd.DataFrame(special))
 print(pd.DataFrame(states).query('bound<=1').to_string(index=False))
 print(pd.DataFrame(pairs).query('match==1').to_string(index=False))
 print('PASS')
if __name__=='__main__':run()
