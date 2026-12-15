import core705 as k
from core705 import NAMES,H,fsum,eq,np
OLD=k.RULES
RULES=OLD+['N'+r for r in k.R[1:]]+['G'+r for r in k.FAM.values()]+['NI','GI']
FAM={label:'N'+r for label,r in k.FAM.items()}
AGAINST={}
for label,r in k.FAM.items():
 peer=set(k.AGAINST[label])
 AGAINST[label]=peer|{'N'+s for s in peer if 'N'+s in RULES}|{r,'G'+r,'NI','GI'}
 assert FAM[label] not in AGAINST[label] and not AGAINST[label]-set(RULES)
assert len(set(RULES))==53
def verify_one(bank):
 n=bank['0',0][0]
 a=fsum(bank['0',0][2][:3])
 parts={}
 for key in '0'+k.COLS:
  leaves=[(nobs,vec) for (ch,state),(nobs,dates,vec) in bank.items() if key==ch]
  assert sum(v[0] for v in leaves)==n
  parts[key]=[fsum((m+22/len(leaves))*u[j] for m,u in leaves)/(n+22) for j in range(3)]
 means=[fsum(parts[ch][j] for j,ch in enumerate(word)) for word in k.R]
 assert a>0 and np.isfinite(a)
 diff=max(abs(v/a-1.) for v in means)
 assert diff<=1.e-11
 return a,diff,means
def normalize(rows,cells):
 sources={}
 for item in cells:
  point=item['ticker'],item['h']
  sources.setdefault(point,{})[item['flag'],item['state']]=item['n'],item['dates'],[item[f'm{j}'] for j in range(3)]
 result=[];peak=0.
 for h in H:
  group=[x for x in rows if x['h']==h]
  ready={r['ticker']:verify_one(sources[r['ticker'],h]) for r in group if r['ready']}
  n=len(ready)
  common=fsum(v[0] for v in ready.values())/n if n else 1.
  assert common>0 and np.isfinite(common)
  if n:
   for j in range(len(k.R)):
    delta=abs(fsum(v[2][j]/common for v in ready.values())/n-1.)
    assert delta<=1.e-11
    peak=max(peak,delta)
  for row in group:
   name=row['ticker']
   a,err,_=ready.get(name,(1.,0.,None))
   result.append(dict(branch=row['branch'],block=row['block'],h=h,ticker=name,ready=row['ready'],personal=a,common=common,prepared=n,error=err))
 return result,peak
def transform(allold,flags,prepared):
 assert list(NAMES)==[r['ticker'] for r in prepared]
 good=flags[:,:,0].astype(bool)&np.array([bool(r['ready']) for r in prepared])
 xp=allold[:,:,1]
 out=np.empty((*xp.shape,len(RULES)))
 out[:,:,:len(OLD)]=allold
 div={}
 for mode,tag in [('N','personal'),('G','common')]:
  denom=np.where(good,np.array([r[tag] for r in prepared])[None,:],1.)
  div[mode]=denom
  for i,s in enumerate(RULES[len(OLD):],start=len(OLD)):
   if s[0]!=mode:continue
   source=xp if s[1]=='I' else allold[:,:,OLD.index(s[1:])]
   out[:,:,i]=np.where(good,source/denom,xp)
 eq(allold[:,:,OLD.index('000')]/div['N'],xp)
 assert np.isfinite(out).all() and (out>0).all()
 return out,div
def interact(y,mat,div):
 keep=y>0;assert keep.sum(0).min()>0
 w=keep/(17*keep.sum(0))
 xp=mat[:,:,1]
 result=[]
 def gain(f):return y/xp-y/f+np.log(xp/f)
 for r in k.FAM.values():
  x=mat[:,:,OLD.index(r)]
  for mode,d in div.items():
   a=gain(x);b=gain(mat[:,:,RULES.index(mode+'I')])
   c=(d-1)*(y/xp-y/x)
   e=gain(mat[:,:,RULES.index(mode+r)])
   eq((a+b+c)[keep],e[keep])
   vals=[fsum(z[keep]*w[keep]) for z in [a,b,c,e]]
   eq(fsum(vals[:3]),vals[-1])
   result.append(dict(signal=r,mode=mode,**dict(zip(('raw','shift','cross','total'),vals))))
 return result
def verdict(label,t,names):
 test=np.array([t[s]-t[FAM[label]]>1.e-10 for s in AGAINST[label]]).all(0)
 wins=int(test[:-1].sum())
 return dict(wins=wins,outer=bool(test[-1]),names=names,passed=bool(test[-1] and names>=9 and 4*wins>=3*(len(test)-1)))
