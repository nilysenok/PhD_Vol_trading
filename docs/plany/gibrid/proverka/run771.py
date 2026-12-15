from core771 import *
from run711 import D,P,repo,INPUT,subprocess,load,seal,hashlib,pd
from pre728 import source
card='docs/plany/gibrid/kartochki/K774_krug771.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','99c47719e:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}771.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def stream():
 seal('SYNTH771.txt')
 assert (D/'TEST771_0.txt').read_text().endswith('OK\n')
 ref=load(D/'support746.csv').set_index(['branch','block','h'])
 INPUT.clear()
 for br,year in [('full',2016),('T2019',2018)]:
  axes,seq,raw=source(year,br)
  if year==2016:first=raw
  else:pd.testing.assert_frame_equal(first,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  prior={h:(set(),set(),[]) for h in H}
  for b,s,F in seq:
   cut=np.datetime64(pd.Period(b).start_time,'D')
   x=morning(axes,s)
   for j in [0,-1]:
    early=[(d[d<s[j]],w[d<s[j]]) for d,w in axes]
    np.testing.assert_equal(x[j],morning(early,s[[j]])[0])
   sha=hashlib.sha256(x.tobytes()).hexdigest()
   for h in H:
    z=ref.loc[br,b,h];t,idx,dates=prior[h]
    assert (len(t),len(idx),len(dates))==(z.days,z.names,z.n)
    if dates:assert max(dates)<cut and str(max(dates))==z['last']
    y,v,m=label(raw,s,h)
    assert (m<=((v<=s[-1])&(s[:,None]<v))).all()
    yield dict(branch=br,block=b,h=h),axes,s,x,sha,y,v,m,F[h]
    if 'Q' in b:
     r,i=np.where(m);t.update(s[r]);idx.update(i);dates.extend(v[m])
   print('done',br,b,flush=True)
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def main():
 moment=[];support=[];gate=[];past={}
 for meta,axes,s,x,sha,y,v,m,F in stream():
  br,b,h=meta.values()
  days,old=past.setdefault((br,h),(set(),[[] for nm in NAMES]))
  ranks={'old':0,'new':0};stable=0
  for i,ticker in enumerate(NAMES):
   for part,a in [('old',np.array(old[i],dtype='<i8').reshape(-1,25)),('new',x[y[:,i]>0,i])]:
    rec,strong=summary(a)
    ranks[part]+=rec['rank']
    if part=='old':stable+=strong
    moment.append(dict(**meta,ticker=ticker,part=part,**rec,sha256=sha))
   if 'Q' in b:old[i].extend(x[m[:,i],i].tolist())
  active=int(len(days)>=22 and min(ranks.values())==17)
  support.append(dict(**meta,days=len(days),**ranks,stable=stable,active=active,strict=int(active and stable==17)))
  if 'Q' in b:days.update(s[(m&(x[:,:,0]==1)).any(1)])
 for (br,h),t in pd.DataFrame(support).groupby(['branch','h']):
  info=dict(branch=br,h=h)
  for pre,col in [('','active'),('f','strict')]:
   a=t[col].to_numpy()
   info[pre+'wins']=a[:-1].sum()
   info[pre+'outer']=a[-1]
   info[pre+'passed']=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))
  gate.append(info)
 for tag,x in [('moments',moment),('support',support),('gate',gate)]:output(tag,x)
 print('PASS')
if __name__=='__main__':main()
