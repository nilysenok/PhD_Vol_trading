"""Independent injected positive teachers/partial name; no real kernels or panels."""
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import sys,json,builtins
DOC=Path(__file__).resolve().parents[1]/'civil_provider_dev';sys.path.insert(0,str(DOC))
import adapter,self_test
ORIGINAL=adapter.replay;seen={'positive_closes':0,'nextfit_checks':0,'rows':0}

def wrapped(frame,tag,year,api,emit,emit_issue):
    np,pd=api['np'],api['pd'];names=tuple(sorted(frame.ticker.unique()))
    days=list(pd.to_datetime(['2014-12-29','2014-12-30','2016-01-04']))
    for q in range(1,5):days.extend(pd.bdate_range(f'2015-{3*q-2:02d}-05',periods=28))
    missing=days[8]
    frame=pd.DataFrame([(name,d,1.+i/100.,0.) for d in sorted(set(days)) for i,name in enumerate(names) if not(name==names[-1] and d==missing)],columns=['ticker','date','rv','jump'])
    def labels(panel,origins,names,h):
        y=np.full((len(origins),17),np.nan);v=np.full(y.shape,np.datetime64('NaT','D'))
        for i,name in enumerate(names):
            z=panel[panel.ticker==name].sort_values('date');d=z.date.to_numpy('datetime64[D]');value=z.rv.to_numpy()
            for k,s in enumerate(origins):
                j=int(d.searchsorted(s))
                if j<len(d) and d[j]==s and j+h<len(d):y[k,i]=value[j+h];v[k,i]=d[j+h]
        return y,v
    BaseBank,BaseModel=api['Bank'],api['Model']
    class Bank(BaseBank):
        def __init__(self,*args):super().__init__(*args);self.closed=[]
        def close_quarter(self,q,receipts,cut):
            assert all(str(pd.Period(pd.Timestamp(k[1]),freq='Q'))==q for k in receipts)
            n=0
            for h in (1,5,22):
                rows=[]
                for key,packet in receipts.items():
                    if key[0]!=h:continue
                    issued=self.issues[key][0];good=(packet['Y']>0)&(packet['v']<cut)&issued['ready19']
                    for i in np.flatnonzero(good[0]):
                        assert packet['v'][0,i]>issued['s'][0]
                        assert np.isfinite(issued['T0'][0,i]) and issued['T0'][0,i]>0
                        rows.append((issued['s'][0],packet['v'][0,i],i,issued['z19'][0,i],packet['Y'][0,i]/issued['T0'][0,i]))
                if rows:
                    s,v,i,z,rho=zip(*rows);self.history19[h].append((np.array(s),np.array(v),np.array(i),np.array(z),np.array(rho)));n+=len(rows)
                    z16=[];r16=[]
                    for ss,vv,ii,zz,rr in rows:
                        issued=self.issues[h,str(ss)][0];target=rr*issued['T0'][0,ii]
                        z16.append(issued['z16'][0,ii]);r16.append([target/issued[k][0,ii] for k in ('XP','O','T0','R')])
                    self.history16[h].append((np.array(s),np.array(v),np.array(i),np.array(z16),np.array(r16)))
            assert n>0;seen['positive_closes']+=1;seen['rows']+=n;self.closed.append(q)
    class Model(BaseModel):
        def __init__(self,branch,prefix,bank,cut):
            if str(cut)>'2015-01-01':
                prior=str(pd.Period(pd.Timestamp(cut),freq='Q')-1)
                assert bank.closed[-1]==prior and any(bank.history19.values())
                seen['nextfit_checks']+=1
            super().__init__(branch,prefix,bank,cut)
        def issue(self,*args):
            packets=super().issue(*args)
            for p in packets:p['ready16'][:]=True;p['ready19'][:]=True
            return packets
    def merged(history,label,arrays):
        width=16 if label=='bank16' else 19
        for k,pos in [('s',0),('v',1),('i',2),('z',3),('rho',4)]:
            if history:arrays[label+'_'+k]=np.concatenate([entry[pos] for entry in history])
            else:arrays[label+'_'+k]=np.empty((0,width)) if k=='z' else np.empty((0,4)) if k=='rho' and width==16 else np.empty(0,dtype='datetime64[D]' if k in ('s','v') else int if k=='i' else float)
    api.update(Model=Model,Bank=Bank);api['old'].p.labels=labels;api['old'].merged=merged
    return ORIGINAL(frame,tag,year,api,emit,emit_issue)

original_import=builtins.__import__
def guarded(name,*args,**kwargs):
    if name.startswith('models_v2'):raise AssertionError('project kernel/source import forbidden')
    return original_import(name,*args,**kwargs)
with patch.object(builtins,'__import__',guarded),patch.object(adapter,'replay',wrapped):self_test.mock_replay()
assert seen['positive_closes']==seen['nextfit_checks']==4 and seen['rows']>0
Path(__file__).with_name('positive_validation.json').write_text(json.dumps(dict(passed=True,**seen,partial_name=True,actual_source_imports=0,historical_values_read=0),indent=2)+'\n')
print('PASS independent positive warm teachers/nonempty bank/partial-name/close-before-nextfit')
