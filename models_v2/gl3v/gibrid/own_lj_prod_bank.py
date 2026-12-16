"""Immutable own-issue teacher ledger; no source access or loss calculation."""
from hashlib import sha256
import numpy as np
import pandas as pd

H=(1,5,22)


def freeze(arrays):
    result={}
    for key,value in arrays.items():
        a=np.array(value,copy=True);a.flags.writeable=False;result[key]=a
    return result


def digest(arrays):
    value=sha256()
    for key,a in sorted(arrays.items()):
        a=np.asarray(a)
        value.update(key.encode());value.update(str(a.dtype).encode())
        value.update(str(a.shape).encode());value.update(np.ascontiguousarray(a).tobytes())
    return value.hexdigest()


class TeacherBank:
    def __init__(self,branch,names):
        if branch not in ('full','T2019') or len(names)!=17:raise ValueError('branch/universe')
        self.branch=branch;self.names=tuple(names);self.issues={};self.closed=set()
        self.history16={h:[] for h in H};self.history19={h:[] for h in H}
        self.receipts=[]

    def record(self,arrays):
        h=int(arrays['h']);s=np.datetime64(arrays['s'].item(),'D')
        if h not in H or str(arrays['branch'].item())!=self.branch:raise ValueError('issue scope')
        if tuple(arrays['names'])!=self.names:raise ValueError('issue names')
        quarter=str(pd.Period(pd.Timestamp(s),freq='Q'))
        key=(h,str(s))
        if key in self.issues or quarter in self.closed:raise ValueError('duplicate/late issue')
        self.issues[key]=(freeze(arrays),digest(arrays))
        return key

    def close_quarter(self,quarter,receipts,cut):
        q=pd.Period(quarter,freq='Q');cut=np.datetime64(cut,'D')
        end=np.datetime64(q.end_time,'D')
        if cut<=end or str(q) in self.closed:raise ValueError('quarter close')
        if self.closed and q<=max(pd.Period(x,freq='Q') for x in self.closed):
            raise ValueError('quarter receipt cannot rewind')
        known={key for key,(a,_) in self.issues.items()
               if pd.Period(pd.Timestamp(a['s'].item()),freq='Q')==q}
        if set(receipts)-known:raise ValueError('unissued target receipt')
        accepted={h:[] for h in H}
        for key in sorted(known,key=lambda k:(k[0],k[1])):
            a,sealed=self.issues[key]
            if digest(a)!=sealed:raise ValueError('teacher mutation')
            if key not in receipts:continue  # Permanently discarded at this quarter close.
            packet=receipts[key];y=np.asarray(packet['Y']);v=np.asarray(packet['v'])
            received=np.asarray(packet['received_at'])
            if y.shape!=(1,17) or v.shape!=y.shape or received.shape!=y.shape:raise ValueError('receipt shape')
            s=np.datetime64(a['s'].item(),'D');h=key[0]
            finite=np.isfinite(y)&~np.isnat(v)&~np.isnat(received)
            if np.any(finite&((v>received)|(received>=cut))):raise ValueError('unavailable target')
            good=finite&(y>0)&(s<v)&(v<=end)
            good&=~((np.array(self.names)=='IRAO')[None,:]&(v==np.datetime64('2015-01-20')))
            accepted[h].append((a,y,v,good))
        for h,items in accepted.items():
            for prefix,ready,zkey,parent in [('16','ready16','z16','XP'),('19','ready19','z19','T0')]:
                records=[]
                for a,y,v,good in items:
                    _,ids=np.where(good&a[ready])
                    for i in ids:
                        ratio=(np.array([y[0,i]/a[k][0,i] for k in ('XP','O','T0','R')])
                               if prefix=='16' else y[0,i]/a[parent][0,i])
                        records.append((a['s'].item(),v[0,i],i,a[zkey][0,i],ratio))
                if records:
                    records.sort(key=lambda r:(r[0],r[2]))
                    s,v,i,z,rho=zip(*records)
                    entry=(np.array(s,dtype='datetime64[D]'),np.array(v,dtype='datetime64[D]'),
                           np.array(i),np.array(z),np.array(rho))
                    if not ((entry[0]<entry[1])&(entry[1]<cut)).all():raise ValueError('maturity')
                    target=self.history16 if prefix=='16' else self.history19
                    for value in entry:value.flags.writeable=False
                    target[h].append(entry)
        self.closed.add(str(q))
        self.receipts.append(dict(quarter=str(q),archive_admission_cut=str(cut),
                                  issued=len(known),received=len(receipts)))
