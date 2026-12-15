"""Independent authorized R10B computation; no primary implementation or result reads."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
from fractions import Fraction
import numpy as np
import pandas as pd
from inputs import read_inputs,HERE,DOC,frame_digest
from certificate_io import NAMES
from labels import observed_days,from_queries
from intervals import qlike_bounds
from aggregate import reduce_cells,parents,partition_risk,bit_bounds,information_gain,target_status


def fp(x):return dict(numerator=str(x.numerator),denominator=str(x.denominator))
def pair(x):return [fp(x.lower),fp(x.upper)]


def make_labels(base,s01,bars):
    query=base[['ticker','date']];axis=s01[['ticker','date']];days={};physical=[]
    for t,b in bars.items():
        a=pd.DatetimeIndex(axis.loc[axis.ticker.eq(t),'date']);q=pd.DatetimeIndex(query.loc[query.ticker.eq(t),'date']);pos=a.searchsorted(q,side='left')-1
        needed=a[pos[pos>=0]];keep=b.timestamp.dt.normalize().isin(needed)
        days[t]=observed_days(b.loc[keep].reset_index(drop=True))
    labels=from_queries(query,axis,days)
    for t in NAMES:
        own=labels[labels.ticker.eq(t)];b=bars[t]
        for quarter in [1,2,3,4]:
            row=own[own.quarter.eq(quarter)].iloc[0];date=row.date
            # Materially remove current/future rows, then find d again on the truncated axis.
            ax=axis[axis.ticker.eq(t)&axis.date.lt(date)].copy();trimmed=b.loc[b.timestamp.lt(date)].copy()
            d=ax.date.max() if len(ax) else pd.NaT
            last=trimmed.loc[trimmed.timestamp.dt.normalize().eq(d)].copy()
            fresh=from_queries(pd.DataFrame(dict(ticker=[t],date=[date])),ax,{t:observed_days(last)})
            for col in ['d','M','Z','reason','quarter']:assert fresh[col].iloc[0]==row[col],(t,quarter,col)
            physical.append(dict(ticker=t,quarter=quarter,t=date,d=d,passed=True))
    assert len(physical)==68
    labels[['date','d','reason','Z','M','ticker','quarter']].to_csv(HERE/'LABELS.csv',index=False)
    proof=labels.copy()
    for col in ['lower','upper','power','work']:
        if col in proof:proof[col]=proof[col].map(lambda v: '' if pd.isna(v) else str(int(v)))
    proof.to_csv(HERE/'LABEL_CERTIFICATES.csv',index=False)
    pd.DataFrame(physical).to_csv(HERE/'PHYSICAL_PREFIX.csv',index=False)
    return labels


def compute(authorized,work=128,q=96,block=16):
    assert authorized,'Separate R10B authorization required'
    start=perf_counter();base,F,s,bars,inventory,manifest=read_inputs(authorized=authorized)
    manifest.to_csv(HERE/'INPUTS.csv',index=False)
    print('INPUTS accepted',F.shape,'seconds',perf_counter()-start,flush=True)
    labels=make_labels(base,s,bars)
    assert labels[['ticker','date']].equals(base[['ticker','date']])
    tick=pd.Categorical(labels.ticker,categories=NAMES,ordered=True).codes.astype(np.int64)
    counts=np.bincount(tick,minlength=17);assert (counts==252).all()
    H=4*tick+labels.quarter.to_numpy(np.int64)-1;M=2*H+labels.M.to_numpy(np.int64);Z=2*M+labels.Z.to_numpy(np.int64)
    hN,mN,zN=68,136,272;lo=np.zeros((zN,F.shape[1]),object);hi=lo.copy();cn=None
    y=base.rv.to_numpy(float)[:,None]
    for a in range(0,F.shape[1],block):
        b=min(F.shape[1],a+block);l,u=qlike_bounds(y,F[:,a:b],work=work,q=q)
        l,u,c=reduce_cells(l,u,Z,zN);lo[:,a:b]=l;hi[:,a:b]=u
        if cn is None:cn=c
        else:np.testing.assert_array_equal(cn,c)
        print('QLIKE columns',b,'elapsed',perf_counter()-start,flush=True)
    ml,mh=parents(lo,hi,np.arange(zN)//2,mN);hl,hh=parents(ml,mh,np.arange(mN)//2,hN)
    mn=cn.reshape(-1,2).sum(1);hn=mn.reshape(-1,2).sum(1)
    zs=np.repeat(np.arange(17),16);ms=np.repeat(np.arange(17),8);hs=np.repeat(np.arange(17),4)
    CZ,wz=partition_risk(lo,hi,zs,counts,q=q,names=17,cell_counts=cn)
    CM,wm=partition_risk(ml,mh,ms,counts,q=q,names=17,cell_counts=mn)
    CH,wh=partition_risk(hl,hh,hs,counts,q=q,names=17,cell_counts=hn)
    Vmiss,rawmiss=information_gain(ml,mh,mn[::2],mn[1::2],hs,counts,q=q,names=17)
    Vbit,Ubit,status,rawbit=bit_bounds(lo,hi,cn[::2],cn[1::2],ms,counts,q=q,names=17)
    globalmiss=CH.subtract(CM);globalbit=CM.subtract(CZ)
    Vmiss=Vmiss.intersect(globalmiss);Vbit=Vbit.intersect(globalbit)
    assert CH.upper>=CM.lower and CM.upper>=CZ.lower and Vbit.lower<=Ubit.upper
    bounds=dict(C_H=CH,C_M=CM,C_Z=CZ,V_missing=Vmiss,V_bit=Vbit,U_bit=Ubit)
    cells=[]
    for part,l,u,n,w in [('H',hl,hh,hn,wh),('M',ml,mh,mn,wm),('Z',lo,hi,cn,wz)]:
        for g in range(len(n)):
            if not n[g]:continue
            multiplier={'H':4,'M':8,'Z':16}[part];i=g//multiplier;rem=g%multiplier
            if part=='H':key=[NAMES[i],str(rem+1)]
            elif part=='M':key=[NAMES[i],str(rem//2+1),str(rem%2)]
            else:key=[NAMES[i],str(rem//4+1),str((rem//2)%2),str(rem%2)]
            exact=w['exact_index'][g]
            cells.append(dict(partition=part,key=key,n=str(n[g]),power=str(q),lo=list(map(str,l[g])),hi=list(map(str,u[g])),upper_code=str(w['upper_witness'][g]),possible_codes=list(map(str,w['possible'][g])),exact_code=None if exact is None else str(exact)))
    out=dict(version=1,integer_encoding='decimal-string',bounds={k:pair(v) for k,v in bounds.items()},witness=dict(cells=cells),raw_bounds=dict(global_missing=pair(globalmiss),global_bit=pair(globalbit)),metadata=dict(work=str(work),q=str(q),rows='4284',actions='1053',source_forecast_sha=manifest.loc[manifest.kind.eq('matrix'),'sha256'].iloc[0],labels_sha=frame_digest(labels[['ticker','date','d','M','Z','reason','quarter']]),seconds=perf_counter()-start,primary_implementation_read=False))
    blob=json.dumps(out,separators=(',',':')).encode()
    with gzip.open(HERE/'INDEPENDENT.json.gz','wb') as stream:stream.write(blob)
    pd.DataFrame([dict(name=k,status=target_status(bounds[k]),lower=str(bounds[k].lower),upper=str(bounds[k].upper)) for k in ['C_H','C_M','C_Z']]).to_csv(HERE/'TARGETS.csv',index=False)
    proof=dict(status='INDEPENDENT_COMPUTED_PENDING_PRIMARY_COMPARISON',rows=4284,actions=1053,cells=4284*1053,work=work,q=q,labels=4284,physical_prefixes=68,byte_sha=hashlib.sha256(blob).hexdigest(),bit_inequality=status,seconds=perf_counter()-start)
    (HERE/'COMPUTE.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--authorized',action='store_true');p.add_argument('--work',type=int,default=128);p.add_argument('--q',type=int,default=96);p.add_argument('--block',type=int,default=16);a=p.parse_args();compute(a.authorized,a.work,a.q,a.block)
