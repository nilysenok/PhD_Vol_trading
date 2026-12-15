from pathlib import Path
import hashlib
p=Path('docs/plany/gibrid/proverka')
s=(p/'krug579.py').read_text().replace('579','581').replace('K582','K584')
s=s.replace("CARD_SHA=hashlib.sha256(subprocess.check_output(['git','show','1750a9fcf:docs/plany/gibrid/kartochki/K584_krug581.md'],cwd=ROOT)).hexdigest()", "CARD_SHA=hashlib.sha256(subprocess.check_output(['git','show','ffa62e11d:docs/plany/gibrid/kartochki/K584_krug581.md'],cwd=ROOT)).hexdigest()")
s=s.replace("FIELDS=('x5','x22','x63','t5','t22','t63','N1','N2')", "FIELDS=('x5','x22','x63','t5','t22','t63','N1','N2')\nimport solver581 as solver\nLOADINGS={};LOAD_ROWS=[];SOLUTIONS=[]")
a=s.index('def pairs(raw):');b=s.index('\ndef early():',a)
s=s[:a]+'''def fixed_loadings(raw):
    # Query dates only; neither B nor Y enters this prehistory.
    q=raw.loc[raw.date.lt(START),['ticker','date']].drop_duplicates().copy()
    q=append(STATES[id(raw)],q)
    rows={}
    for t in TICKERS:
        own=q[q.ticker.eq(t)]
        ready=np.isfinite(own[['x5','t5']].to_numpy(dtype=float)).all(1)&own.N1.ge(2)&own.N2.ge(2)
        n=int(ready.sum());total=int(own.loc[ready,'t5'].sum())
        rows[t]=dict(N=n,total=total,e=(11+total)/(22+n))
    center=fsum(v['e'] for v in rows.values())/len(TICKERS)
    for value in rows.values():value['z']=value['e']-center
    return rows

def pairs(raw):
    out=append(STATES[id(raw)],origin.pairs(raw))
    loads=fixed_loadings(raw);LOADINGS[id(raw)]=loads
    out.attrs['loadings']=loads
    for t,v in loads.items():LOAD_ROWS.append(dict(prefix=str(raw.date.max().date()),ticker=t,**v))
    return out

def attach(raw,q):return append(STATES[id(raw)],origin.attach(raw,q))

def weighted_moments(pack):
    # pack keyed by (h,ticker), selected J before defining the date measure.
    keys=sorted(pack);frames=[]
    for j,key in enumerate(keys):
        part=pack[key][['ticker','tp','h','rv','B']].copy();part['task']=j;part['R']=part.rv/part.B
        part['x']=pack[key].x5.to_numpy(int);frames.append(part)
    if not frames:return keys,np.empty((0,2)),np.empty((0,2)),None
    rows=pd.concat(frames,ignore_index=True)
    names=rows.groupby('tp').ticker.transform('nunique').to_numpy(float)
    horizons=rows.groupby(['tp','ticker']).h.transform('size').to_numpy(float)
    assert not rows.duplicated(['tp','ticker','h']).any()
    rows['weight']=(1/names)/horizons
    W=np.zeros((len(keys),2));A=W.copy()
    for (j,x),block in rows.groupby(['task','x']):
        W[j,x]=fsum(block.weight);A[j,x]=fsum(block.weight*block.R)
    return keys,W,A,rows

def fit(p,cut):
    loads=p.attrs['loadings'];assert set(loads)==set(TICKERS)
    legacy=origin.earlier.legacy_fit(p,cut)
    z=previous.mature(p,cut).sort_values(['h','ticker','date']);jobs={};counts={};pack={}
    for h in H:
        for ticker in sorted(TICKERS):
            own=z[z.h.eq(h)&z.ticker.eq(ticker)];n=len(own);counts[h,ticker]=n
            base=previous.clock.mass.payload(own)
            if base is None:continue
            level=base['c']+base['d'];ready=np.isfinite(own[['x5','t5']].to_numpy(dtype=float)).all(1)&own.N1.ge(2)&own.N2.ge(2)
            learn=own[ready];eligible=len(learn)
            job=dict(n=n,c=base['c'],d=base['d'],q=base['q'],level=level,co={},eligible=eligible);jobs[h,ticker]=job
            if eligible>=22 and base['c']>0 and learn.x5.nunique()==2:
                sample=learn.copy();sample['B']=sample.B*level;pack[h,ticker]=sample
    keys,W,A,rows=weighted_moments(pack)
    if keys:
        center=W[:,1]/W.sum(1);loadz={t:v['z'] for t,v in loads.items()}
        solutions={}
        for mode in ('T','V','P5','P22','P63'):
            theta,check=solver.solve(keys,loadz,W,A,mode);solutions[mode]=theta
            SOLUTIONS.append(dict(cut=str(pd.Timestamp(cut).date()),mode=mode,tasks=len(keys),**check))
        for j,key in enumerate(keys):
            h,t=key;job=jobs[key]
            for k in K:
                for name in ('P','T','V'):
                    mode=f'P{k}' if name=='P' else name;theta=solutions[mode][j];p1=center[j]
                    values=np.exp((np.arange(2)-p1)*theta)
                    beta=np.r_[loads[t]['N'],loads[t]['total'],loads[t]['z'],W[j],A[j],p1,values,theta]
                    assert len(beta)==11
                    job['co'][k,name]=dict(beta=beta,values=values,contrast=theta,theta=theta,p=p1)
    for (h,ticker),job in jobs.items():
        for (k,name),v in job['co'].items():
            rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=ticker,k=k,model=name,n=job['n'],available=job['eligible'],c=job['c'],d=job['d'],q=job['q'],residual=0.,prior=0.)
            rec.update({f'b{j}':v['beta'][j] if j<len(v['beta']) else np.nan for j in range(17)});COEF.append(rec)
    return legacy,jobs,counts

def predict(q,model,details=False):
    legacy,jobs,counts=model;D0=origin.earlier.controls(q,legacy)[1]
    P=np.repeat(D0[:,None],3,1);T=P.copy();V=P.copy();I0=D0.copy();ready=np.zeros_like(P,dtype=bool);arg=np.zeros((len(q),3,3))
    for key,ids in q.groupby(['h','ticker']).indices.items():
        if key not in jobs:continue
        ids=ids[q.B.to_numpy()[ids]>0];job=jobs[key]
        F=q.B.to_numpy()[ids]*job['level'];I0[ids]=F;P[ids]=T[ids]=V[ids]=F[:,None]
        good=np.isfinite(q[['x5','t5']].to_numpy(dtype=float)[ids]).all(1)&q.N1.to_numpy()[ids].__ge__(2)&q.N2.to_numpy()[ids].__ge__(2)
        selected=ids[good];targetF=F[good]
        for j,k in enumerate(K):
            if (k,'P') not in job['co']:continue
            ready[selected,j]=True;state=q.x5.to_numpy()[selected].astype(int)
            for col,(name,dest) in enumerate([('P',P),('V',V),('T',T)]):
                value=targetF*job['co'][k,name]['values'][state]
                dest[selected,j]=value;arg[selected,j,col]=(state-job['co'][k,name]['p'])*job['co'][k,name]['theta']
                assert np.isfinite(value).all() and (value>0).all()
    result=(P,D0,I0,T,V,ready)
    return result+(arg,) if details else result
''' + s[b:]
# FIELDS are unchanged BITS; calibration loadings are written separately.
s=s.replace("('bar_sources',BAR_SOURCES)","('bar_sources',BAR_SOURCES),('loadings',LOAD_ROWS),('solutions',SOLUTIONS)")
s=s.replace("pd.DataFrame(BAR_SOURCES).to_csv(ROOT/'proverka/BAR_SOURCE_581.csv',index=False)","pd.DataFrame(BAR_SOURCES).to_csv(ROOT/'proverka/BAR_SOURCE_581.csv',index=False)\n    pd.DataFrame(LOAD_ROWS).to_csv(ROOT/'proverka/LOADINGS_581.csv',index=False)\n    pd.DataFrame(SOLUTIONS).to_csv(ROOT/'proverka/SOLUTIONS_581.csv',index=False)")
(p/'krug581.py').write_text(s)
