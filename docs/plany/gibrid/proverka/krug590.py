"""Independent K593, response-free projection and honest archived residuals.
No author implementation imports; source mechanism is independently audited K591.
"""
from math import fsum
from functools import lru_cache
import argparse,hashlib,subprocess
import numpy as np,pandas as pd
import krug588 as source
ROOT,DATA,H,K,TICKERS=source.ROOT,source.DATA,source.H,source.K,source.TICKERS
loss,decomposition=source.loss,source.decomposition
EARLY_APPROVED=False;FINAL_APPROVED=False
OUT=ROOT/'proverka/early_590_checked'
CARD_SHA=hashlib.sha256(subprocess.check_output(['git','show','d235d2706:docs/plany/gibrid/kartochki/K593_krug590.md'],cwd=ROOT)).hexdigest()
WCOL=['w0','w1','w2','w3'];PROJ=[];COEF=[];CACHE={};COEF_SEEN=set()


MATMUL=[]
def product(A,B):
    import warnings
    A=np.asarray(A,float);B=np.asarray(B,float)
    if not np.isfinite(A).all() or not np.isfinite(B).all():raise ArithmeticError('nonfinite matrix input')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',RuntimeWarning);value=np.matmul(A,B)
    if not np.isfinite(value).all():raise ArithmeticError('nonfinite matmul result')
    if B.ndim==1:
        direct=np.einsum('ij,j->i',A,B,optimize=False);absolute=np.einsum('ij,j->i',abs(A),abs(B),optimize=False)
    else:
        direct=np.einsum('ik,kj->ij',A,B,optimize=False);absolute=np.einsum('ik,kj->ij',abs(A),abs(B),optimize=False)
    if not np.isfinite(direct).all() or not np.isfinite(absolute).all():raise ArithmeticError('nonfinite direct control')
    error=abs(value-direct);limit=8*A.shape[1]*np.finfo(float).eps*absolute
    if (error>limit).any():raise ArithmeticError('matmul differs from independent direct sum')
    MATMUL.append(dict(rows=A.shape[0],inner=A.shape[1],columns=1 if B.ndim==1 else B.shape[1],max_error=float(error.max(initial=0)),max_ratio=float(np.max(np.divide(error,limit,out=np.zeros_like(error),where=limit>0),initial=0)),warnings='|'.join(str(v.message) for v in caught)))
    return value


def rank_columns(matrix):
    matrix=np.asarray(matrix,float);assert matrix.ndim==2 and np.isfinite(matrix).all()
    kept=[]
    for j in range(matrix.shape[1]):
        cols=[*kept,j]
        if len(matrix)<len(cols):continue
        singular=np.linalg.svd(matrix[:,cols],compute_uv=False)
        if len(singular) and singular[-1]>1e-7*singular[0]:kept.append(j)
    return kept


def projection(W,x):
    W=np.asarray(W,float);x=np.asarray(x,float)
    assert W.shape==(len(x),4) and np.isfinite(W).all() and np.isfinite(x).all()
    gamma=np.zeros(4);keep=rank_columns(W)
    if keep:gamma[keep]=np.linalg.lstsq(W[:,keep],x,rcond=None)[0]
    joint=np.column_stack([W[:,keep],x]);new=rank_columns(joint)
    ready=bool(len(x) and len(new)==len(keep)+1)
    return dict(gamma=gamma,keep=keep,mask=sum(2**j for j in keep),ready=ready,nx=len(x))


def slope(u,Z,weights=None,prior=0.):
    u=np.asarray(u,float);Z=np.asarray(Z,float)
    w=np.ones(len(u)) if weights is None else np.asarray(weights,float)
    assert u.shape==Z.shape==w.shape and np.isfinite(u).all() and np.isfinite(Z).all() and (Z>=0).all() and np.isfinite(w).all() and (w>0).all() and 0<=prior<=1
    if not len(u):return 0.
    def derivative(beta):
        value=np.ones(len(u));positive=Z>0;q=-beta*u[positive];z=Z[positive]
        v=np.empty(len(q));normal=q<700
        v[normal]=(1-z[normal])-z[normal]*np.expm1(q[normal])
        with np.errstate(over='ignore'):
            v[~normal]=-np.expm1(np.log(z[~normal])+q[~normal])
        value[positive]=v;terms=w*u*value
        if np.isposinf(terms).any():return np.inf
        return fsum(terms)+22*(beta-prior)
    if derivative(0)>=0:return 0.
    if derivative(1)<=0:return 1.
    low,high=0.,1.
    for _ in range(56):
        mid=(low+high)/2;grad=derivative(mid)
        if grad==0:return mid
        if grad>0:high=mid
        else:low=mid
    return (low+high)/2


def fit_family(rows,column):
    own={};counts={}
    for ticker in sorted(TICKERS):
        q=rows[rows.ticker.eq(ticker)];counts[ticker]=len(q)
        own[ticker]=slope(q[column].to_numpy(float),q.Z.to_numpy(float))
    result={}
    dates=rows.groupby('tp').ticker.transform('size').to_numpy(float)
    pooled=slope(rows[column].to_numpy(float),rows.Z.to_numpy(float),1/dates) if len(rows) else 0.
    for ticker in sorted(TICKERS):
        q=rows[rows.ticker.eq(ticker)];other=[own[t] for t in sorted(TICKERS) if t!=ticker and counts[t]>0]
        prior=fsum(other)/len(other) if other else 0.
        result[ticker]=dict(I=own[ticker],G=slope(q[column].to_numpy(float),q.Z.to_numpy(float),prior=prior),D=pooled)
    return result


def nested(rows):
    if not len(rows):return np.zeros(4),0.
    W=rows[WCOL].to_numpy(float);Z=rows.Z.to_numpy(float);e=rows.e.to_numpy(float)
    delta=np.linalg.solve(product(W.T,W)+22*np.eye(4),product(W.T,Z-1))
    a=np.clip(product(W,delta),-np.log(2),np.log(2));keep=rank_columns(W)
    eta=slope(e,Z*np.exp(-a)) if len(rank_columns(np.column_stack([W[:,keep],e])))==len(keep)+1 else 0.
    return delta,eta


def encoded(q,P,T):
    frames=[]
    for j,k in enumerate(K):
        r=np.divide(P[:,j],T[:,j],out=np.ones(len(q)),where=(P[:,j]>0)&(T[:,j]>0)&np.isfinite(P[:,j])&np.isfinite(T[:,j]))
        x=np.log(r);W=np.column_stack([np.ones(len(q)),q[f't{k}'],np.log(q.A5/q.A22),np.log(T[:,j]/q.A22)])
        active=q.B.gt(0).to_numpy()&source.ready(q,k)&np.isfinite(W).all(1)&np.isfinite(x)&(abs(x)>1e-12)
        a=q[['ticker','date','h']].copy();a['k']=k;a['x']=x;a[WCOL]=W;a['active']=active;a['T']=T[:,j];a['P']=P[:,j];a['A5']=q.A5.to_numpy();a['A22']=q.A22.to_numpy();frames.append(a)
    return pd.concat(frames,ignore_index=True)


def source_model(context,cut,retain=False):
    key=pd.Timestamp(cut);models=context['models']
    if key not in models:
        start=len(source.COEF);model=source.fit(context['pairs'],key);records=source.COEF[start:];del source.COEF[start:]
        models[key]=(model,records)
    model,records=models[key]
    if retain:
        for rec in records:
            ident=tuple(rec[c] for c in ('cut','h','ticker','k','model'))
            if ident not in COEF_SEEN:COEF_SEEN.add(ident);COEF.append(rec)
    return model


def source_values(q,model):
    # Active archival requests have B. D0 is irrelevant if no source pair exists.
    P=np.ones((len(q),3));T=P.copy();jobs=model[1]
    for key,ids in q.groupby(['h','ticker']).indices.items():
        job=jobs.get(key)
        if job is None:continue
        F=q.B.to_numpy()[ids]*job['level']
        for j,k in enumerate(K):
            if (k,'P') not in job['co']:continue
            good=source.ready(q.iloc[ids],k);idx=ids[good];cell=(2*q[f't{k}'].to_numpy()[idx]+q[f'x{k}'].to_numpy()[idx]).astype(int)
            P[idx,j]=F[good]*job['co'][k,'P']['values'][cell];T[idx,j]=F[good]*job['co'][k,'T']['values'][cell]
    return P,T


def make_context(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    source.EARLY_APPROVED=EARLY_APPROVED;source.FINAL_APPROVED=FINAL_APPROVED
    raw=source.read_raw(end);p=source.pairs(raw)
    context=dict(raw=raw,pairs=p,models={},fitted={})
    # Query construction does not use a target axis, label presence or drop_train.
    queries=pd.concat([raw[['ticker','date']].assign(h=h) for h in H],ignore_index=True)
    queries=queries[queries.date.ge('2015-01-01')].reset_index(drop=True)
    q=source.append(source.STATES[id(raw)],source.clock.old.control.features(raw,queries))
    q=q[q.B.gt(0)].reset_index(drop=True);all_frames=[]
    for quarter in sorted(q.date.dt.to_period('Q').unique()):
        part=q[q.date.dt.to_period('Q').eq(quarter)].reset_index(drop=True)
        P,T=source_values(part,source_model(context,quarter.start_time))
        all_frames.append(encoded(part,P,T))
    archive=pd.concat(all_frames,ignore_index=True)
    archive['d']=np.nan;archive['e']=np.nan;archive['archive_ready']=False
    for key,indices in archive.groupby(['h','k','ticker']).groups.items():
        part=archive.loc[indices];months=part.date.dt.to_period('M')
        for month in sorted(months.unique()):
            cut=month.start_time;hist=part[part.date.lt(cut)&part.active]
            current=part.index[months.eq(month)&part.active]
            fit=projection(hist[WCOL].to_numpy(float),hist.x.to_numpy(float))
            if fit['ready']:
                d=product(archive.loc[current,WCOL].to_numpy(float),fit['gamma']);archive.loc[current,'d']=d;archive.loc[current,'e']=archive.loc[current,'x'].to_numpy()-d;archive.loc[current,'archive_ready']=True
    assert not archive.duplicated(['ticker','date','h','k']).any()
    labels=p[['ticker','date','h','tp','rv']+(['drop_train'] if 'drop_train' in p else [])].copy()
    if 'drop_train' not in labels:labels['drop_train']=labels.ticker.eq('IRAO')&labels.tp.eq(source.BAD)
    assert not labels.duplicated(['ticker','date','h']).any()
    context['requests']=archive;context['request_groups']={key:part.loc[part.active].copy() for key,part in archive.groupby(['h','k','ticker'])};context['history']=archive.merge(labels,on=['ticker','date','h'],how='left',validate='many_to_one')
    # Missing labels remain requests in the response-free projection archive.
    return context


def mature_archive(history,cut):
    use=history.tp.lt(pd.Timestamp(cut))&history.rv.ge(0)&np.isfinite(history.rv)&history.drop_train.eq(False)&history.active&history.archive_ready
    matured=history.loc[use].copy();matured['Z']=matured.rv*(1/matured.A5+1/matured.A22)/2
    return matured


def fitted(context,cut):
    cut=pd.Timestamp(cut)
    if cut in context['fitted']:return context['fitted'][cut]
    request=context['requests'];hist=context['history'];records={}
    matured=mature_archive(hist,cut)
    for h in H:
      for k in K:
        group=matured[matured.h.eq(h)&matured.k.eq(k)]
        families={u:fit_family(group,u) for u in ('e','x','d')}
        for ticker in sorted(TICKERS):
            group_queries=context.get('request_groups',{}).get((h,k,ticker))
            if group_queries is None:group_queries=request[request.active&request.h.eq(h)&request.k.eq(k)&request.ticker.eq(ticker)]
            queries=group_queries[group_queries.date.lt(cut)]
            proj=projection(queries[WCOL].to_numpy(float),queries.x.to_numpy(float));own=group[group.ticker.eq(ticker)]
            delta,eta=nested(own)
            rec=dict(projection=proj,slopes={u:families[u][ticker] for u in families},delta=delta,eta=eta,n=len(own))
            records[h,k,ticker]=rec
            PROJ.append(dict(cut=str(cut.date()),h=h,k=k,ticker=ticker,nx=len(queries),last_s='' if not len(queries) else str(queries.date.max().date()),mask=proj['mask'],ready=int(proj['ready']),**{f'g{j}':proj['gamma'][j] for j in range(4)},n=len(own),last_tp='' if not len(own) else str(own.tp.max().date()),dates=group.tp.nunique(),**families['e'][ticker]))
    model=source_model(context,cut,retain=True),records
    context['fitted'][cut]=model
    return model


def predict(q,model):
    original,records=model;P,D,I,T,V,ok,args=source.predict(q,original,True)
    enc=encoded(q,P,T);cube=np.ones((len(q),3,7));active=np.zeros((len(q),3),bool);ready=active.copy();flips=active.copy();clips=active.copy()
    for j,k in enumerate(K):
        data=enc[enc.k.eq(k)].reset_index(drop=True);active[:,j]=data.active.to_numpy()
        for (h,ticker),ids in data.groupby(['h','ticker']).indices.items():
            rec=records[h,k,ticker];take=ids[data.active.to_numpy()[ids]]
            if not rec['projection']['ready']:continue
            ready[take,j]=True;W=data[WCOL].to_numpy()[take];x=data.x.to_numpy()[take];d=product(W,rec['projection']['gamma']);e=x-d;scheme=('I','G','D')[j]
            logs=np.column_stack([rec['slopes']['e'][name]*e for name in ('I','G','D')]+[rec['slopes']['x'][scheme]*x,rec['slopes']['d'][scheme]*d])
            a=np.clip(product(W,rec['delta']),-np.log(2),np.log(2));logs=np.column_stack([logs,a,a+rec['eta']*e])
            clips[take,j]=abs(logs[:,j])>np.log(2);cube[take,j]=np.exp(np.clip(logs,-np.log(2),np.log(2)));flips[take,j]=x*logs[:,j]<0
    diagonal=cube[:,np.arange(3),np.arange(3)];output=T*diagonal;output[diagonal==1]=T[diagonal==1]
    return output,D,I,T,V,ok,args,cube,active,ready,flips,clips

def transfer(q,P,D,T,ratio):
    r=ratio.copy();A=q[['A5','A22']].to_numpy(float);missing=~np.isfinite(A).all(1);A[missing]=D[missing,None];r[missing]=1
    y=q.rv.to_numpy(float);out=[]
    for j,k in enumerate(K):
        ratio=r[:,j];logr=np.log(ratio);a5,a22=A.T
        pred=np.column_stack([a5,a5*ratio,(3*a5+T[:,j])/4,(3*a5+P[:,j])/4,a22,a22*ratio,(3*a22+T[:,j])/4,(3*a22+P[:,j])/4]);pred[missing]=D[missing,None]
        scores=source.m17(q,loss(y[:,None],pred));c5=y/a5*(1/ratio-1);c22=y/a22*(1/ratio-1);a=np.where(ratio>1,A.max(1),A.min(1))
        moments=source.m17(q,np.column_stack([(y/a5-1)*logr,(y/a22-1)*logr,c5,c22,logr,y/a*(1/ratio-1)+logr]))
        out.append(dict(h=int(q.h.iloc[0]),k=k,**dict(zip(('a5','new5','t5','p5','a22','new22','t22','p22'),scores)),**dict(zip(('moment5','moment22','K5','K22','H','worst'),moments))))
    return out,r


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=False);validation=[];parts=[];diagnostics=[];transfers=[];support=[];controls=[];archive_info=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        context=make_context(f'{year}-12-31');p=context['pairs']
        print('ARCHIVE590',branch,len(context['requests']),int(context['requests'].active.sum()),int(context['requests'].archive_ready.sum()),flush=True)
        for (h,k,month),group in context['history'].groupby(['h','k',context['history'].date.dt.to_period('Q')]):
            archive_info.append(dict(branch=branch,h=h,k=k,quarter=str(month),queries=len(group),active=int(group.active.sum()),ready=int(group.archive_ready.sum()),labels=int(group.rv.notna().sum())))
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]+[(str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31'))]
        for block,start,end in blocks:
            model=fitted(context,start)
            for h in H:
                allq=p[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.eq(h)];q=allq[allq.rv.gt(0)]
                P,D,I,T,V,ok,args,cube,active,ready,flips,clips=predict(q,model)
                diagonal=cube[:,np.arange(3),np.arange(3)];extra,ratios=transfer(q,P,D,T,diagonal);transfers.extend([dict(branch=branch,block=block,**v) for v in extra])
                anchors=q[['A5','A22']].to_numpy(float);missing=~np.isfinite(anchors).all(1);anchors[missing]=D[missing,None]
                for j,k in enumerate(K):
                    for m,method in enumerate(('I','G','D','X','R','W','WE')):
                        for aa,anchor_name in enumerate(('A5','A22')):
                            values=anchors[:,aa]*cube[:,j,m];values[missing]=D[missing]
                            controls.append(dict(branch=branch,block=block,h=h,k=k,method=method,anchor=anchor_name,loss=source.m17(q,loss(q.rv.to_numpy(),values))[0]))
                rates=np.column_stack([q.B,D,I,P,T,V]);scores=source.m17(q,loss(q.rv.to_numpy()[:,None],rates))
                for j,k in enumerate(K):validation.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int(allq.rv.eq(0).sum()),base=scores[0],model=scores[3+j],delta=scores[3+j]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[6+j],unbounded=scores[9+j]))
                if block==str(year):
                    for j,k in enumerate(K):
                        for ticker in TICKERS:
                            mask=q.ticker.eq(ticker).to_numpy();values=np.log(diagonal[mask,j]);support.append(dict(branch=branch,h=h,k=k,ticker=ticker,distinct=len(np.unique(np.round(values,12))),changed_r=int((abs(values)>1e-12).sum()),active=int(active[mask,j].sum()),ready=int(ready[mask,j].sum()),flips=int(flips[mask,j].sum()),clips=int(clips[mask,j].sum())))
                    for col,name in [(1,'C'),(2,'I'),(3,'P5'),(4,'P22'),(5,'P63')]:parts.append(dict(branch=branch,h=h,rule=name,**decomposition(q,rates[:,col])))
                    AP,AD,AI,AT,AV,Aok,fl,*_=predict(allq,model)
                    for ticker in TICKERS:
                        own=allq.ticker.eq(ticker).to_numpy();job=model[0][1].get((h,ticker))
                        for j,k in enumerate(K):
                            good=own&Aok[:,j];co=None if job is None else job['co'].get((k,'P'));beta=0. if co is None else co['contrast']
                            rec=dict(branch=branch,h=h,ticker=ticker,k=k,n=model[0][2][h,ticker],eligible=0 if job is None else job['eligible'][k],available=int(good.sum()),beta=beta,sign=0. if abs(beta)<=1e-12 else np.sign(beta))
                            for name,other in [('changed',AI),('changed_v',AV[:,j]),('changed_t',AT[:,j])]:rec[name]=int((good&(abs(np.log(AP[:,j]/other))>1e-12)).sum())
                            for col,name in enumerate('pvt'):rec['outer_'+name]=0;rec['max_'+name]=float(np.max(abs(fl[good,j,col]),initial=0))
                            diagnostics.append(rec)
            print('EARLY590',branch,block,flush=True)
        # Do not keep large duplicated histories or bar caches between roles.
        CACHE[branch]=context
    val=pd.DataFrame(validation)
    tables=[('validation',val),('unbounded',val[['branch','block','h','k','unbounded']].rename(columns={'unbounded':'loss'})),('transfer',transfers),('support',support),('controls',controls),('decomposition',parts),('diagnostics',diagnostics),('coef',COEF),('proj',pd.DataFrame(PROJ).drop_duplicates()),('archive',archive_info),('bits',source.BITS),('sources',source.SOURCES),('bar_sources',source.BAR_SOURCES),('matmul',MATMUL)]
    for name,table in tables:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False,mode='x')
    print('PASS own early590 frozen before comparison, no evaluation outcomes',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');args=parser.parse_args()
    assert args.early_approved and subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
    assert hashlib.sha256((ROOT/'kartochki/K593_krug590.md').read_bytes()).hexdigest()==CARD_SHA
    EARLY_APPROVED=True;early()
