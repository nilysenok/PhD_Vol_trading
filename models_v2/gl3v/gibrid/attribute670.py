"""K673, stage two. Diagnostic remeasurement with immutable actions only."""
import gzip
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen670 import DIR,PRIOR,prices,cache621,digest,source,N,INDEX,KEY,H,blocks,validate,p,q,guard,ROOT


def records():
    repo=ROOT.parents[2]
    for path in [DIR/'frozen.csv',DIR/'frozen.bin.gz',ROOT/'proverka/PREFREEZE670.txt',
                 ROOT/'proverka/fixed670.gz',ROOT/'proverka/freeze670.csv']:
        if path.read_bytes()!=subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(repo))],cwd=repo):
            raise ValueError('require both freezes')
    stream=gzip.decompress((DIR/'frozen.bin.gz').read_bytes())
    if sha256(stream).hexdigest()!='a632b48a9529e24b094341afdcbca273ce3742e51191e5f81deaf26257d75297':
        raise ValueError('frozen checksum')
    frame=pd.read_csv(DIR/'frozen.csv',dtype={'block':str})
    validate(stream,frame,6)
    pos=0
    data={}
    for r in frame.itertuples():
        n=r.days*N*6
        data[r.branch,r.block,r.h]=(np.frombuffer(stream,dtype='<f8',count=n,offset=pos).reshape(-1,N,6),r)
        pos+=8*n
    if len(data)!=54 or len(frame)!=54:
        raise ValueError('coverage')
    return data


def run():
    guard(669,False,670)
    path=DIR/'attribution.csv'
    if path.exists():
        raise FileExistsError(path)
    frozen=records()
    prior=pd.read_csv(PRIOR/'ledger.csv',float_precision='round_trip').set_index(INDEX,verify_integrity=True)
    split=pd.read_csv(PRIOR/'decomposition.csv',float_precision='round_trip').set_index(KEY+['signal'],verify_integrity=True)
    graph=pd.read_csv(PRIOR/'graph.csv',usecols=['branch','block','s','ticker','B']).set_index(KEY[:2]).sort_index()
    out=[]
    for tag,yr in cache621.ENDS.items():
        xp=prices(tag)
        panel=source(f'{yr}-12-31')
        names=sorted(panel.ticker.unique())
        axis=np.unique(panel.date.to_numpy('datetime64[D]'))
        for block in blocks(yr):
            cut,end=np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
            b=str(block)
            days=axis[(axis>=cut)&(axis<=end)]
            sub=panel.loc[panel.date<=pd.Timestamp(end)]
            n=graph.loc[(tag,b)].pivot(index='s',columns='ticker',values='B').loc[days.astype(str),names].to_numpy()*1.e-12
            groups=[]
            if b==str(yr):
                t=p.query(sub,days,names)['t']
                if not np.isin(t,[0,1]).all():
                    raise ValueError('regime')
                groups=[('month',days.astype('datetime64[M]').astype(str)[:,None]),
                        ('ticker',np.asarray(names)),('t',t)]
            for h in H:
                k=tag,b,h
                mat,ref=frozen.pop(k)
                f=xp[b,h]
                T,repl=q.bridges(f,*(xp[b,j] for j in H if j!=h),n)
                if digest(f)!=ref.xp_sha or digest(repl)!=ref.replace_sha:
                    raise ValueError('anchor or replacement')
                np.testing.assert_allclose(T,mat[:,:,3:],atol=0.,rtol=1.e-13)
                y,tp=p.labels(sub,days,names,h)
                valid=y>0.
                if (tp[valid]>end).any() or (tp[valid]<=np.broadcast_to(days[:,None],tp.shape)[valid]).any():
                    raise ValueError('dates')
                for j,rule in enumerate(q.RULES):
                    r=prior.loc[k+(rule,)]
                    g=mat[:,:,j]
                    if r.n!=valid.sum() or r.zeros!=(y==0.).sum() or digest(g)!=r.sha256:
                        raise ValueError('mask or action')
                    rows=list(q.report(y,f,g,mat[:,:,3:],repl,groups))
                    tot=rows[0]
                    before=split.loc[k+(rule,)]
                    target=prior.loc[k+('XP',),'loss']-r.loss
                    np.testing.assert_allclose([tot['D'],tot['c']]+[tot['K'+c]+tot['U'+c] for c in 'SVA'],
                        [target,before.cost]+[before.level+before.sorting]*3,atol=1.e-11,rtol=1.e-10)
                    out.extend(dict(branch=tag,block=b,h=h,rule=rule,**row) for row in rows)
    table=pd.DataFrame(out)
    if frozen or len(table)!=720 or table.duplicated(INDEX+['axis','key']).any():
        raise ValueError('keys')
    table.to_csv(path,mode='x',index=False)
    print('K673 repeats',sum(table.axis=='ALL'),'rows',len(table),sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    run()
