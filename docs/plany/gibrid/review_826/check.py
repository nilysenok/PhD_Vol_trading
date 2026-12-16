"""Independent pandas implementation of K829 diagnostics from frozen arrays."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]/'deep_826'


def calculate(a,tag):
    s,v,idx,x,rho,names=[a[k] for k in ('s','v','i','x','rho','names')]
    assert ((s<v[:,0])&(v[:,0]<v[:,1])&(v[:,1]<v[:,2])).all()
    cut=np.datetime64('2016-01-01' if tag=='full' else '2018-01-01')
    assert (v[:,2]<cut).all()
    ep=pd.DatetimeIndex(v[:,2]).to_period('Q')
    keep=s>=ep.start_time.to_numpy(dtype='datetime64[D]')
    rows=[];pairs=[]
    for z,h in enumerate((1,5,22)):
        t=pd.DataFrame(x,columns=list('KGE'))
        t['epoch']=ep.astype(str);t['date']=v[:,z];t['ticker']=names[idx];t['r']=rho[:,z]
        t=t.loc[keep].copy()
        group=t.groupby(['epoch','date'])
        size=group.r.transform('size')
        assert not t.duplicated(['epoch','date','ticker']).any()
        residual=t[list('KGE')]-group[list('KGE')].transform('mean')
        q=t.r/group.r.transform('mean')-1
        t[list('KGE')]=residual.mul(q,axis=0)
        t=t.loc[size>=10]
        memory={};total={}
        for epoch in sorted(set(ep.astype(str))):
            for name in names:
                sub=t[(t.epoch==epoch)&(t.ticker==name)]
                vec=sub[list('KGE')].sum().to_numpy();n=len(sub)
                rows.append(dict(branch=tag,h=h,epoch=epoch,ticker=name,n=n,**dict(zip('KGE',vec))))
                for mode,store in [('adjacent',memory),('cumulative',total)]:
                    if name not in store:continue
                    ref,oldn=store[name]
                    dot=float(sum(a*b for a,b in zip(ref,vec)))
                    norm=float(np.sqrt(sum(ref**2)*sum(vec**2)))
                    contributions=[sum(a*b for a,b in zip(ref,w)) for w in sub[list('KGE')].to_numpy()]
                    robust=dot-max([0.,*contributions])
                    pairs.append(dict(branch=tag,h=h,epoch=epoch,ticker=name,mode=mode,n=n,past_n=oldn,
                        dot=dot,cosine=dot/norm if norm>1e-12 else 0.,robust=robust,
                        eligible=int(n>=22 and oldn>=22 and norm>1e-12),aligned=int(dot>0),stable=int(robust>0)))
                memory[name]=(vec,n)
                ref,oldn=total.get(name,(np.zeros(3),0));total[name]=(ref+vec,oldn+n)
    return pd.DataFrame(rows),pd.DataFrame(pairs)


def main():
    synthetic()
    result=[[],[]];hashes={}
    for tag in ('full','T2019'):
        path=BASE/f'input_{tag}.npz'
        hashes[path.name]=sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as a:
            tables=calculate(a,tag)
        for bucket,t in zip(result,tables):bucket.append(t)
    report=dict(inputs=hashes,tables={})
    for name,parts in zip(('epochs','comparisons'),result):
        independent=pd.concat(parts,ignore_index=True)
        primary=pd.read_csv(BASE/f'{name}.csv',float_precision='round_trip')
        pd.testing.assert_frame_equal(primary,independent,rtol=1e-10,atol=1e-10,check_dtype=False)
        independent.to_csv(Path(__file__).with_name(f'{name}.csv'),index=False)
        report['tables'][name]=len(primary)
    Path(__file__).with_name('validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


def synthetic():
    names=np.array([f'N{i}' for i in range(10)])
    origins=np.concatenate([np.arange(np.datetime64(d),np.datetime64(d)+25) for d in ('2015-01-05','2015-04-06')])
    s=np.repeat(origins,10);issuer=np.tile(np.arange(10),50)
    x=np.column_stack([issuer-4.5,np.zeros(len(s)),np.zeros(len(s))])
    r=np.repeat((1+(issuer-4.5)/10)[:,None],3,axis=1)
    a=dict(s=s,v=np.column_stack([s+1,s+5,s+22]),i=issuer,x=x,rho=r,names=names)
    e,c=calculate(a,'full')
    assert c.aligned.eq(1).all() and c.stable.eq(1).all()
    changed=r.copy();changed[250:]=2-changed[250:]
    _,c=calculate({**a,'rho':changed},'full');assert c.aligned.eq(0).all()
    scaled,_=calculate({**a,'rho':r*5},'full')
    np.testing.assert_allclose(e[list('KGE')],scaled[list('KGE')],atol=1e-12)
    e,c=calculate({**a,'x':np.ones_like(x)},'full')
    assert (e[list('KGE')]==0).all().all() and c.eligible.eq(0).all()
    print('synthetic826 stable/reversed/constant/scaled PASS')


if __name__=='__main__':main()
