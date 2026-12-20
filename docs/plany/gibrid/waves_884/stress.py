"""Re-aggregate locked development predictions. All comparisons share the same date draws."""
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd
from . import bars, experiment as e, third, fourth, fifth
from .validate import audit

HERE=Path(__file__).resolve().parent
ROUNDS=np.arange(884,1134)
LENGTHS=(5,22,44)


def blocks(n,length,rng):
    # Counts of target dates in circular blocks, truncated after n draws.
    B=4096
    origin=rng.integers(n,size=(B,(n+length-1)//length))
    ids=((origin[:,:,None]+np.arange(length))%n).reshape(B,-1)[:,:n]
    counts=np.zeros((B,n))
    np.add.at(counts,(np.arange(B)[:,None],ids),1)
    assert (counts.sum(1)==n).all()
    return counts


def bounds(days,length,rng):
    delta=days.sum(0)
    draws=np.einsum('ij,jk->ik',blocks(len(days),length,rng),days-days.mean(0))
    assert np.isfinite(draws).all()
    scale=draws.std(axis=0,ddof=1)
    ratios=np.divide(abs(draws),scale,out=np.zeros_like(draws),where=scale>1e-14)
    ind=np.quantile(ratios,.95,axis=0)
    all500,six=np.quantile(ratios.max(axis=1),[.95,1-.05/6])
    assert np.all(ind<=all500+1e-12) and six>=all500
    return {'se':scale,'point':delta+scale*ind,'max500':delta+scale*all500,'six':delta+scale*six}


def synthetic():
    z=np.arange(64)[:,None]
    all_shifts=np.stack([np.roll(z,t,axis=0)[:22] for t in range(64)])
    np.testing.assert_allclose(all_shifts.mean(),z.mean())
    data=np.concatenate((z,z,0*z,-z),axis=1)
    for length in LENGTHS:
        out=bounds(data,length,np.random.default_rng(42))
        for v in out.values():
            assert v[0]==v[1] and v[2]==0


def collect(folder):
    domain=e.source.preflight()[1:]
    bars.prepare(folder)
    result={}
    for wave in range(1,6):
        audit(wave)
        path=HERE/f'results{wave}'
        first=884+(wave-1)*50
        if wave<=2:
            sub=folder/str(wave)
            sub.mkdir()
            pk,_,locks=e.issue(wave,sub,domain,*e.paths(wave)[:3])
        else:
            driver=[third,fourth,fifth][wave-3]
            pk,locks=driver.release(domain)
            driver.align(pk)
        assert locks==json.loads((path/'LOCK.json').read_text())
        for key,(x,y,v,p,q,*extra) in pk.items():
            if 'Q' in key:
                continue
            assert e.io.values_hash(y)==locks[key]['labels']
            assert all(e.io.values_hash(pred)==locks[key]['forecasts'][str(first+i)]
                       for i,pred in enumerate(p))
            valid=y>0
            dates,where=np.unique(v[valid],return_inverse=True)
            weight=(valid/(17*valid.sum(0)))[valid]
            by_day=[]
            by_name=[]
            for base in ('L_J','XP'):
                ref=x[base][valid]
                pred=p[:,valid]
                diff=(np.log(pred/ref)+y[valid]*(1/pred-1/ref))*weight
                replay=q[:,valid]
                def loss(ratio):
                    return ratio-1-np.log(ratio)
                direct=weight*(loss(y[valid]/replay)-loss(y[valid]/ref))
                np.testing.assert_allclose(diff,direct,atol=2e-13,rtol=0)
                by_day.append(np.stack([np.bincount(where.ravel(),weights=d) for d in diff]))
                by_name.append(np.stack([np.bincount(np.where(valid)[1],weights=d) for d in diff]))
            data=result.setdefault(key,[dates,[],[]])
            np.testing.assert_array_equal(dates,data[0])
            data[1].append(np.concatenate(by_day))
            data[2].append(np.concatenate(by_name))
    return result


def estimate():
    rng=np.random.default_rng(1133)
    with tempfile.TemporaryDirectory() as tmp:
        result=collect(Path(tmp))
    rows=[]
    for key,(dates,v,u) in sorted(result.items()):
        branch,year,h=key.split('_')
        daily=np.concatenate(v).T
        per_name=np.concatenate(u)
        delta=daily.sum(axis=0)
        np.testing.assert_allclose(delta,per_name.sum(axis=1),atol=1e-12,rtol=0)
        r=pd.DataFrame(dict(block=int(year),h=int(h),round=np.concatenate([
            np.tile(idx,2) for idx in np.split(ROUNDS,5)]),
            base=np.tile(np.repeat(['L_J','XP'],50),5),delta=delta,
            rest5=delta-np.sort(daily,axis=0)[:5].sum(0),
            rest3_names=delta-np.sort(per_name,axis=1)[:,:3].sum(1),
            names=(per_name < -1e-12).sum(1),days=(daily<0).sum(0),n=len(dates)))
        for length in LENGTHS:
            for name,col in bounds(daily,length,rng).items():
                r[name+str(length)]=col
        rows.append(r)
    out=pd.concat(rows).sort_values(['round','block','h','base'])
    idx=['round','block','h']
    assert len(out)==3000 and not out.duplicated(idx+['base']).any()
    def read(name):
        return pd.concat([pd.read_csv(HERE/f'results{w}/{name}.csv') for w in range(1,6)])
    ledger=read('ledger')
    annual=ledger[~ledger.block.str.contains('Q')].copy()
    annual.block=annual.block.astype(int)
    for base,d in out.groupby('base'):
        ref=annual if base=='XP' else read('diagnostics')
        c=d.set_index(idx).sort_index()
        p=ref.set_index(idx).sort_index()
        assert c.index.equals(p.index)
        for k in (['delta'] if base=='XP' else ['delta','rest5','rest3_names']):
            np.testing.assert_allclose(c[k],p['vs_xp' if base=='XP' else k],atol=2e-12,rtol=0)
    return out


if __name__=='__main__':
    synthetic()
    if sys.argv[1:]==['--test']:
        print('PASS synthetic stress')
    elif sys.argv[1:] in ([],['--write']):
        out=estimate()
        report=HERE/'stress.csv'
        if sys.argv[1:]==['--write']:
            out.to_csv(report,mode='x',index=False,float_format='%.13g')
        else:
            pd.testing.assert_frame_equal(out.reset_index(drop=True),pd.read_csv(report),
                                          check_exact=False,atol=2e-12,rtol=0)
        print('PASS paired diagnostics',len(out))
    else:
        raise SystemExit('Use --test, --write or no arguments to verify')
