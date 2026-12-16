"""Independent K839 five-head nuisance reconstruction, without native current y."""
from pathlib import Path
import json
import numpy as np
from kernel import evaluate,HEADS
from inputs import bank as rebuild_bank,morning,source

BASE=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent


def load(path):
    with np.load(path) as a:return {k:a[k] for k in a.files}


def main():
    validation=json.loads((OUT/'input_validation.json').read_text())
    assert validation['passed'] and len(validation['banks'])==len(validation['queries'])==18
    initial=rebuild_bank('full','2015-01-01');q0=float(np.median(initial['q']))
    destination=OUT/'nuisance';destination.mkdir(exist_ok=True)
    report=[];values=0
    frames={tag:source(f'{year}-12-31') for tag,year in [('full',2016),('T2019',2018)]}
    for path in sorted((BASE/'early_836').glob('nuisance_*.npz')):
        suffix=path.stem[len('nuisance_'):]
        reference_bank=load(BASE/f'early_836/bank_{suffix}.npz');reference_query=load(BASE/f'early_836/query_{suffix}.npz');actual=load(path)
        tag=suffix.split('_')[0]
        bank=rebuild_bank(tag,reference_bank['cut'])
        query=morning(frames[tag],sorted(frames[tag].ticker.unique()),reference_query['s'])
        np.testing.assert_array_equal(actual['s'],query['s'])
        assert actual['q0']==q0 and actual['bank_hash']==reference_bank['bank_hash']
        assert actual['bank_cut']==bank['cut']
        n=len(bank['s']);t=len(query['s'])
        expected=np.broadcast_to(query['B'][None,:,:,None],(5,t,17,3)).copy()
        mu=np.ones_like(expected);stats=np.zeros((t,17,13));stats[:,:,11]=n
        for j in range(17):
            for h in range(3):assert len(np.unique(bank['v'][:,j,h]))==n
            ready=query['source_known']&query['ready'][:,j]
            response=bank['Y'][:,j]/bank['B'][:,j,None]
            for k in np.flatnonzero(ready):
                heads,weights,scores,temperature,known=evaluate(query['a'][k,j],query['c'][k],query['q'][k],bank['a'][:,j],bank['c'],bank['q'],response,query['B'][k,j],q0)
                if weights['M'] is None:continue
                stats[k,j,:5]=[scores[name] for name in HEADS]
                stats[k,j,5:10]=[np.sum(weights[name]) for name in HEADS]
                stats[k,j,10]=temperature;stats[k,j,12]=known
                if known:
                    for z,name in enumerate(HEADS):
                        expected[z,k,j]=heads[name];mu[z,k,j]=heads[name]/query['B'][k,j]
        diff=abs(expected-actual['H']);rel=diff/actual['H']
        assert diff.max()<=1e-11 and rel.max()<=1e-11,(path.name,rel.max())
        np.testing.assert_allclose(mu,actual['mu'],atol=1e-11,rtol=1e-11)
        np.testing.assert_array_equal(stats[:,:,11:],actual['stats'][:,:,11:])
        error=abs(stats[:,:,:11]-actual['stats'][:,:,:11]);limit=1e-9*np.maximum(1,abs(actual['stats'][:,:,:11]))
        assert np.all(error<=limit),(path.name,float(np.max(error/limit)))
        np.savez_compressed(destination/path.name,s=query['s'],H=expected,mu=mu,stats=stats,q0=q0,bank_cut=actual['bank_cut'],bank_hash=actual['bank_hash'])
        values+=expected.size
        report.append(dict(file=path.name,origins=t,bank=n,known=int(stats[:,:,12].sum()),max_relative_H_error=float(rel.max())))
        print(path.name,flush=True)
    assert len(report)==18
    result=dict(files=report,head_values=values,passed=True)
    (OUT/'nuisance_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
