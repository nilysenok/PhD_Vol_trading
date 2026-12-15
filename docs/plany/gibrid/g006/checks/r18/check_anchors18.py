"""K621 inputs only, after own54 source anchors are frozen. No R17 author outputs."""
from pathlib import Path
import csv,gzip,hashlib,json
import numpy as np
from source18 import HERE,G006,permit as require_permit
from storage18 import write

NAMES=tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())

def check():
    require_permit()
    if not(HERE/'own/LOCK.jsonl.gz').exists():raise PermissionError('own complete18 freeze first')
    lock=json.loads((HERE/'R18_SOURCE_LOCK.json').read_text())['canonical']
    selected={(r['branch'],str(r['block']),int(r['h']),r['rule']):r for r in lock['selected_matrices']}
    # Only prior independently published index metadata, no score columns.
    index=[]
    with (G006.parent/'proverka/freeze618.csv').open()as f:
        for r in csv.DictReader(f):
            if r['rule']in ('B','XP','T','P','OR'):
                index.append({k:r[k]for k in ('branch','block','h','rule','days')})
    assert len(index)==270
    results=[]
    for y in (2016,2018):
        branch='full'if y==2016 else'T2019';ownbranch='E'+str(y)
        item=next(r for r in lock['caches']if r['end']==y)
        expected_name=f'K621_S01_{y}_29989b4404d294aeac5952d90bf528e9a2a3a05c6963538fec526ed7500f6fd7.gz'
        assert item['path']=='g006/cache/'+expected_name
        path=G006/'cache'/expected_name
        h=hashlib.sha256()
        with path.open('rb')as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        assert h.hexdigest()==item['compressed_sha256']
        streamsha=hashlib.sha256();own={}
        with gzip.open(path,'rb')as source:
            for meta in index:
                if meta['branch']!=branch:continue
                n=int(meta['days'])*17;blob=source.read(n*8)
                assert len(blob)==n*8;streamsha.update(blob)
                if meta['h']!='22'or meta['rule']not in ('B','XP','T'):continue
                key=branch,meta['block'],22,meta['rule'];spec=selected[key]
                assert int(meta['days'])==spec['days']
                assert hashlib.sha256(blob).hexdigest()==spec['sha256']
                if meta['block']not in own:
                    p=HERE/'own'/f"{ownbranch}_{meta['block']}_predictions.jsonl.gz"
                    with gzip.open(p,'rt')as f:own[meta['block']]=[json.loads(l)for l in f]
                rows=own[meta['block']]
                assert len(rows)==n
                assert all(r['ticker']==NAMES[i%17]for i,r in enumerate(rows))
                assert all(rows[i]['s']<=rows[i+1]['s']for i in range(len(rows)-1))
                left=np.array([r[meta['rule']]for r in rows],dtype='<f8')
                right=np.frombuffer(blob,dtype='<f8')
                diff=np.abs(left-right);tol=1e-14+1e-10*np.abs(right)
                assert np.all(diff<=tol),(key,float(diff.max()))
                results.append(dict(branch=branch,block=meta['block'],h=22,rule=meta['rule'],rows=n,
                                    own_sha256=hashlib.sha256(left.tobytes()).hexdigest(),canonical_sha256=spec['sha256'],
                                    exact_equal=bool(np.array_equal(left,right)),max_abs=float(diff.max()),
                                    relative_tolerance_fraction=float((diff/tol).max())))
            assert not source.read(1)
        assert streamsha.hexdigest()==item['uncompressed_sha256']
    assert len(results)==54
    write(HERE/'ANCHOR_COMPARE_INITIAL.jsonl.gz',results)
    print('R18_ANCHORS_PASS',len(results),'exact',sum(r['exact_equal']for r in results),'max',max(r['max_abs']for r in results),flush=True)

if __name__=='__main__':check()
