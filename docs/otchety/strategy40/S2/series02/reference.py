"""Accounting reference only. The trading rules never receive this array."""
import json
import sys
import numpy as np
from k12dev import HERE,TEMP,attempt,sha,panel
FOLDER=HERE/'series02'


def make(dest):
    import control_dev as c
    p=panel()
    prior=json.loads((HERE/'ATTRIBUTION.json').read_text())
    for name in ('10m','1d'):
        for index in (False,True):
            file=c.bars._put(name,'razrabotka',None,index)
            assert sha(file)==prior['inputs'][file.name]
    data,check=c.baseline()
    bi=data[0].port
    assert bi.index.equals(p.days)
    net=bi.trading_ret.to_numpy()*1e7
    exp=bi.ekspoziciya.to_numpy()
    assert abs(net.sum()-prior['BI03']['net'])<1e-6
    assert abs(exp.mean()*100-prior['BI03']['exposure'])<1e-10
    assert np.allclose(bi.total_ret,(1-exp)*p.rf+net/1e7,rtol=0,atol=1.e-12)
    np.savez_compressed(dest/'reference.npz',days=p.days.values,net=net,exp=exp)
    print(check['comparisons'],check['max_error'],((net!=0)|(exp>0)).sum())


def read(days):
    loc=TEMP/'calendar02a'/'reference.npz'
    records=[r for r in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines())
             if r['id']=='calendar02a']
    assert [r['state'] for r in records]==['START','COMPLETE']
    assert sha(loc)==records[1]['output'][loc.name]
    with np.load(loc) as raw:
        assert np.array_equal(days.values,raw['days'])
        return (raw['net']!=0)|(raw['exp']>0),raw['net']


if __name__=='__main__':
    files=['reference.py','ANALYSIS.md','../ATTRIBUTION.json','../control_dev.py','../REVIEW.md']
    with attempt(sys.argv[1],files,FOLDER) as output:
        make(output)
