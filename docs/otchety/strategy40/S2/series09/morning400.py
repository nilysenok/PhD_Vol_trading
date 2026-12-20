"""Attribute the omitted T dates to early and later purchases. No recalculation."""
import json
import sys
import numpy as np
from k12dev import TEMP,sha,write,attempt
from .runner import FOLDER


def split(out):
    records={r['id']:r['output'] for r in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines())
             if r['state']=='COMPLETE'}
    def checked(filename):
        file=TEMP/'r400a'/filename
        assert sha(file)==records['r400a'][filename]
        return file
    s=json.loads(checked('summary.json').read_text())['scenarios']
    days=np.load(checked('signals.npz'))['days']
    split=(days.astype('datetime64[Y]').astype(int)+1970<2019).sum()
    result={}
    for sc,item in s.items():
        with np.load(checked(sc+'.npz')) as file:
            fills={k:x[x['q']>0] for k,x in file.items()}
        result[sc]={}
        for k in 'ABC':
            keys={(r['day'],r['j']) for r in fills[k]}
            sums=np.zeros((2,2,2),np.int64)
            for x in fills['T']:
                if (x['day'],x['j']) not in keys:
                    sums[int(x['day']>=split),int(x['initial']>=16)]+=[1,x['net']]
            verify=np.array(item['extra'][k]['composition'])[:,3]
            assert np.array_equal(sums.sum(1)/[1,100],verify)
            result[sc][k]=sums/[1,100]
    write(out/'money.json',result)
    for k,v in result['base'].items():
        print(k,v.sum(0),v[:,0])


if __name__=='__main__':
    with attempt(sys.argv[1],['runner.py','morning400.py','CARD400.md','rules400.py'],FOLDER) as output:
        split(output)
