"""Reasons only. No alternative entry, sale or contrast."""
import json
import numpy as np
from k12dev import TEMP,sha,attempt,write,panel
from .runner import FOLDER
from .verify_prices import standard,assignment


def reasons(folder):
    record,=[x['output'] for x in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines())
             if x['state']=='COMPLETE' and x['id']=='r415a']
    p=panel()
    h=assignment(p,standard)
    reasons={}
    for filename,digest in sorted(record.items()):
        if not filename.endswith('.npz') or filename=='signals.npz':
            continue
        file=TEMP/'r415a'/filename
        assert sha(file)==digest
        with np.load(file) as data:
            t,b,u,c=(data[k] for k in 'TBUC')
        failed={(a['day']+1,a['j']) for a in t if a['posted'] and a['status'] in ('no_open','guard')}
        positions={(a['day'],a['j']):a for a in u}
        moved=sum((r['day'],r['j']) in failed for r in b)
        assert moved==sum(b['effective'])
        z=np.zeros(5,int)
        for a in c:
            d,j=int(a['day']),a['j']
            i=p.first+d
            slot=h[i,j]
            if not slot:
                tag=0
            elif not p.close[i,j,50]<min(p.close[i,j,slot-9:slot-3]):
                tag=1
            elif any((d-s,j) in positions for s in range(1,5)):
                tag=2
            elif positions[d,j]['q']:
                tag=3
            else:
                tag=4
            z[tag]+=1
            assert bool(a['effective'])==(tag==4)
        reasons[filename]=dict(morning=[len(failed),moved,int(sum(b['q']>0))],evening=z)
    write(folder/'counts.json',reasons)
    print(reasons)


if __name__=='__main__':
    with attempt('empty415a',['runner.py','empty415.py','rules415.py','CARD415.md','verify_prices.py'],FOLDER) as output:
        reasons(output)
