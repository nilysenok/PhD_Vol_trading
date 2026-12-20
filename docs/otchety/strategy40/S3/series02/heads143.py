import json
import numpy as np
from s3audit import a,BASE,HERE,table


def verify():
    events = list(map(json.loads,(HERE/'log143.jsonl').read_text().splitlines()))
    path = BASE/'143'/events[0]['attempt']
    assert events[-1]['event']=='COMPLETE'
    books = {}
    for e in events:
        if e['event']!='PAIR_AGREES':
            continue
        key = e['name']
        src = path/(key+'.npz')
        assert a.digest(src)==e['output']
        with np.load(src) as z:
            books[key] = z['rights'][::9][z['decisions']]
    rows = []
    for k in 'ABC':
        have = books[k]
        head = books['H']
        assert not (head&~have).any() and ((have&~head).sum(1)<=1).all()
        for half,t in enumerate((slice(0,48),slice(48,84)),1):
            ref = books[k+'2'][t]
            diff = have[t]!=ref
            rows.append([k,half,diff.any(1).sum(),diff.any(0).sum(),
                         ((have[t]&~ref).any(1)&(~have[t]&ref).any(1)).sum(),
                         (ref!=books['K1'][t]).any(1).sum()])
    print(table(['Идея','Часть','Месяцев против X2','Имён','Двусторонних замен','X2 и К1 различны'],rows))


if __name__=='__main__':
    verify()
