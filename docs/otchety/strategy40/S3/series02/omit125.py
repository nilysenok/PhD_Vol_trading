"""The worst leave-two-out outcome is the sum without the two largest differences."""
import json
import numpy as np
from s3audit import a,BASE,HERE,table


def omit(n):
    events = [json.loads(v) for v in (HERE/f'log{n}.jsonl').read_text().splitlines()]
    folder = BASE/str(n)/events[0]['attempt']
    pins = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    def read(key):
        path = folder/(key+'.npz')
        a.require(a.digest(path)==pins[key],key)
        with np.load(path) as x:
            return a.PP*(x['main_G']-x['main_C']).sum(0)
    rows = []
    for key in 'ABC':
        delta = read(key)-read('K0')
        pair = np.argsort(-delta,kind='stable')[:2]
        rest = np.delete(delta,pair).sum()
        least = min(np.delete(delta,[i,j]).sum() for i in range(17) for j in range(i))
        a.equal(rest,least,'omission')
        rows.append([key,' и '.join(a.TICKERS[j] for j in pair),round(delta[pair].sum(),3),round(rest,3)])
    return table(['Идея','Две бумаги','Вклад к К0','Остаток'],rows)


if __name__=='__main__':
    print(omit(125))
