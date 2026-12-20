"""Leave out the best continuous ownership chain for a comparison against K1."""
import json
import numpy as np
from s3audit import a,BASE,HERE,table


def main():
    log = (HERE/'log137.jsonl').read_text()
    events = list(map(json.loads,log.splitlines()))
    path = BASE/'137'/'01'
    assert log==(path/'journal.jsonl').read_text() and events[-1]['event']=='COMPLETE'
    pins = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    rows = []
    for key in ('K1','A','B','C','G','H'):
        source = path/(key+'.npz')
        assert a.digest(source)==pins[key]
        with np.load(source) as z:
            rights = z['rights'][::9]
            net = a.PP*(z['main_G']-z['main_C'])
            if key=='K1':
                control = net
                continue
            gain = net-control
            groups = []
            for j in range(len(rights.T)):
                starts = np.flatnonzero(np.diff(np.r_[0,rights[:,j].astype(int)])>0)
                for t,u in zip(starts,np.r_[starts[1:],len(rights)]):
                    groups.append((gain[t:u,j].sum(),a.TICKERS[j]))
            a.equal(sum(v for v,j in groups),gain.sum(),'all chains')
            best,ticker = max(groups)
            count = z['main_events'].sum(0)
            rows.append([key,len(groups),sum(abs(v)>1e-10 for v,_ in groups),ticker,
                         round(best,4),round(gain.sum()-best,4),*count])
    print(table(['Книга','Цепочки','Изменены','Лидер','Лучшая','Остаток к К1',
                 'Обратных','С продажей и покупкой','С известным убытком'],rows))


if __name__=='__main__':
    main()
