"""Measure how much of the result differs from the predeclared single hurdle."""
import json
import numpy as np
from s3audit import a,BASE,HERE,table


def effects():
    folder = BASE/'116/01'
    logs = list(map(json.loads,(HERE/'log116.jsonl').read_text().splitlines()))
    pins = {v['name']:v['output'] for v in logs if v['event']=='PAIR_AGREES'}
    def read(key):
        path = folder/(key+'.npz')
        a.require(a.digest(path)==pins[key],'hash')
        with np.load(path) as x:
            return {k:x[k] for k in ('gross','fee','main_P','main_source')+
                    (('samples','decisions','barriers') if key=='F' else ())}
    ref = read('F')
    dates = a.read_dates()
    rows = []
    for k in 'ABC':
        z = read(k)
        iv = np.nonzero(z['main_source']>=0)
        t,j = iv
        i = z['main_source'][iv]
        choices = ref['decisions'][t//9,i,j]
        samples = ref['samples'][t//9,i,j]
        changed = choices[:,'ABC'.index(k)]!=choices[:,3]
        past = samples[:,dict(A=0,B=2,C=3)[k]]
        delta,adjusted = [],[]
        for h in ('h1','h2'):
            m = a.rubrics(dates)[h]
            money,exposure = [],[]
            for book in (z,ref):
                money.append(100*(book['gross']-book['fee'])[m].sum())
                exposure.append(book['main_P'][-len(dates):][m].sum()/17)
            delta.append(money[0]-money[1])
            adjusted.append(min(exposure)*(money[0]/exposure[0]-money[1]/exposure[1]))
        rows.append([k,len(i),int(changed.sum()),int((past==0).sum()),int(max(past)),
                     ' / '.join(f'{v:+.3f}' for v in delta),' / '.join(f'{v:+.3f}' for v in adjusted)])
    return table(['Идея','Назначений','Решение отлично от F','Нет опыта','Макс. история','К F','К F поровну'],rows)


if __name__=='__main__':
    print(effects())
