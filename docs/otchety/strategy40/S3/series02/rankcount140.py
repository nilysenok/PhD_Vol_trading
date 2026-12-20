"""Assignment-level power of a paired ranking test by half."""
from s3audit import a,BASE,HERE,table
import sys
import json
import numpy as np


def coverage(n,refs):
    log = (HERE/f'log{n}.jsonl').read_text()
    events = list(map(json.loads,log.splitlines()))
    path = BASE/str(n)/events[0]['attempt']
    assert log==(path/'journal.jsonl').read_text() and events[-1]['event']=='COMPLETE'
    pins = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    rows = []
    for key,ref in zip('ABC',refs.split(',')):
        scores = []
        for k in (key,ref):
            src = path/(k+'.npz')
            assert a.digest(src)==pins[k]
            with np.load(src) as z:
                scores.append(z['rights'][::9][z['decisions']])
                if k==key:
                    counts = np.isfinite(z['ranking']).sum(1)
        for tag,part in [('h1',slice(0,48)),('h2',slice(48,84))]:
            changed = scores[0][part]!=scores[1][part]
            replace = np.sum(scores[0][part]&~scores[1][part])
            rows.append([key,ref,tag,int(counts[part].min()),float(np.median(counts[part])),
                         (counts[part]>=3).sum(),changed.any(1).sum(),changed.any(0).sum(),replace])
    print(table(['Идея','Пара','Часть','Мин. имён','Медиана имён','Месяцев ≥3',
                 'Различных месяцев','Затронуто имён','Новых назначений'],rows))


if __name__=='__main__':
    coverage(int(sys.argv[1]),sys.argv[2])
