"""Verify every assignment and compare rights on identical calendars from sealed books."""
import json
import sys
import numpy as np
from s3audit import a,BASE,HERE,table


def seats(n,refs):
    log = (HERE/f'log{n}.jsonl').read_text()
    events = list(map(json.loads,log.splitlines()))
    path = BASE/str(n)/events[0]['attempt']
    assert log==(path/'journal.jsonl').read_text() and events[-1]['event']=='COMPLETE'
    pins = {v['name']:v['output'] for v in events if v['event']=='PAIR_AGREES'}
    books = {}
    for k in pins:
        src = path/(k+'.npz')
        assert a.digest(src)==pins[k]
        with np.load(src) as z:
            rights = z['rights'][::9]
            t = z['decisions']
            assert len(t)==84
            marks = rights[t]
            hours = z['main_held'].sum()
            available = None
            if 'ranking' in z.files:
                score = z['ranking']
                available = int(np.isfinite(score).sum())
                expected = np.zeros_like(rights)
                for j,(start,end) in enumerate(zip(t,np.r_[t[1:],len(rights)])):
                    chosen = sorted(np.where(score[j]>0)[0],key=lambda v:-score[j,v])[:3]
                    expected[start:end,chosen] = z['passed'][j,chosen]
                np.testing.assert_array_equal(expected,rights)
            net = 100*(z['gross']-z['fee'])
            books[k] = marks,hours,available,net
    dates = a.read_dates()
    rows = []
    for key,mate in zip('ABC',refs.split(',')):
        for name in (key,mate,key+'2'):
            marks,hours,num,net = books[name]
            changes = (marks!=books[key][0]).any(1)
            diff = books[key][-1]-net
            rows.append([key,name,num,marks.sum(),(~marks.any(1)).sum(),changes.sum(),hours,
                         *[round(diff[a.rubrics(dates)[v]].sum(),4) for v in ('h1','h2')]])
    print(table(['Идея','Книга','Оценок','Мест','Пустых месяцев','Разных месяцев','Часов',
                 'Идея минус книга до 2019','С 2019'],rows))


if __name__=='__main__':
    seats(int(sys.argv[1]),sys.argv[2])
