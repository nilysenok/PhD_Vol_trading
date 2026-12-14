"""One-to-one audit of C126 §5 lists from already published rights and trades."""
import json
import os
from pathlib import Path
from retro_books import HERE, RUN, read, sha, check, input_frame
from analiz126_author import inventory, labels, EXPECTED


def keys(table,column):
    values = [(t,str(d.date())) for t,d in zip(table.ticker,table[column]) if d.year>=2015]
    check(len(set(values))==len(values),'duplicate IDs')
    return set(values)


def verify():
    state = HERE.parent/'state'
    root = RUN/'diap_c126_author_01'/'selected'
    saved = state/'analiz126_author_01/analysis.json'
    independent = state/'analiz126_check_details.json'
    entries = (saved.parent/'journal.jsonl').read_text().splitlines()
    check(json.loads(entries[-1])['sha256']==sha(saved),'author')
    other = (state/'analiz126_check.jsonl').read_text().splitlines()
    check(json.loads(other[-1])['hashes'][independent.name]==sha(independent),'independent')
    recorded = read(saved)['hashes']
    expected = read(independent)['comparisons']
    views,_ = inventory(root,{})
    events,fills,result = {},{},{}
    for name in EXPECTED[2:]:
        data = views[name]['artifacts']
        for field,column,dest in [('events','signal_date',events),('trades','vhod',fills)]:
            obj = data[field]
            check(recorded[obj['path']]==obj['sha256'],'unbound table')
            dest[name] = keys(input_frame(root,obj,['ticker',column]),column)
        check(fills[name]<=events[name],'purchase without signal')
    for k in EXPECTED[-6:]:
        ref,control,*others = labels(k)
        groups = dict(n1=fills[k]-events[ref],n2=fills[control]-events[k])
        for name in others:
            groups[name] = (fills[k]-events[name])|(fills[name]-events[k])
        actual = {name:[list(z) for z in sorted(v)] for name,v in groups.items()}
        check(actual==expected[k]['analysis'],k)
        result[k] = {name:len(v) for name,v in groups.items()}
    return dict(author=sha(saved),independent=sha(independent),matches=result)


if __name__=='__main__':
    dest = HERE.parent/'state/analiz126_identity.jsonl'
    with dest.open('x') as out:
        def emit(status,**details):
            print(json.dumps(dict(status=status,**details)),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code=sha(Path(__file__)))
        try:
            emit('SUCCESS',**verify())
        except BaseException as exc:
            emit('ERROR',detail=str(exc))
            raise
