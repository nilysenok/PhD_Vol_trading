"""One analysis of integrated05_02. The executable has no parameter for a real market."""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from candidate.agreement import digest, auxiliary, timing
from candidate.features import PAIRS
from candidate.numbers import family,reconcile
from candidate.wave import PLAN, restore, receipt, TEMP, ROLES
from control05_scores import compare, emit
from r05_adapter import bind,require

HERE = Path(__file__).resolve().parent
PIN = '186631f10f5a9c3423ea017e069001c795cd9da2b734f314577564414f249eb6'


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def role(root,name):
    iterator = restore(root,name)
    source = next(iterator)
    next(iterator)
    analysis,contrasts,controls,units = {},{},{},{}
    for lag in (2,3):
        kept = {}
        for label in [q for q in PLAN if q.startswith(str(lag)+'_')]:
            t,_ = next(iterator)
            book = label[2:]
            analysis[label] = reconcile(t)
            if book=='E_REF':
                units[lag] = t['units'].to_dict(orient='records')
            else:
                kept[book] = {k:t[k] for k in ('requests','trades','opportunity') if k in t}
        for prefix in ('','E_'):
            for test,base in PAIRS.items():
                a,b = [dict(kept[prefix+k],opportunity=kept[k]['opportunity']) for k in (test,base)]
                contrasts[f'{lag}_{prefix}{test}'] = digest(test,a,b,bool(prefix))
        controls[str(lag)] = dict(market=auxiliary(kept['C'],kept['CM']),delay=timing(kept['AD'],kept['AI']))
    require(units[2]==units[3],'unit changes')
    counts = analysis['2_A']['counts']
    require(all(v['counts']==counts for v in analysis.values()),'calendar')
    series = [[a-b for a,b in zip(analysis['2_'+p]['annual'],analysis['2_'+q]['annual'])]
              for p,q in PAIRS.items()]
    return dict(books=analysis,pairs=contrasts,other=controls,units=units[2],unit_guard=source['unit_guard'],
                B7=family(series,counts),B4=family(series,counts,True))


def run(version):
    require(re.fullmatch('[0-9]{2}',version),'version')
    bind()
    log = HERE/('diagnostic'+version+'.jsonl')
    root = TEMP/'integrated05_02'
    inputs = {k:checksum(HERE/k) for k in ('diagnostic.py','agreement.py','numbers.py','support.py',
                                          'DIAGNOSTIC.md','features.py','../control05_scores.py')}
    emit(log,'START',code=inputs,pin=PIN)
    try:
        require(root.resolve()==root and checksum(root/'wave.jsonl')==PIN
                and checksum(HERE/'integrated02.jsonl')==PIN,'not synthetic')
        start,end = map(json.loads,(root/'wave.jsonl').read_text().splitlines())
        require(start['mode']=='SYNTHETIC' and end['status']=='SUCCESS'
                and end['saved']==receipt(root),'unverified publication')
        a,b = [role(root,r) for r in ROLES]
        maximum = compare(a,b)
        require(receipt(root)==end['saved'] and all(checksum(HERE/k)==v for k,v in inputs.items()),
                'changed during review')
    except BaseException as exc:
        emit(log,'ERROR',reason=repr(exc))
        raise
    emit(log,'SUCCESS',ceiling=maximum,result=a)
    print(checksum(log), maximum)


if __name__=='__main__':
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP/'numba')
    run(sys.argv[1])
