"""Synthetic rehearsal without writing report tables."""
import sys
import re
from control05_scores import emit
from study.source import fixture,code,SYNTH,TEMP,ROLES
from study.measure import measure,compare,require


def pilot(mode,num):
    require(mode in SYNTH and re.fullmatch('[0-9]{2}',num),'scope')
    log = TEMP/('study_pilot_'+mode+'_'+num+'.jsonl')
    before = code()
    emit(log,'START',code=before,mode=mode,sha=SYNTH[mode])
    try:
        reports = []
        for role in ROLES:
            def step(book):
                emit(log,'STEP',role=role,book=book)
            result = measure(role,mode,*fixture(mode,role),step)
            print(role,len(result),sum(map(len,result.values())),flush=True)
            reports.append(result)
        maximum = compare(*reports)
        require(code()==before,'drift')
    except BaseException as e:
        emit(log,'ERROR',reason=repr(e))
        raise
    emit(log,'SUCCESS',maximum=maximum)
    print(max(maximum.values()))


if __name__=='__main__':
    pilot(*sys.argv[1:])
