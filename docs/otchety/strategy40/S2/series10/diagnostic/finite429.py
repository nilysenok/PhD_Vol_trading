"""Finite values and agreement already checked on the saved screen, no new fitting."""
from pathlib import Path
import math
import json
from series10.access import LOG,TEMP,completed,append,sha


def inspect(a):
    if isinstance(a,dict):
        return sum(map(inspect,a.values()))
    if isinstance(a,list):
        return sum(map(inspect,a))
    if isinstance(a,(int,float)):
        assert math.isfinite(a)
        return 1
    assert a is None or isinstance(a,str)
    return 0


def main():
    key='finite429a'
    log=Path(__file__).parent/(key+'.jsonl')
    assert __debug__ and not log.exists()
    screen='s429a'
    rec,done=completed(LOG,429,'screen',screen)
    signed={f:done['output'][f] for f in ('weights.json','t.json','late.json','folds.json','screen.json')}
    root=TEMP/screen
    append(log,key,'START',number=429,inputs=signed,code=sha(Path(__file__)),journal=sha(LOG),
           purpose='finite numeric values, existing absolute differences, no refit')
    try:
        assert all(sha(root/f)==h for f,h in signed.items())
        data={f:json.loads((root/f).read_text()) for f in signed}
        numbers={f:inspect(d) for f,d in data.items()}
        checks={}
        for lag,label in enumerate(('t','late')):
            saved=data['weights.json'][str(lag)]
            forecasts=data[label+'.json']
            assert [(r['day'],r['name']) for r in saved]==[(r[0],r[1]) for r in forecasts]
            assert all(len(r)==7 for r in forecasts)
            checks[label]=dict(rows=len(saved),max_error=max(r['error'] for r in saved),
                               evaluations=len(saved)*5)
        assert all(sha(root/f)==h for f,h in signed.items())
        append(log,key,'COMPLETE',numbers=numbers,checks=checks)
        print(numbers,checks)
    except Exception as exc:
        append(log,key,'ERROR',reason=repr(exc))
        raise


if __name__=='__main__':
    main()
