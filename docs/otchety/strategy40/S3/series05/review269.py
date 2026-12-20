"""Preserve an exclusive audit trail before reading previously observed signed books."""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from datetime import datetime,timezone

HERE = Path(__file__).resolve().parent
LOG = HERE/'logHISTORY269.jsonl'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    files = [HERE/name for name in ('history269.py','diagnostics269.py','review269.py',
        'test_s3_review269.py','METHOD269.md','path5.py','tables5.py','pin5.py','flow5.py',
        'logRISK264.jsonl','RISK264.md')]
    root = HERE.parent
    prior = [root,*(root/f'series0{n}' for n in range(2,6))]
    for n,folder in enumerate(prior):
        files.extend([folder/'PLAN.csv',folder/'RESULTS.csv'])
        for j in range(70+n*40,110+n*40):
            files.append(folder/('attempt02.jsonl' if j==70 else f'log{j}.jsonl'))
        if n<4:
            files.extend([folder/f'history{109+40*n}.py',folder/'CANDIDATES.csv',folder/'REVIEW.md'])
    for ix,key,stop in [(1,'corrections',3),(2,'payments',4)]:
        files.extend(prior[ix]/key/f'log{i}.jsonl' for i in range(1,stop+1))
    names = [os.path.relpath(f,HERE) for f in files]
    for args in (['ls-files','--error-unmatch'],['diff','--exit-code','HEAD']):
        subprocess.run(['git',*args,'--',*names],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    return {name:digest(HERE/name) for name in names}


def produce():
    from history269 import collect
    from diagnostics269 import render
    frame = collect()
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        pairs,episodes = render(frame)
    data = {key:df.to_csv(float_format='%.12g',lineterminator='\n') for key,df in
            [('CANDIDATES.csv',frame),('EPISODES269.csv',episodes),('PAIRS269.csv',pairs)]}
    data['DIAGNOSTICS.md'] = output.getvalue().rstrip()+'\n'
    return data


def write(handle,event,**values):
    row = dict(event=event,time=datetime.now(timezone.utc).isoformat(),**values)
    handle.write(json.dumps(row,ensure_ascii=False)+'\n')
    handle.flush()
    os.fsync(handle.fileno())


def main(argv):
    assert __debug__ and argv in ([],['--write'])
    files = sources()
    if argv:
        with LOG.open('x') as out:
            write(out,'START',files=files,trials=0)
            try:
                result = produce()
                assert sources()==files
                evidence = {}
                for name,content in result.items():
                    path = HERE/name
                    with path.open('x') as handle:
                        handle.write(content)
                    assert path.read_text()==content
                    evidence[name] = digest(path)
                write(out,'COMPLETE',outputs=evidence,trials=0)
            except BaseException as error:
                write(out,'STOP',error=repr(error))
                raise
    else:
        start,end = [json.loads(v) for v in LOG.read_text().splitlines()]
        assert start['event']=='START' and files==start['files'] and end['event']=='COMPLETE'
        for name,value in produce().items():
            path = HERE/name
            assert digest(path)==end['outputs'][name] and value==path.read_text()
    print('PASS',digest(LOG))


if __name__=='__main__':
    main(sys.argv[1:])
