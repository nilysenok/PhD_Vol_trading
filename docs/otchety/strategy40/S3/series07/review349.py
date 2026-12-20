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
LOG = HERE/'logHISTORY349.jsonl'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    root=HERE.parent
    prev=root/'series06'
    log=prev/'logHISTORY309_03.jsonl'
    start,end=map(json.loads,log.read_text().splitlines())
    assert start['event']=='START' and end['event']=='COMPLETE'
    assert all(digest(prev/name)==sha for name,sha in start['files'].items())
    assert digest(prev/'CANDIDATES.csv')==end['outputs']['CANDIDATES.csv']
    files=[prev/name for name in start['files']]
    files.extend([prev/'REVIEW.md',prev/'CANDIDATES.csv',log])
    files.extend(HERE/name for name in ('history349.py','diagnostics349.py','review349.py',
        'test_s3_review349.py','METHOD349.md','pin7.py','flow7.py','tables7.py','path7.py',
        'nearest349.py','mix7.py','PLAN.csv','GUIDE.md','ANALYSIS.md','RESULTS.csv',
        'decade7.py','supplement7.py','admit7.py','log324_01_STOP.jsonl','log327_01_STOP.jsonl'))
    for pattern,count in [('views*.json',42),('TEN*.md',4),('BLOCK*.md',10)]:
        assert len(list(HERE.glob(pattern)))==count
    files.extend(sorted(HERE.glob('views*.json')))
    files.extend(HERE/f'log{n}.jsonl' for n in range(310,350))
    files.extend(HERE/f'time/round{n}.jsonl' for n in range(310,350))
    files.extend(HERE.glob('TEN*.md'))
    files.extend(HERE.glob('BLOCK*.md'))
    names = [os.path.relpath(f,HERE) for f in files]
    for args in (['ls-files','--error-unmatch'],['diff','--exit-code','HEAD']):
        subprocess.run(['git',*args,'--',*names],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    return {name:digest(HERE/name) for name in names}


def produce():
    from history349 import collect
    from diagnostics349 import render
    from pareto309 import boundaries
    from nearest349 import run_graph
    from tables7 import load
    frame = collect()
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        pairs,episodes,spans,payments = render(frame)
        fronts=boundaries(frame)
        nearest,clusters=run_graph(frame,load(349,fields=['months'])['H']['months'])
    data = {key:df.to_csv(float_format='%.12g',lineterminator='\n') for key,df in
            [('CANDIDATES.csv',frame),('EPISODES349.csv',episodes),('PAIRS349.csv',pairs),
             ('FRONT349.csv',fronts),('OVERLAP349.csv',nearest),('CLUSTERS349.csv',clusters),
             ('SPANS349.csv',spans),('PAYMENTS349.csv',payments)]}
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
