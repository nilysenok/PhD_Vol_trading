import json,time,traceback,sys,fitz
from source import sources,fetch,Path,digest
from parser51 import read

def process(row,log):
    day,cap,url,sha=row
    print(day,flush=True)
    try:
        body=fetch(row)
    except Exception as exc:
        log.write(json.dumps([day,'unavailable',dict(url=url,error=repr(exc))])+'\n')
        return
    try:
        with fitz.open(stream=body,filetype='pdf') as pdf:
            ans=read(pdf[2],day)
            ans.update(sha=sha,url=url,capture=cap)
            log.write(json.dumps([day,'resolved',ans])+'\n')
    except Exception:
        log.write(json.dumps([day,'unresolved',dict(url=url,error=traceback.format_exc())])+'\n')

def verify(p):
    for line in Path(p).read_text().splitlines():
        key,name=line.split()
        assert digest(Path(name).read_bytes())==key

assert __debug__
verify('PIN.sha256')
assert sys.argv[1:] in ([],['retry'])
rows=sources()
dest='events.jsonl'
if sys.argv[1:]:
    verify('FROZEN_1.sha256')
    missing={day:info['url'] for day,state,info in map(json.loads,open(dest))
             if state=='unavailable'}
    rows=[row for row in rows if row[0] in missing and row[2]==missing[row[0]]]
    dest='events_repeat.jsonl'

with open(dest,'x',buffering=1) as log:
    for row in rows:
        process(row,log)
        time.sleep(1)
