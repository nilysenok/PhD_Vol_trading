"""Preserve original log, resume unrequested slots, one retry of socket timeout."""
import scan,inspect,json,datetime as dt,time,re
from pathlib import Path
src=inspect.getsource(scan.parse)
src=src.replace('family=',"""rec['heading']=title[:230]
        family=""").replace("Geneva,? ","(?:Geneva|London|New York),? ")
exec(src,vars(scan))
exec(inspect.getsource(scan.fetch).replace('timeout=18','timeout=60'),vars(scan))
first=[json.loads(line) for line in Path('scan.jsonl').read_text().splitlines()]
assert [tuple(r[k] for k in ('period','kind','url')) for r in first]==list(scan.urls())
assert first[7].get('error')=="timeout('The read operation timed out')"
assert all(r['status'] in ['pdf','cover_check'] for r in first[:7])
assert all(r['status']=='not_checked_after_stop' for r in first[8:])
parse_full=scan.parse
def verify(r,b):
    if old.get('sha256') and old['sha256']!=r['sha256']:
        r.update(status='digest_mismatch');return
    parse_full(r,b)
scan.parse=verify
stop=False
with open('second.jsonl','x') as out:
    for old in first:
        if old['status']=='pdf':continue
        r={k:old[k] for k in ('period','kind','url')}
        r['status']='not_checked_after_stop'
        if not stop:
            r['checked_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
            stop=scan.fetch(r)
            if r.get('error')=="timeout('The read operation timed out')":stop=False
            print(r['period'],r['kind'],r['status'],r.get('error',''),flush=True)
            time.sleep(1)
        print(json.dumps(r),file=out,flush=True)
