"""Recheck differences in the historical title only with matching SHA-256."""
import datetime as dt, json, inspect, time
from pathlib import Path
import scan
from tables import inputs
raw=inputs()
assert len(Path('second.jsonl').read_text().splitlines())==47
assert all(x['status'] in {'pdf','cover_check','notice','unconfirmed_notice'} or
           x.get('http') in [404,410] or x.get('error')=="timeout('The read operation timed out')" for x in raw)
exec(inspect.getsource(scan.parse).replace('family=',"""rec['heading']=title[:230]
        title=title.replace("INDICES","INDEXES")
        family="""),vars(scan))
parse=scan.parse
def check(r,b):
    if old['sha256']!=r.get('sha256'):
        r['status']='digest_mismatch';return
    parse(r,b)
scan.parse=check
with open('covers.jsonl','x') as out:
    for old in raw:
        if old['status']!='cover_check':continue
        r={k:old[k] for k in ('period','kind','url')}
        r['checked_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
        stop=scan.fetch(r)
        print(json.dumps(r),file=out,flush=True)
        if stop or r['status']=='digest_mismatch':break
        time.sleep(1)
