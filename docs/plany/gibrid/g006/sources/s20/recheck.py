"""One more independent request per local timeout. Keep all earlier attempts."""
from pathlib import Path
from scan import fetch
from tables import inputs, write, russian
import json,time,datetime as dt

def main():
    raw=inputs()
    pending=[r for r in raw if r['status']=='network_error']
    assert [(r['period'],r['kind']) for r in pending]==[(p,'SC') for p in ['Nov14','May15','Nov15','Nov19']]
    assert all(r.get('error')=="timeout('The read operation timed out')" for r in pending)
    stop=False
    with open('supplement.jsonl','x') as out:
        for old in pending:
            r={k:old[k] for k in ('period','kind','url')}
            r['status']='not_checked_after_stop'
            if not stop:
                r['checked_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
                stop=fetch(r)
                if r.get('error')=="timeout('The read operation timed out')":stop=False
                print(r['period'],r['status'],flush=True)
                time.sleep(1)
            print(json.dumps(r),file=out,flush=True)
    records=[]
    retries=[json.loads(line) for line in Path('supplement.jsonl').read_text().splitlines()]
    for r in retries:
        r['ru_status'],names=russian(r)
        records.extend(names)
        r['confirmed_file_version']='no'
        r['first_release_minute']='unverified'
        r['all_revisions']='unknown'
        if r['ru_status']=='inspect':print('inspect',r['period'],r.get('summary'),r.get('russia'))
    write('supplement.csv',retries,'period kind url status checked_utc http location error size sha256 pages created modified date close ru_status summary check_revision first_release_minute confirmed_file_version all_revisions')
    write('extra_names.csv',records,'period kind page y direction name explicit_class')

if __name__=='__main__':main()
