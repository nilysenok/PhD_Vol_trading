"""One write-once extraction of five S5CTRL score views. No history loader."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
TEMP = HERE.parents[3]/'data/run/strategy40/S5'
ROLES = ['author','independent']
FIXTURES = {'cash':'de52ce5ca66c8716a689e1345b743d182959a2796653c99ce78c5ebd398d18ef',
            'positive':'d31205e33edd045487625ce3046b5d81efc2a9f0f339ab6f3c441eb4ebf887b8'}
VIEWS = {'C118:CTRL-S5':{'original_unmasked_standard','original_cut_standard',
                         'normalized_cut_standard','normalized_cut_fullraw'},
         'C118:S5-1':{'primary'}}
HASHES = {'author':'292d402418cbcef13954839ada3fb8f9fb760c448bf909dc4824b28db60804c5',
          'independent':'e65682816762a895f2dd76b6436e72265bd5943d6ada0fa1a94dfcb6fe4c68f9',
          'pair':'2ddbdad24687f3e4386b79326327723e524ace41bf3aece70953531dfb86ecb6'}
REL = 'selected/result.json'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(path,expected):
    check(path.resolve()==path and path.is_file() and path.stat().st_nlink==1,'file identity')
    buf = path.read_bytes()
    check(sha(buf)==expected,'wrong digest')
    return buf


def records(path,digest):
    return [json.loads(row) for row in read(path,digest).splitlines()]


def emit(log,event,**kwargs):
    data = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**kwargs)
    raw = json.dumps(data,sort_keys=True,allow_nan=False).encode()+b'\n'
    with log.open('xb' if event=='START' else 'ab') as out:
        check(out.write(raw)==len(raw),'short log')
        out.flush()
        os.fsync(out.fileno())


def project(root,role,rows):
    check(rows[-1]['status']=='SUCCESS','incomplete')
    pub, = [e for e in rows if e['status']=='PUBLISHED' and e['role']==role]
    digest = pub['files'][REL]
    result = json.loads(read(root/role/REL,digest))
    check(set(result)==set(VIEWS),'scope')
    for key,views in VIEWS.items():
        check(set(result[key])==views,'missing views')
        for record in result[key].values():
            check(set(record['years'])==set(map(str,range(2015,2022))),'years')
    return digest,result


def json_safe(x):
    if isinstance(x,dict):
        return {k:json_safe(v) for k,v in x.items()}
    if isinstance(x,list):
        return [json_safe(v) for v in x]
    if type(x)==float and math.isnan(x):
        return {'undefined_float':'NaN'}
    return x


def compare(a,b):
    if isinstance(a,dict):
        check(isinstance(b,dict) and set(a)==set(b),'different keys')
        return max((compare(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,list):
        check(isinstance(b,list) and len(a)==len(b),'different lengths')
        return max((compare(x,y) for x,y in zip(a,b)),default=0.)
    if type(a)==float and type(b)==float:
        if math.isnan(a) and math.isnan(b):
            return 0.
        check(math.isfinite(a) and math.isfinite(b) and abs(a-b)<=2.e-12
              and (a>0)==(b>0) and (a<0)==(b<0),'score mismatch')
        return abs(a-b)
    check(a==b and type(a)==type(b),'exact mismatch')
    return 0.


def action(mode,log):
    allow = mode in FIXTURES
    check(allow or mode=='pair' and set(HASHES)==set(ROLES+['pair']),'unbound pair')
    emit(log,'START',mode=mode,code=sha(Path(__file__).read_bytes()),
         pins=FIXTURES[mode] if allow else HASHES)
    try:
        if not allow:
            for case in FIXTURES:
                fixture = [json.loads(row) for row in (HERE/f'scores05_{case}_02.jsonl').read_bytes().splitlines()]
                check([r['event'] for r in fixture]==['START','SUCCESS'] and fixture[0]['mode']==case
                      and fixture[0]['code']==sha(Path(__file__).read_bytes())
                      and fixture[0]['pins']==FIXTURES[case],'synthetic check')
            pair = records(TEMP/'pair05_01.jsonl',HASHES['pair'])
            check([p['status'] for p in pair]==['START','SUCCESS'] and
                  all(r['calls']==0 for r in pair),'technical pair')
        results,pins = {},{}
        for role in ROLES:
            if allow:
                root = TEMP/('sample05_'+mode+'_04')
                rows = records(root/'wave.jsonl',FIXTURES[mode])
            else:
                root = TEMP/f'S5CTRL_{role}_01'
                rows = records(root/'run.jsonl',HASHES[role])
                check([r['status'] for r in rows]==['START','BOOT','CALL','CALL','PUBLISHED','SUCCESS']
                      and rows[0]['role']==role and
                      [r['start']['name'] for r in rows[2:4]]==list(VIEWS),'wrong sequence')
            pins[role],results[role] = project(root,role,rows)
        maximum = compare(results['author'],results['independent'])
        emit(log,'SUCCESS',maximum=maximum,results=json_safe(results),pins=pins)
        print(mode,pins,maximum,sha(log.read_bytes()))
    except BaseException as exc:
        emit(log,'ERROR',reason=repr(exc))
        raise


if __name__=='__main__':
    mode = sys.argv[1]
    check(mode in (*FIXTURES,'pair'),'mode')
    version = '01' if mode=='pair' else '02'
    action(mode,HERE/f'scores05_{mode}_{version}.jsonl')
