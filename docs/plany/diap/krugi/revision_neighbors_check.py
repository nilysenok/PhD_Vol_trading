"""Cross-check only the independent neighbor manifests against the sealed R projection."""
from pathlib import Path
import math
import os
import re
from revision_stats_author import verified, unique, digest, publish
import json

ROOT = Path(__file__).resolve().parents[4]
D = 'docs/plany/diap'
CARD = D+'/kartochki/REVISION_NEIGHBORS.md'
LOCK = 'e2535be4294de5a1b1c35443fec9c406b041217a5eb5da70d3ae227662a4dfbb'
OUT = D+'/state/revision_neighbors_check_01'
BASE = D+'/state/revision_pareto_author_01/pareto.json'
SHA = '87945bc730d0af7b069766fc3915146242e0fcba6d562319fbb308adf5bdd589'
LIFE = {117:'962cdd73a3696dc840835cc54e5aeae3528cff11bf16215f25c982499c5bc776',
        118:'9bd4d4a2fc6c00bbb9fa05d978643192fd016204fb27fa99bd82afed5c721b32'}
NEIGHBORS = {117:('C117:S5-3:q-1/10','C117:S5-3:q1/10'),
             118:('C118:S5-1:offset-1','C118:S5-1:offset1')}
FIELDS = 'sharpe_ew dohodnost_pct prosadka_pct dolya_pribylnyh_dnej_pct'.split()
GOAL = [1.28,1.8,-1.9,57.8]


def check(ok):
    if not ok:
        raise ValueError('inconsistent protected projection')


def number(v):
    check(type(v) in (float,int) and math.isfinite(v))
    return float(v)


def decode(payload):
    return json.loads(payload.decode('utf-8'),object_pairs_hook=unique)


def read_pair(fetch, n):
    location = f'data/run/diap_c{n}_pair_independent_01/'
    starts, final, names = {}, {}, set()
    lines = fetch(location+'lifecycle.jsonl',LIFE[n]).splitlines()
    for raw in lines:
        item = decode(raw)
        action = item['status']
        if 'attempt_id' not in item:
            check(action in ('RUN_START','RUN_SUCCESS','SOURCE_SNAPSHOTS'))
            continue
        uid = item['attempt_id']
        check(isinstance(uid,str) and re.fullmatch('[a-zA-Z0-9_-]+',uid))
        check(item['strategy']=='S5' and item['name'] in NEIGHBORS[n])
        if action=='START':
            check(uid not in starts and item['name'] not in names)
            starts[uid] = item
            names.add(item['name'])
        else:
            check(action=='SUCCESS' and uid in starts and uid not in final)
            final[uid] = item
    check(names==set(NEIGHBORS[n]) and starts.keys()==final.keys())
    check(len({(v['run_id'],v['provenance_sha256']) for v in starts.values()})==1)
    results = {}
    for uid, start in starts.items():
        end = final[uid]
        key = start['name']
        path = f'id_{key.encode().hex()}_{uid}/manifest.json'
        check(end['manifest']==path)
        m = decode(fetch(location+path,end['manifest_sha256']))
        for field in ('name','attempt_id','strategy','run_id','provenance_sha256'):
            check(isinstance(start[field],str) and start[field] and start[field]==end[field]==m[field])
        check(set(m['views'])=={'primary'})
        x = m['views']['primary']['metrics']
        results[key] = [[number(x[f]) for f in FIELDS],number(x['R1']),number(x['R2'])]
    return results


def compare(source, rows):
    prior = source['rows']
    check(set(rows)==set(NEIGHBORS[117]+NEIGHBORS[118]))
    vectors = {}
    for key, record in prior.items():
        if re.fullmatch('C[0-9]{3}:S5-[123]',key):
            rnd = int(key[1:4])
            if 104<=rnd<=128 and rnd!=109 and number(record[3][0]['ekspoziciya_pct'])>0:
                vectors[key] = list(map(number,record[0]))
    for key,(y, r1, r2) in rows.items():
        before = prior[key]
        check(len(before[3])==2 and len(y)==4 and len(before[0])==4)
        for v,w in zip(y+[r1,r2],before[0]+before[3]):
            check(abs(number(v)-number(w))<=2e-12)
        vectors[key] = before[0]
    check(len(vectors)==source['sets']['full/S5/neighbors/128'][0])
    vectors['GOAL'] = GOAL
    updated = dict(vectors)
    updated.update({k:v[0] for k,v in rows.items()})
    differences = []
    for key in rows:
        for other in vectors.keys()-{key}:
            for i in range(4):
                signs = []
                for frame in (vectors,updated):
                    v,w = frame[key][i],frame[other][i]
                    signs.append((v>w)-(v<w))
                if signs[0]!=signs[1]:
                    differences.append([key,other,i,*signs])
    return dict(rows=rows,differences=sorted(differences))


def run(root):
    folder = root/OUT
    check(not any(f.is_symlink() for f in folder.parents))
    folder.mkdir(exist_ok=False)
    hashes = {}
    def fetch(path,sha):
        check(path not in hashes)
        raw = verified(root,path,sha)
        hashes[path] = sha
        return raw
    with (folder/'journal.jsonl').open('x') as stream:
        publish(stream,dict(status='START',code=digest(Path(__file__).read_bytes()),contract=LOCK))
        try:
            verified(root,CARD,LOCK)
            source = decode(fetch(BASE,SHA))
            records = {**read_pair(fetch,117),**read_pair(fetch,118)}
            projection = compare(source,records)
            target = folder/'result.json'
            with target.open('x') as out:
                publish(out,projection)
            publish(stream,dict(status='SUCCESS',inputs=hashes,sha256=digest(target.read_bytes())))
        except BaseException as e:
            publish(stream,dict(status='ERROR',inputs=hashes,error=type(e).__name__))
            raise


if __name__=='__main__':
    run(ROOT)
