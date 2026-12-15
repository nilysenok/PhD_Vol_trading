"""Post-prepare integrity only: no labels, losses, or historical input reads."""
from pathlib import Path
from collections import defaultdict
import csv,gzip,hashlib,json,math,struct

HERE=Path(__file__).resolve().parent
OUT=HERE/'out'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    with gzip.open(path,'rt',newline='') as f:return list(csv.DictReader(f))


def main():
    with gzip.open(OUT/'FORECAST_SEAL.json.gz','rt') as f:seal=json.load(f)
    assert len(seal)==4 and all(digest(OUT/name)==value for name,value in seal.items())
    with gzip.open(OUT/'PREPARATION.json.gz','rt') as f:prep=json.load(f)
    assert prep['admitted'] and prep['attempts']==prep['full_openings']==prep['test2019_openings']==0
    rows=table(OUT/'forecasts.csv.gz');group=defaultdict(list);keys=set()
    for r in rows:
        assert not {'Y','tp','rv','real','today_session'}.intersection(r)
        key=tuple(r[k] for k in ('branch','block','h','ticker','s'))
        assert key not in keys;keys.add(key)
        assert r['branch'] in ('E2016','E2018') and r['h']=='22'
        assert '2015-01-01'<=r['s']<=r['branch'][1:]+'-12-31'
        a,b=float(r['B']),float(r['XP'])
        for field in ('S0','S1','SE','C0','C1','CE'):
            x=float(r[field]);assert math.isfinite(x) and x>0
            assert min(a,b)<=x<=max(a,b)
            if field.startswith('S'):
                assert x in (a,b) and r['code'+field] in ('B','XP')
                assert struct.pack('<d',x)==struct.pack('<d',float(r[r['code'+field]]))
        group[r['branch'],r['block']].append(r)
    assert len(group)==18
    frozen=table(OUT/'frozen.csv.gz');assert len(frozen)==162
    for f in frozen:
        g=group[f['branch'],f['block']]
        keylines=''.join(json.dumps([r['branch'],r['block'],22,r['ticker'],r['s']],separators=(',',':'))+'\n' for r in g)
        assert hashlib.sha256(keylines.encode()).hexdigest()==f['index_sha256']
        vector=b''.join(struct.pack('<d',float(r[f['rule']])) for r in g)
        assert hashlib.sha256(vector).hexdigest()==f['sha256'] and len(g)==int(f['rows'])
    params=table(OUT/'coefficients.csv.gz');assert len(params)==306
    assert len(prep['prefix'])==36 and all(r['rows']==17 and r['exact']==1 for r in prep['prefix'])
    assert not (OUT/'R17_EARLY_LEDGER.csv.gz').exists()
    for branch,required in (('E2016',3),('E2018',9)):
        s=[r for r in prep['support'] if r['branch']==branch]
        assert next(r for r in s if r['outer'])['minimum_dates']>=22
        assert sum(r['ready_all'] for r in s if not r['outer'])>=required
    answer=dict(status='PASS_PREPARE_ONLY',query_rows=len(rows),policy_values=6*len(rows),
                frozen_vectors=162,coefficient_rows=306,prefix_replays=36,new_losses=0,
                full_openings=0,test2019_openings=0,source_code_manifest_sha=digest(HERE/'CODE_SHA.json'),
                forecast_seal_sha=digest(OUT/'FORECAST_SEAL.json.gz'),support=prep['support'])
    path=HERE/'PREPARE_CHECK.json'
    with path.open('x') as f:json.dump(answer,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in answer.items() if k!='support'},indent=2))


if __name__=='__main__':main()
