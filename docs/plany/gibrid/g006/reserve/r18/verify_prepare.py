"""Own prepare integrity only; no source rows, targets or losses are read."""
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as Q
import hashlib,json,gzip,math,struct
from artifacts import read,sha,decode_predictions,decode_fit
from constants import NAMES,RULES,ESTIMATES,ENDS
from status import preliminary

HERE=Path(__file__).resolve().parent
OUT=HERE/'out'


def main():
    code=json.loads((HERE/'CODE_SHA.json').read_text())
    for name,value in code['files'].items():assert sha(HERE/name)==value,name
    with gzip.open(OUT/'FORECAST_SEAL.json.gz','rt') as f:seal=json.load(f)
    assert len(seal)==4 and all(sha(OUT/name)==value for name,value in seal.items())
    with gzip.open(OUT/'PREPARATION.json.gz','rt') as f:prep=json.load(f)
    passed,branches=preliminary(prep['support'])
    assert passed and prep['admitted'] and branches==prep['branches']
    assert prep['attempts']==prep['full_openings']==prep['test2019_openings']==0
    rows=decode_predictions(read(OUT/'forecasts.csv.gz'));groups=defaultdict(list);keys=set()
    for r in rows:
        assert not {'Y','tp','rv','jump','real','today_session'}.intersection(r)
        key=tuple(r[k] for k in ('branch','block','h','ticker','s'))
        assert key not in keys;keys.add(key)
        assert r['ticker'] in NAMES and r['h']==22 and '2015-01-01'<=r['s']<=ENDS[r['branch']]
        if r['ready_T']:assert r['block'][:4]+'-01-01'<=r['d']<r['s'] and r['z'] is not None
        else:assert r['d']=='' and r['z'] is None and r['zhat'] is None
        assert r['active']==bool(r['ready_meta'] and r['ready_T'] and r['var_z_positive'])
        assert r['identity_checked']==r['active']
        if r['_eta'] is not None:
            assert r['_eta']==Q(r['z'])-r['_zhat'] and r['eta_zero']==(r['_eta']==0)
            assert r['next_equal']==(r['z']==r['z_next'])
        B,XP=r['B'],r['XP']
        for k in ESTIMATES:
            m=r['mu_'+k];assert math.isfinite(m) and m>=0
            s,c=r['S_'+k],r['C_'+k]
            assert math.isfinite(s) and s>0 and min(B,XP)<=c<=max(B,XP)
            assert struct.pack('<d',s)==struct.pack('<d',r[r['codeS_'+k]])
            if not r['ready_meta']:assert m==B and s==c==B
        groups[r['branch'],r['block']].append(r)
    assert len(groups)==18
    frozen=read(OUT/'frozen.csv.gz');assert len(frozen)==216
    for f in frozen:
        part=groups[f['branch'],f['block']]
        stream=''.join(json.dumps([r['branch'],r['block'],22,r['ticker'],r['s']],separators=(',',':'))+'\n' for r in part)
        assert hashlib.sha256(stream.encode()).hexdigest()==f['index_sha256']
        values=b''.join(struct.pack('<d',r[f['rule']]) for r in part)
        assert hashlib.sha256(values).hexdigest()==f['sha256'] and len(part)==int(f['rows'])
    params=read(OUT/'coefficients.csv.gz');assert len(params)==306
    assert len({tuple(r[k] for k in ('branch','block','h','ticker')) for r in params})==306
    for row in params:
        f=decode_fit(row)
        assert f.ready==(f.dates>=22)
        if not f.ready:assert f.varz is None and row['Varz_status']=='NA'
        else:assert f.varz>=0 and len(f.betaJ)==4 and len(f.gamma)==3
    assert len(prep['prefix'])==36 and all(r['rows']==17 and r['exact']==1 for r in prep['prefix'])
    assert prep['replay']['status']=='PASS' and prep['replay']['rows']==len(rows)
    assert not (OUT/'R18_EARLY_LEDGER.csv.gz').exists()
    answer=dict(status='PASS_SOURCE_PREPARE_ONLY',query_rows=len(rows),policy_values=8*len(rows),
                internal_means=4*len(rows),frozen_vectors=216,coefficient_rows=306,
                physical_prefix_replays=36,R17_replay_rows=prep['replay']['rows'],
                new_losses=0,loss_attempts=0,full_openings=0,test2019_openings=0,
                forecast_seal_sha256=sha(OUT/'FORECAST_SEAL.json.gz'),branches=branches,support=prep['support'])
    with (HERE/'PREPARE_CHECK.json').open('x') as f:json.dump(answer,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in answer.items() if k!='support'},indent=2))


if __name__=='__main__':main()
