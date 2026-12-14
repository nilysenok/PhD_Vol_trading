"""Decompose a verified primary constraint; no optimization or market inputs."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import revision_joint_verify as verified

D = Path(__file__).resolve().parents[1]
GOALS = {'S5':(1.28,1.8,-1.9,57.8),'S6':(2.06,3.7,-4.7,61.4)}
FIELDS = ('sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct')
CONTRACT = '04940a790f5e8d2246b4010b8a72ca6013a284021d6c95b5018e9e55121c37c8'


def require(valid,key):
    if not valid:
        raise ValueError(key)


def number(x):
    require(type(x) in (float,int) and math.isfinite(x),'real')
    return float(x)


def deficits(metrics,goals):
    actual = [number(metrics[key]) for key in FIELDS]
    require(actual[2]<=0,'DD')
    gaps = [max(0.,number((goal-y)/abs(goal))) for y,goal in zip(actual,goals)]
    measure = number(metrics['mera'])
    require(measure>=0 and abs(measure-max(gaps))<=2e-12,'measure')
    return gaps


def evaluate(s,record):
    metrics,base,margin,passed = record[3][:4]
    goals = GOALS[s]
    g = deficits(metrics,goals)
    require([number(y) for y in record[0]]==[metrics[key] for key in FIELDS],'projection')
    cap = number(base['mera'])
    require(cap>=0,'negative control')
    if all(key in base for key in FIELDS):
        deficits(base,goals)
    expected = passed['measure']
    require(type(expected) is bool and type(passed['without_best5']) is bool,'flags')
    m = number(margin['measure'])
    require(abs(m-(cap-metrics['mera']))<=2e-12,'margin')
    require(all(x is expected for x in (metrics['mera']<=cap,max(g)<=cap,
                                       all(v<=cap for v in g),m>=0)), 'decision')
    active = ''.join('1' if v==max(g) and v>0 else '0' for v in g)
    over = ''.join('1' if v>cap else '0' for v in g)
    return [g,cap,active,over,[max(0.,v-cap) for v in g]]


def summarize(records):
    group = dict(n=len(records),active=[0]*4,over=[0]*4,masks={})
    for _,_,active,over,_ in records:
        for i in range(4):
            group['active'][i] += int(active[i])
            group['over'][i] += int(over[i])
        group['masks'][over] = group['masks'].get(over,0)+1
    return group


def compute(p,hypotheses):
    rows = {}
    groups = {}
    for s,count in [('S5',55),('S6',54)]:
        all_records,both = [],[]
        for key in sorted(hypotheses['centres']):
            if key[5:7]!=s or int(key[1:4])<104 or key[1:4]=='109':
                continue
            require(int(key[1:4])<=128,'period')
            record = p['rows'][key]
            if number(record[3][0]['ekspoziciya_pct'])<=0:
                continue
            details = evaluate(s,record)
            rows[key] = details
            all_records.append(details)
            flags = record[3][3]
            if not flags['measure'] and not flags['without_best5']:
                both.append(details)
        require(len(all_records)==count,'coverage '+s)
        groups[s+'/all'] = summarize(all_records)
        groups[s+'/both'] = summarize(both)
    return dict(rows=rows,groups=groups)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def input_ids():
    result = {}
    for kind in ('pareto','map'):
        for role in ('author','check'):
            path = D/f'state/revision_{kind}_{role}_01/journal.jsonl'
            end = json.loads(path.read_bytes().splitlines()[-1])
            require(end['status']=='SUCCESS','input status')
            result[kind+'/'+role] = end['sha256']
    return result


def sync(stream,buf):
    require(stream.write(buf)==len(buf),'size')
    stream.flush()
    os.fsync(stream.fileno())


def main():
    directory = D/'state/revision_measure_author_01'
    require(directory.parent.resolve()==directory.parent,'directory')
    code = sha(Path(__file__).read_bytes())
    directory.mkdir(exist_ok=False)
    with (directory/'journal.jsonl').open('xb') as f:
        def log(status,**kwargs):
            item = dict(status=status,utc=datetime.now(timezone.utc).isoformat(),
                        code=code,card=CONTRACT,**kwargs)
            sync(f,(json.dumps(item,sort_keys=True)+'\n').encode())
        log('START')
        try:
            require(sha((D/'kartochki/REVISION_MEASURE.md').read_bytes())==CONTRACT,'card SHA')
            data = verified.check()
            hashes = input_ids()
            result = compute(*data)
            payload = json.dumps(result,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            with (directory/'result.json').open('xb') as out:
                sync(out,payload)
            log('SUCCESS',sha256=sha(payload),inputs=hashes)
        except BaseException as e:
            log('INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'ERROR',reason=type(e).__name__)
            raise


if __name__=='__main__':
    main()
