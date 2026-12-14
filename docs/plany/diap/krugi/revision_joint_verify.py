"""Link every hypothesis back to the unrounded gate decisions."""
from pathlib import Path
import json
import hashlib

BASE = Path(__file__).resolve().parents[1]
FLAGS = dict(zip(['sharpe','years','measure','drawdown','without_best5'],'ШГМПБ'))


def verified(name):
    results = []
    for role in ['author','check']:
        root = BASE/f'state/revision_{name}_{role}_01'
        journal = list(map(json.loads,(root/'journal.jsonl').read_text().splitlines()))
        data = (root/(name+'.json')).read_bytes()
        if journal[0]['status']!='START' or journal[-1]['status']!='SUCCESS':
            raise ValueError('incomplete')
        if journal[-1]['sha256']!=hashlib.sha256(data).hexdigest():
            raise ValueError('SHA')
        results.append(json.loads(data))
    if json.dumps(results[0],sort_keys=True)!=json.dumps(results[1],sort_keys=True):
        raise ValueError('unequal projections')
    return results[0]


def check():
    p = verified('pareto')
    m = verified('map')
    centres = {k:v for k,v in p['rows'].items() if k.startswith('C') and k.count(':')==1}
    if set(centres)!=set(m['centres']) or len(centres)!=141:
        raise ValueError('centres')
    problems = []
    checked = 0
    for key,v in centres.items():
        flags,gate = v[3][3:5]
        rec = m['centres'][key]
        failed = ''.join(v for k,v in FLAGS.items() if not flags[k])
        if failed!=rec['failed']:
            problems.append([key,'primary',failed,rec['failed']])
        if gate is not None:
            checked += 1
            if gate['primary']!=flags or gate['status']!=rec['economic']:
                problems.append([key,'economic',gate['status'],rec['economic']])
    if checked!=21 or problems:
        raise ValueError((checked,problems))
    return p,m


if __name__=='__main__':
    p,m = check()
    print('MATCH',len(p['rows']),len(p['sets']),len(m['centres']))
