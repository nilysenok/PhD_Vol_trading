"""Running family-wise sensitivity across registered development contrasts."""
import csv
import json

from k12dev import HERE, TEMP, sha
from performance import holm


def pool():
    rows = list(csv.DictReader((HERE/'RESULTS.csv').open()))
    journal = [json.loads(x) for x in (HERE/'journal.jsonl').read_text().splitlines()]
    names, probs = [], []
    for r in rows:
        proof = HERE/r['verification']
        assert r['verification_sha256'] == sha(proof)
        match = [rec for rec in journal if rec['state']=='COMPLETE'
                 and 'summary.json' in rec['output'] and rec['output']['summary.json'] in proof.read_text()]
        assert len(match) == 1
        path = TEMP/match[0]['id']/'summary.json'
        assert sha(path) == match[0]['output']['summary.json']
        report = json.loads(path.read_text())
        if report['number']==72:
            names.extend(['72v1'+k for k in 'ABC'])
            probs.extend([1.,1.,1.])
        for key,test in report['scenarios']['base']['tests'].items():
            names.append(f"{report['number']}{key}")
            probs.append(test['blocks']['21']['p'] if test['powered'] else 1.)
    return list(zip(names, probs, holm(probs)))


if __name__ == '__main__':
    for name,p,h in pool():
        print(name, f'{p:.6f}', f'{h:.6f}')
