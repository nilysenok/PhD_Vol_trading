"""Static science and scale check. No market data or signed trading archives."""
import csv
import hashlib
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist

HERE=Path(__file__).resolve().parent
SOURCES=HERE.parents[1]/'science'
WEALTH=10_000_000
SPAN=2471/365.25
TARGET=WEALTH*.044*SPAN
AVERAGE=429_000
FIELDS='title authors year url evidence locator market period mechanism formula features entry exit risk result limits moex hypothesis novelty'.split()


def sources():
    inputs={r['id']:r for r in csv.DictReader((SOURCES/'sources/paper_inputs.csv').open())}
    selected={}
    for r in csv.DictReader((SOURCES/'registry.csv').open()):
        key=r['id']
        if not key.startswith('S2-') or r['status']!='included':
            continue
        assert r['file'] in ('S2/10/papers.jsonl','S2/10/reserve.jsonl')
        card=json.loads((SOURCES/r['file']).read_text().splitlines()[int(r['line'])-1])
        sha=hashlib.sha256(json.dumps(card,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        assert sha==r['sha256']==inputs[key]['source_sha256']
        assert all(str(card[k]).strip() for k in FIELDS)
        assert card['url']==r['source'] and card['evidence']==r['scope']=='partial'
        assert key not in selected
        selected[key]=card['url']
    assert len(selected)==len(set(selected.values()))==40
    return selected


def scale():
    return {n:dict(yearly=n/SPAN,rubles=TARGET/n,bp=TARGET*10000/(AVERAGE*n))
            for n in (54,204,739,918,1100,2469)}


def power(m):
    # Sensitivity only, not a probability of passing the complete strategy protocol.
    z=NormalDist()
    c=z.inv_cdf(1-.05/m)+z.inv_cdf(.8)
    repeats=20000*ceil(m/10)
    return dict(first=m/20001,min_B=20*m,extra_B=repeats,
                tails=repeats//(20*m)-1,
                standard_effect={n:c/sqrt(n) for n in (12,20,24,36,757)})


def report():
    return dict(papers=sources(),goal=TARGET,per_fill=scale(),
                fills={bp:ceil(TARGET*10000/(AVERAGE*bp)) for bp in (20,50,80,100)},
                power={m:power(m) for m in (3,1083,1203,1263,1423,1643,2083)})


if __name__=='__main__':
    print(json.dumps(report(),ensure_ascii=False,indent=2,sort_keys=True))
