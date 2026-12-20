"""Static service for one future synthetic review. Never enter any other directory."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
from .ledger import ALL
from .structure import SCHEMA,HEADERS,headers,axes,decode_all

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[4]
DOCS=ROOT.parents[1]/'S6/study07'
INVENTORY=PROJECT/'data/run/strategy40/S6/S607_sample_matrix_01'
TOTAL='61dbce43baf6228a4a9df32cf801c6175c55b744fc93b28e4e4d165b28b39d32'
PINS={'UNITS.md':('9385323f1',SCHEMA),'HEADERS.md':('2dbc598e4',HEADERS),
      'totals01.jsonl':('2e9a840e1',TOTAL)}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def exact(path,sha):
    assert path.is_file() and path.resolve(strict=True)==path
    raw=path.read_bytes()
    assert digest(raw)==sha
    return raw


def proof(name):
    rev,sha=PINS[name]
    path=DOCS/name
    raw=exact(path,sha)
    assert raw==subprocess.check_output(['git','show',rev+':'+str(path.relative_to(PROJECT))])
    return raw


def unique(pairs):
    out=dict(pairs)
    assert len(out)==len(pairs)
    return out


def invalid(key):
    raise ValueError(key)


def manifest(raw):
    data=[json.loads(line,object_pairs_hook=unique,parse_constant=invalid) for line in raw.splitlines()]
    steps=['SUBSET','BOUND',*(['BEGIN','DONE']*25),'CONFIRMED','AUDIT']
    assert [r['event'] for r in data]==['START',*(steps*3),'SEALED','PASS']
    start,end=data[0],data[-1]
    assert start['role']=='author' and start['calls']==end['calls']==0
    assert (end['parquet'],end['csv'])==(10048742,13366016)
    for i,tag in enumerate(['cash_01','oracle_01','matrix_01']):
        subset=data[1+len(steps)*i]
        confirmed=data[1+len(steps)*i+steps.index('CONFIRMED')]
        assert subset['label']==confirmed['label']==data[len(steps)*(i+1)]['label']==tag
        assert confirmed['files']==51
    mark=data[-2]
    assert mark['label']=='matrix_01' and set(mark['files'])==ALL
    for name,q in mark['files'].items():
        assert set(q)=={'sha','bytes','rows'} and re.fullmatch('[a-f0-9]{64}',q['sha'])
        assert type(q['bytes']) is int and q['bytes']>0 and type(q['rows']) is int and q['rows']>=0
    assert sum(q['rows'] for q in mark['files'].values())==66366
    return mark['files']


def layout():
    columns=headers(proof('HEADERS.md'))
    return columns,axes(proof('UNITS.md'),columns)


def load():
    fields,keys=layout()
    meta=manifest(proof('totals01.jsonl'))
    blobs={k:exact(INVENTORY/(k+'.csv'),row['sha']) for k,row in meta.items()}
    assert sum(map(len,blobs.values()))<=13366016
    values=decode_all(blobs,meta,fields,keys)
    assert manifest(proof('totals01.jsonl'))==meta and layout()==(fields,keys)
    return values,meta
