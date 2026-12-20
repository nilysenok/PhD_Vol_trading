"""Approval-locked loader, invoked only from a new receipt with a separately fixed grant."""
import json
import re

from .authorized import checked_json,pin_files,inspect_data,chain
from .invariants import require,same_keys
from .matrix import HERE,S6,GRANT,digest,versioned
from .matrix02 import LABELS
from .matrix04 import inputs as prior
from .public_checks import verify_count
from .record import receipt
from .universe import TABLES

PROGRAM=('authorized.py','review_input.py','public_checks.py','PUBLIC.md',
         'test_authorized_s606.py','test_public_peer_s606.py','test_review_input_s606.py')
SUPPLEMENT={
    'hours':'p field key gn gi b dv u fee net n dates active active_dates wins positive negative zero plus minus',
    'trades':'p field key net gross fee xs k n turn omitted unclosed',
    'quantiles':'p field key measure n available mean q10 median q90',
}


def columns(document):
    rows={}
    for line in document.decode().splitlines():
        found=re.fullmatch(r'\* ([a-zA-Z_]+) — (`[^`]+`|∅)',line)
        if found:
            name,text=found.groups()
            require(name not in rows,'ambiguous table',name)
            require((text=='∅')==(name in SUPPLEMENT),'synthetic missing header',name)
            value=SUPPLEMENT[name] if text=='∅' else text.strip('`')
            rows[name]=tuple(value.split(' '))
    same_keys(rows,TABLES,'signed schema')
    for key,fields in rows.items():
        require(len(fields)==len(set(fields)) and set(TABLES[key].split())<=set(fields),
                'columns',key)
    return rows


def journal(raw,expected):
    a,b=checked_json(raw,expected)
    require(a['event']=='START' and b['event']=='SUCCESS' and
            a['calls']==b['calls']==0 and a['limit']==24*1024**2,'summary receipt')
    require(all(re.fullmatch('[a-f0-9]{64}',a[k]) for k in ('plan','pair')),'trail')
    files=b['files']
    same_keys(files,TABLES,'signed summary')
    for k,item in files.items():
        require(set(item)=={'rows','sha'} and type(item['rows']) is int and
                item['rows']>=0 and re.fullmatch('[a-f0-9]{64}',item['sha']),k,'binding')
    return files


def fingerprints(grant,files):
    old=prior()
    chain(versioned(HERE/'matrix04.jsonl','f8a13f0c8'),old,grant.test)
    docs = {name:versioned(S6/name,version) for name,(version,pin) in GRANT.items()
            if name.endswith('.md')}
    require(all(digest(raw)==GRANT[name][1] for name,raw in docs.items()),'study texts')
    require(digest(versioned(S6/'LABELS.md','ee692de98'))==LABELS,'statuses')
    pins={**old, 'matrix04.jsonl':grant.test,'summary01.jsonl':grant.receipt,
          'S606_COUNT_01.json':grant.count}
    for path in (*PROGRAM,*files):
        require('/' not in path and path not in pins,'duplicate version',path)
        pins[path]=digest(versioned(HERE/path,'HEAD'))
    return pins,columns(docs['HEADERS.md'])


def inspect(grant,headers,read,extra):
    """The only permitted read operation for the published application."""
    source=read(S6.parent.parent/'S606_COUNT_01.json','e388d2c4b')
    require(digest(source)==grant.count,'count digest')
    proof=json.loads(source)
    verify_count(proof)
    raw=read(S6/'summary01.jsonl',grant.version)
    files=journal(raw,grant.receipt)
    data={name:read(S6/'tables'/(name+'.csv'),grant.version) for name in TABLES}
    pin_files(data,files,grant.lines)
    report=inspect_data(data,files,grant.lines,headers,proof)
    supplement=extra(data,files,grant.lines,headers)
    require(isinstance(supplement,dict) and supplement,'missing supplement')
    report['supplement']=supplement
    require(all(digest(blob)==files[name]['sha'] for name,blob in data.items()),
            'modified packet')
    return report


def run(grant,extra,sources):
    initial,headers=fingerprints(grant,sources)
    def work():
        result=inspect(grant,headers,versioned,extra)
        require(fingerprints(grant,sources)==(initial,headers),'changed code')
        return result
    scope=dict(version=grant.version,files=39,rows=grant.lines,trial='01',source='published')
    return receipt(HERE/'result01.jsonl',initial,scope,work)
