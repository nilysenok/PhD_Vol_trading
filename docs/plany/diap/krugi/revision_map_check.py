"""Independent D-212 provenance map. No strategy calls or performance reads."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

from revision_map_check_fields import LOG_NAME, check, log_entry, parse, registry, Rejected

ROOT = Path(__file__).resolve().parents[4]
D = Path('docs/plany/diap')
OUT = D/'state/revision_map_check_01'
CONTRACT = '742aa07c86c1784ae7b82ea34860f94deaf7e3106f88f5bab1de2bf0ef5cb6f9'
REG = '855b464be0a7b043ef1cf9acc30aee61c16602b681806c2769d8a510fbf26dea'
EXPECTED = {'S5':(1034,213),'S6':(888,203)}
ROUND = dict(zip([*range(100,108),109,110,*range(112,122)],
    ('VOLUME FLOW HOLD ENTRY EXIT CONTINUE MIX RETURN UNKNOWN FIRST CONFIRM TRANSFER VOTE POST SPEED '
     'ORDER SIDES EVENING LARGE SIZE').split()))
VARIANTS = {124:['EARLY','REPLACE','PRENIGHT'],125:['ABSORB','GAP_RECLAIM','OPENFLOW'],
            126:['TWO_CLOSE','DOWN_RECLAIM','GROUP_BOUNCE'],128:['LOSS','PAIR','WAIT']}
FAILED = {124:['','','Б','МБ','МБ','ГМБ'],125:['ШГБ']*3+['ШГМБ']*3,
          126:['Б','','','МПБ','МБ','МБ'],128:['','','МБ']}
INDICES = [D/f'state/revision_index_{role}_02/index.json' for role in ('author','check')]


def centres(text):
    result = {}
    def add(k,s,j,label,failed,economic):
        name = f'C{k}:S{s}-{j}'
        check(name not in result and re.fullmatch('Ш?Г?М?П?Б?',failed),'centre')
        later = {'C117:S5-3':'CORRELATION','C118:S5-1':'NEIGHBOUR'}.get(name)
        if not later:
            later = 'BLOCKED' if failed or economic!='UNKNOWN' else 'UNKNOWN'
        result[name] = {'source':'retro_centres.md' if k in ROUND else f'c{k}_report.md',
            'class':label,'scope':'ROUND' if k in ROUND else 'VARIANT','failed':failed,'economic':economic,
            'later':later,'technical':'REJECTED' if k==109 else 'UNKNOWN'}
    chapters = re.split(r'(?m)^## C([0-9]+)\b',text)
    check(list(map(int,chapters[1::2]))==list(ROUND),'chapters')
    for num,body in zip(chapters[1::2],chapters[2::2]):
        k = int(num)
        lines = body.splitlines()
        h = next((i for i,line in enumerate(lines) if line.startswith('Центр') and 'Отказ' in line),None)
        check(h is not None,'gate_header')
        for line in lines[h+1:h+7]:
            row = line.split()
            check(len(row)==7 and re.fullmatch('S[56]-[123]',row[0]),'gate_row')
            add(k,row[0][1],row[0][3],ROUND[k],'' if row[-1]=='+' else row[-1],'UNKNOWN')
    check(len(result)==120,'retro_count')
    for k,names in VARIANTS.items():
        for i,failed in enumerate(FAILED[k]):
            if k==128:
                s,j = [(5,1),(5,2),(6,1)][i]
                label = names[i]
            else:
                s,j = 5+i//3,1+i%3
                label = names[j-1]
            limited = ((k==124 and j==1) or (k==125 and (s,j)!=(5,2)) or
                       (k==128 and (s,j)!=(5,1)))
            add(k,s,j,label,failed,'INCONCLUSIVE' if limited else 'FAIL')
    check(len(result)==141,'all_centres')
    return result


def gaps(rows,logs,items):
    registered = {r['krug'] for r in rows.values()}
    observed = {r['round'] for r in logs.values() if any(tag=='ROW' for _,_,tag in r['ranges'])}
    result = {}
    for k in range(1,130):
        count = sum(key.startswith(f'C{k}:') for key in items)
        status = ('LISTED' if count else 'STRUCTURAL' if k in (108,111)
                  else 'INDEX_ONLY' if k in registered|observed else 'UNKNOWN')
        result[f'C{k}'] = dict(registry=k in registered,logs=k in observed,centres=count,
                               control='REPORTED' if k in VARIANTS else 'UNKNOWN',status=status)
    return result


def digest(b):
    return sha256(b).hexdigest()


def read(root,path,expected):
    location = root/path
    check(root in location.parents and location.resolve()==location and location.is_file(),'path')
    raw = location.read_bytes()
    check(digest(raw)==expected,'sha')
    return raw


def plan(card):
    pins = re.findall(r'(?m)^([a-f0-9]{64})$',card)
    sources = re.findall(r'(?m)^([a-f0-9]{64}) ([a-z0-9_]+\.(?:py|md))$',card,re.I)
    check(len(pins)==2 and len(sources)==11,'card')
    return dict(zip(INDICES,pins)),{n:s for s,n in sources}


def canonical(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(',',':'))


def collect(root,pins,sources,reg_digest,counts):
    versions = [parse(read(root,p,sig).decode('utf-8')) for p,sig in pins.items()]
    check(len(versions)==2 and canonical(versions[0])==canonical(versions[1]),'index_disagreement')
    index = versions[0]
    refs = dict(sources)
    for name,value in sources.items():
        directory = Path('scripts/diap') if name.endswith('.py') else D/'krugi'
        data = read(root,directory/name,value)
        if name=='retro_centres.md':
            items = centres(data.decode('utf-8'))
    reg = registry(read(root,D/'cel/reestr.csv',reg_digest),index,counts)
    refs['reestr.csv'] = reg_digest
    logs = {}
    for name,ref in sorted(index['csv'].items()):
        check(LOG_NAME.fullmatch(name),'filename')
        payload = None
        if ref is not None:
            payload = read(root,D/'cel'/name,ref[0])
            refs[name] = ref[0]
        logs[name] = log_entry(name,index,payload,ROUND.keys()|VARIANTS.keys())
    return dict(registry=reg,logs=logs,centres=items,gaps=gaps(reg,logs,items),refs=refs)


def emit(f,status,**data):
    print(canonical(dict(utc=datetime.now(timezone.utc).isoformat(),status=status,**data)),file=f,flush=True)
    os.fsync(f.fileno())


def run(root,contract=CONTRACT,reg_digest=REG,counts=EXPECTED):
    destination = root/OUT
    check(destination.resolve()==destination,'output_path')
    destination.mkdir()
    with (destination/'journal.jsonl').open('x') as out:
        emit(out,'START')
        step = 'contract'
        try:
            own = {p.name:digest(p.read_bytes()) for p in (Path(__file__),Path(__file__).with_name('revision_map_check_fields.py'))}
            card = read(root,D/'kartochki/REVISION_MAP.md',contract)
            pins,sources = plan(card.decode('utf-8'))
            step = 'collect'
            result = collect(root,pins,sources,reg_digest,counts)
            step = 'publish'
            payload = (canonical(result)+'\n').encode()
            with (destination/'map.json').open('xb') as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            emit(out,'SUCCESS',sha256=digest(payload),code=own,card=contract,indices=list(pins.values()))
            return True
        except BaseException as e:
            emit(out,'ERROR',phase=step,why=str(e) if isinstance(e,Rejected) else 'input_or_io')
            return False


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--independent',action='store_true',required=True)
    args.parse_args()
    sys.exit(0 if run(ROOT) else 1)
