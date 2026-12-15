"""R16-B_FAST gated exact-tree correction; primary process unchanged."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from io16 import read,digest,keys,write
from metrics import weights
from numeric import I,total
from within_tree import name_within_tree

HERE=Path(__file__).resolve().parent
ORIGINAL=('forecasts','codes','frozen','coverage','R16_EARLY_LEDGER',
          'dates','decision','verdict','manifest')
FIELDS=('within_gain','within_gain_lo','within_gain_hi')


def own_read(name):
    if name not in ORIGINAL:
        raise ValueError('outside primary output allowlist')
    p=HERE/'out'/(name+'.csv.gz')
    if p.is_symlink():
        raise ValueError('symlink')
    with gzip.open(p,'rt',newline='') as f:
        reader=csv.DictReader(f)
        cols=reader.fieldnames
        rows=list(reader)
    if not cols or len(cols)!=len(set(cols)):
        raise ValueError('bad primary CSV')
    return rows


def fix(token):
    card=HERE.parent/'R16_B_FAST.md'
    if token!=digest(card):
        raise PermissionError('R16-B separate fixed-card authorization required')
    source={name:digest(HERE/'out'/(name+'.csv.gz')) for name in ORIGINAL}
    destination=HERE/'out_fast'
    if destination.exists():raise FileExistsError('out_fast already exists')
    destination.mkdir()
    print('PROGRESS inputs_sha_verified',flush=True)
    write(destination/'R16_PRIMARY_SHA.csv.gz',[dict(file=k+'.csv.gz',sha=v) for k,v in source.items()])
    seal=json.loads((HERE/'PREDICTION_SEAL.json').read_text())
    if any(source[k]!=v for k,v in seal.items()):
        raise ValueError('primary prediction seal mismatch')
    fs,cs=own_read('forecasts'),own_read('codes')
    if keys(fs)!=keys(cs):
        raise ValueError('primary key order mismatch')
    labels,_=read('labels',('branch','block','h','ticker','date','tp','y','status','num','den'))
    if set(keys(fs))!=set(keys(labels)):
        raise ValueError('label key mismatch')
    from io16 import path_for,EXPECTED
    if digest(path_for('labels'))!=EXPECTED['labels']:
        raise ValueError('label SHA mismatch')
    lookup={tuple(r[k] for k in ('branch','block','h','ticker','date')):r for r in labels}
    groups=defaultdict(list)
    for r in fs:
        k=tuple(r[k] for k in ('branch','block','h','ticker','date'))
        lab=lookup[k]
        if r['block']!=r['branch'][1:]:
            continue
        row=dict(r,**{x:lab[x] for x in ('tp','y','status','num','den')})
        if row['status']=='ok':
            row['y']=float(row['y'])
            for menu in ('M1','M2','CI'):
                for method in ('W','L','R','A','H'):
                    field='R16_'+menu+'_'+method
                    row[field]=float(row[field])
        groups[r['branch'],r['block']].append(row)
    primary=own_read('R16_EARLY_LEDGER')
    corrected=[dict(r) for r in primary]
    cache={}
    contributions=[]
    for r,new in zip(primary,corrected):
        if r['kind']!='name':
            continue
        menu,contrast=r['rule'].split('_',1)
        method=contrast.split('/')[0]
        k=(r['branch'],r['block'],menu,method)
        if k not in cache:
            good=weights(groups[r['branch'],r['block']])
            print('PROGRESS group_start',len(cache)+1,'/24',','.join(k),'rows',len(good or []),flush=True)
            cache[k]=name_within_tree(good,'R16_'+menu+'_W','R16_'+menu+'_'+method) if good else None
            print('PROGRESS group_done',len(cache),'/24',flush=True)
        value=cache[k]
        base={x:r[x] for x in ('branch','block','h','kind','rule','ticker')}
        record=dict(base,old_within_gain=r.get('within_gain',''),old_lo=r.get('within_gain_lo',''),
                    old_hi=r.get('within_gain_hi',''),attempts=0,full_openings=0,
                    test2019_openings=0,source='R16-B')
        if value is not None:
            v=value[r['ticker']]
            new.update(within_gain=v.export(),within_gain_lo=str(v.lo),within_gain_hi=str(v.hi))
        else:
            new.update({x:'' for x in FIELDS})
            record['reason']='unavailable'
        record.update({x:new[x] for x in FIELDS})
        contributions.append(record)
    if len(contributions)!=408 or len(primary)!=1182:
        raise ValueError('R16-B fixed scope mismatch')
    for a,b in zip(primary,corrected):
        permitted=FIELDS if a['kind']=='name' else ()
        if {k:v for k,v in a.items() if k not in permitted}!={k:v for k,v in b.items() if k not in permitted}:
            raise ValueError('unregistered field changed')
    sums=defaultdict(list)
    for r in corrected:
        if r['kind']=='name' and r['within_gain']:
            sums[r['branch'],r['block'],r['rule']].append(I(Decimal(r['within_gain_lo']),Decimal(r['within_gain_hi'])))
    identities=0
    for r in primary:
        k=r['branch'],r['block'],r['rule']
        if r['kind']=='contrast' and k in sums:
            a=total(sums[k])
            b=I(Decimal(r['within_gain_lo']),Decimal(r['within_gain_hi']))
            if a.hi<b.lo or b.hi<a.lo:
                raise ArithmeticError('sum of corrected names differs from total')
            identities+=1
    if identities!=24:
        raise ValueError('expected24 external identities')
    out=destination
    write(out/'R16_NAME_WITHIN_FIX.csv.gz',contributions)
    write(out/'R16_EARLY_LEDGER_R1.csv.gz',corrected)
    if source!={name:digest(HERE/'out'/(name+'.csv.gz')) for name in ORIGINAL}:
        raise ValueError('primary output modified')
    files=[dict(file=name+'.csv.gz',sha=sha,role='primary_immutable') for name,sha in source.items()]
    for name in ('R16_NAME_WITHIN_FIX','R16_EARLY_LEDGER_R1'):
        files.append(dict(file=name+'.csv.gz',sha=digest(out/(name+'.csv.gz')),role='R16-B'))
    for p in (card,HERE/'fix_tree_run.py',HERE/'within_tree.py',HERE/'rational_sum.py',HERE/'test_tree.py',HERE/'test_rational_sum.py'):
        files.append(dict(file=p.name,sha=digest(p),role='specification_or_code'))
    write(out/'R16_B_MANIFEST.csv.gz',files)
    log=dict(card_sha256=digest(card),corrected_rows=408,identities=identities,
             attempts=0,main_attempts=sum(int(r['attempts']) for r in corrected),
             ledger_rows=len(corrected),full_openings=0,test2019_openings=0,
             unchanged_primary_files=len(source),
             legacy_path_fix='Before first history run: direct SOURCE/path changed to path_for after temporary explicit eighth-file allowlist; no historical path failure or formula change.')
    with gzip.open(destination/'R16_B_PROTOCOL.json.gz','xb') as f:f.write(json.dumps(log,indent=2).encode())
    print('PASS R16-B_FAST',len(contributions),identities,log['main_attempts'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--approved-r16b-fast',required=True)
    fix(p.parse_args().approved_r16b_fast)
