"""Read only the 30 sealed S6 aggregate CSVs after a separate technical START."""
import csv
import math
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent
TEMP=HERE.parents[4]/'data/run/strategy40/S6/S605_sample_matrix_02'
PINS={'totals02.jsonl':('1056c3dafc77e1d16ecd6d78f8c8d293a5b053ff',
                        'e19fbef614293c5dfc3d8cfd1fde2827ba6177fc15a150cb531d7c41b8d401e5'),
      'CHECK02.md':('2983e7cb747a5cc516a803bcdd1eb81d89fc784a',
                    '9a23d786f7091260e06b6bbd4a4c4e5a66ed3f5680bb922dd7aadcf86b4d8be4'),
      'UNITS.md':('2983e7cb747a5cc516a803bcdd1eb81d89fc784a',
                  'c8e9a654024169e76a862b627cd69559219ce69a9448475b9d7b5d9dada8aee1')}
BOOKS='C P S V causes composition days drawdown duration effects execution gaps hours loss_counts loss_pairs masks matched omissions orientation pairs quantiles scores sensitivity signals state support ticker_quarter ticker_year time trades'.split()
PAIRS=[('A','AJ'),('A','AF'),('B','BF'),('C','CF'),('C','CG'),('C','CS'),('CG','CF')]
ORDER=[(a,b,p) for a,b in PAIRS for p in ('R1','R2')]


def require(condition,text):
    if not condition:
        raise ValueError(text)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def read(path):
    require(path==path.resolve() and path.is_file() and path.stat().st_nlink==1,'input path '+path.name)
    return path.read_bytes()


def pins():
    result={}
    for name,(rev,sha) in PINS.items():
        raw=subprocess.check_output(['git','show',rev+':docs/otchety/strategy40/S6/study05/'+name],cwd=HERE)
        require(digest(raw)==sha,'changed '+name)
        if name=='totals02.jsonl':
            rows=list(map(json.loads,raw.splitlines()))
            end=rows[-1]
            sealed,=[r for r in rows if r['event']=='SEALED']
            require(rows[0]['event']=='START' and rows[0]['calls']==end['calls']==0 and
                    end['event']=='PASS' and sealed==rows[-2] and sealed['label']=='matrix_01','scope')
            result=sealed['files']
    require(sorted(result)==BOOKS and len(BOOKS)==30,'file names')
    return result


def decode(raw,meta):
    require(len(raw)==meta['bytes'] and digest(raw)==meta['sha'],'changed CSV')
    rows=csv.DictReader(io.StringIO(raw.decode()))
    columns=rows.fieldnames
    require(columns and len(set(columns))==len(columns),'duplicate or empty header')
    data=list(rows)
    require(len(data)==meta['rows'] and all(None not in q and None not in q.values() for q in data),'row shape')
    return data


def keys(tables):
    matched=tables['matched']
    sens=[r for r in tables['sensitivity'] if r['skip']=='all']
    orient=tables['orientation']
    require((len(matched),len(sens),len(orient))==(14,14,448),'contrast sizes')
    for j,key in enumerate(ORDER):
        a,b,p=key
        r=matched[j]
        require((r['a'],r['part'])==(a,p) and 'control' not in r,'matched order')
        require(r['b']=='' or math.isfinite(float(r['b'])),'body contribution')
        require(all((v['a'],v['b'],v['part'])==key for v in [sens[j],*orient[32*j:32*j+32]]),
                'misordered control '+repr(key))
        r['control']=b


def run(label,callback,modules):
    log=HERE/(label+'.jsonl')
    source=lambda:{m:digest(read(HERE/m)) for m in ['sample.py',*modules]}
    first=source()
    with log.open('x') as out:
        def emit(event,**fields):
            row=dict(utc=datetime.now(timezone.utc).isoformat(),calls=0,event=event,**fields)
            out.write(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
            out.flush()
            os.fsync(out.fileno())
        emit('START',code=first,bindings=PINS,fixture=TEMP.name)
        try:
            files=pins()
            raw={k:read(TEMP/(k+'.csv')) for k in files}
            require(all(len(v)==files[k]['bytes'] and digest(v)==files[k]['sha'] for k,v in raw.items()),
                    'input signature')
            t={k:decode(v,files[k]) for k,v in raw.items()}
            emit('SEALED',files=files,rows=sum(map(len,t.values())))
            keys(t)
            result=callback(t)
            require(first==source() and files==pins(),'binding changed')
        except BaseException as exc:
            emit('ERROR',reason=repr(exc)[:500])
            raise
        emit('SUCCESS',result=result)
    print(label,digest(read(log)))


def schema(t):
    for k,v in t.items():
        print(k,len(v),' '.join(v[0]))
    for k in ('matched','sensitivity','orientation','pairs','support','composition','signals','state',
              'masks','omissions','effects','time','execution','gaps','C','V'):
        print(k,' '.join(t[k][0].values()))
    return dict(columns={k:list(v[0]) for k,v in t.items()},order=ORDER)


if __name__=='__main__':
    run('schema01',schema,[])
