"""Reconstruct the synthetic S5 positions independently from the reference and the weights."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from audit_c131 import HERE, demand, read, lines, unique

ROOT = HERE.parents[2]/'data/run/strategy40/S5/integrated05_02'
SRC = HERE/'S5/candidate'
WAVE = '186631f10f5a9c3423ea017e069001c795cd9da2b734f314577564414f249eb6'
PROBE = '799cb88f05f75349f302a3f949c5bc426e8eeacf045111696a70200f880d6ceb'
DIAG = '6c475fcf027827ffd41f5d4a3ff45471a2ed1ae834696699e9626c9855ad540f'
PLACED = 'bd17c25b12b951015db8cc52a07fc3649b9852d16f7004cbea67bd703f8070d9'
DAY = 'AI AD A BP B CM CQ C'.split()
PLAN = ['REF118']+[str(lag)+'_'+arm for lag in (2,3) for arm in
                  ['E_REF',*DAY,*['E_'+k for k in DAY]]]


def sha(buf):
    return sha256(buf).hexdigest()


def rebuild(reference, frame, proof=None):
    """The compact file contains row numbers and weights only."""
    total = len(frame)
    weights = frame['position'].to_numpy()
    demand(total==len(reference) and weights.dtype==np.dtype(float),'shape')
    demand(np.isin(weights,[0.,2000/2001]).all(),'weight')
    vector = pd.DataFrame({'row':np.arange(total,dtype='int32'),'position':weights})
    saved = vector.to_parquet(index=False)
    decoded = pq.ParquetFile(BytesIO(saved)).read().to_pandas()
    demand(np.array_equal(decoded['row'].values,np.arange(total)),'row index')
    static = reference.drop(columns='position')
    if proof:
        demand(proof['vector']==sha(saved) and proof['static']==sha(static.to_parquet(index=False)),
               'component checksum')
    recreated = reference.copy()
    recreated['position'] = decoded['position'].values
    calculated = recreated.to_parquet(index=False)
    demand(calculated==frame.to_parquet(index=False),'lossy reconstruction')
    if proof:
        demand(proof['source']==sha(calculated),'output checksum')


def audit():
    wave = read(SRC/'integrated02.jsonl',WAVE)
    demand(wave==read(ROOT/'wave.jsonl'),'root journal')
    start,stop = lines(wave)
    demand(start['mode']=='SYNTHETIC' and start['name']==ROOT.name
           and start['status']=='START' and stop['status']=='SUCCESS','scope')
    probe = lines(read(SRC/'probe01.jsonl',PROBE))
    diag = lines(read(SRC/'diagnostic01.jsonl',DIAG))
    for events in [probe,diag]:
        demand(events[0]['pin']==WAVE and events[0]['event']=='START' and
               events[-1]['event']=='SUCCESS' and all(x['calls']==0 for x in events),'receipt')
    demand(diag[-1]['ceiling']<1e-12,'monetary difference')
    files = {}
    totals = {}
    for role,proof in zip(('author','independent'),probe[1:3]):
        folder = ROOT/role
        demand(proof['role']==role and proof['event']=='VERIFIED' and len(proof['checks'])==17,'role')
        entries = list(folder.rglob('*'))
        demand(all(not p.is_symlink() for p in entries),'symlink')
        totals[role] = sum(p.stat().st_size for p in entries if p.is_file())
        for p in entries:
            if p.is_file():
                files[str(p.relative_to(ROOT))] = sha(read(p))
        events = lines(read(folder/'role.jsonl'))
        demand([r['status'] for r in events]==['BOOT','INPUT']+['START','SUCCESS']*35+['END'],'events')
        demand(events[0]['role']==events[-1]['role']==role and events[0]['mode']=='SYNTHETIC','identity')
        read(folder/'input.json',events[1]['sha256'])
        for i,k in enumerate(PLAN,1):
            a,b = events[2*i:2*i+2]
            book = folder/k
            demand(a['book']==b['book']==k,'order')
            m = json.loads(read(book/'manifest.json',b['sha256']),object_pairs_hook=unique)
            demand(m['role']==role and m['book']==k and m['artifacts']['trades']['rows']==b['trades'],'key')
            for name,v in m['artifacts'].items():
                demand(v['path']==name+'.parquet' and name.isidentifier(),'filename')
                buf = read(book/v['path'],v['sha256'])
                demand(pq.read_metadata(BytesIO(buf)).num_rows==v['rows'],'rows')
            pos = pq.ParquetFile(book/'positions.parquet').read().to_pandas()
            if k=='REF118':
                ref = pos
                demand(ref.ticker.nunique()==17 and not ref.duplicated(['ticker','bar']).any(),'keys')
                demand(ref.position.isin([0.,1.]).all(),'reference')
            else:
                lag,arm = k.split('_',1)
                pin = proof['checks'][arm] if lag=='2' else None
                if pin:
                    demand(pin['role']==role and pin['book']==arm,'side')
                rebuild(ref,pos,pin)
    demand(len(files)==846 and stop['saved']==dict(bytes=totals,count=len(files),
           sha256=sha(json.dumps(files,sort_keys=True).encode())),'inventory')
    print('PASS',len(files),'files, 68 restored books, 34 with separate probe pins',WAVE)


def storage():
    events = lines(read(SRC/'place01.jsonl',PLACED))
    demand([r['event'] for r in events]==['START']+['ROLE_START','ROLE_END']*2+['SUCCESS'],'state')
    expected = lines(read(SRC/'estimate02.jsonl',events[0]['pin']))
    demand([r['event'] for r in expected]==['START','MEASURED','MEASURED','FITS'],'forecast')
    demand(all(r['calls']==0 for r in expected+events) and expected[0]['probe']==PROBE,'scope')
    demand(events[0]['name']=='placement05_01','folder')
    for i,role in enumerate(('author','independent')):
        folder = ROOT.parent/'placement05_01'/role
        begin,end = events[2*i+1:2*i+3]
        plan = expected[i+1]
        demand(plan['role']==begin['role']==end['role']==role and plan['ok'],'identity')
        files = {}
        rows = 0
        for item in plan['items']:
            key = item['name']+'__'+item['kind']+'.parquet'
            demand('/' not in key and key not in files,'file key')
            raw = read(folder/key,item['sha'])
            n = pq.read_metadata(BytesIO(raw)).num_rows
            demand(n==item['rows'] and len(raw)==item['size'],'shape')
            files[key] = item['sha']
            rows += n
        demand({p.name for p in folder.iterdir()}==set(files)|{'emergency.bin'},'placement inventory')
        demand(sha(json.dumps(files,sort_keys=True).encode())==end['files'],'registry')
        demand(len(files)==end['count']==203 and rows==140811334,'scale')
        demand(sum(v['charge'] for v in plan['items'])+expected[0]['safety']+expected[0]['service']
               ==plan['charge']<=plan['limit']==2**30,'forecast cost')
        demand(0<end['measured']<=end['charged']<2**30 and begin['initial']>(3-i)*2**30,'storage')
        print('PASS',role,len(files),rows,end['charged'])


if __name__=='__main__':
    audit()
    storage()
