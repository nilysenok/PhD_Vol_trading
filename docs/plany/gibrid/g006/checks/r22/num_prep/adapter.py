"""Synthetic transport adapter; immutable blocks, exact resume, shared A proofs."""
from pathlib import Path
from datetime import date
import copy
import gzip
import hashlib
import json
import re
import shutil

HERE=Path(__file__).resolve().parent
KINDS=['models','training','daily','certificates','geometry','provenance']


class Stop(RuntimeError):
    pass


def canonical(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()+b'\n'


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_key(kind,row):
    if kind=='provenance':
        return [kind]+row['key']
    names=['branch','block','cut','ticker'] if kind in ['models','training'] else ['branch','block','s']
    if kind=='training':
        names+=['model']
    if kind=='certificates':
        names+=['policy']
    for field in ['cut','s']:
        if field in row:
            if not isinstance(row[field],str):
                raise Stop('invalid date type')
            try:
                valid=date.fromisoformat(row[field]).isoformat()==row[field]
            except ValueError:
                valid=False
            if not valid:
                raise Stop('invalid date type')
    if 's' in row and 'cut' in row and row['s']<row['cut']:
        raise Stop('query before cut')
    if any(not isinstance(row[name],str) for name in names):
        raise Stop('invalid key type')
    if row['branch'] not in ['E2016','E2018']:
        raise Stop('unknown branch')
    if kind=='training' and row['model'] not in ['coarse','S','M','F']:
        raise Stop('unknown model')
    if kind=='certificates' and row['policy'] not in ['D','C','DC','U','UP','UV','UC','S','SM','SF','SG']:
        raise Stop('unknown certificate policy')
    return [kind]+[row[name] for name in names]


class Store:
    def __init__(self,path,pin):
        self.path=Path(path).resolve()
        if HERE not in self.path.parents or pin.get('artificial') is not True:
            raise Stop('only new artificial PREP storage')
        if pin.get('id')!='NUM_PREP_SYN_001':
            raise Stop('unknown synthetic identity')
        ids=[r['id'] for r in pin['blocks']]
        if len(set(ids))!=len(ids) or any(not re.fullmatch('S[0-9]+',v) for v in ids):
            raise Stop('invalid block key composition')
        self.pin=pin;self.pin_sha=digest(pin);self.seen={};self.completed=0
        if not self.path.exists():
            self.path.mkdir();(self.path/'objects').mkdir()
            (self.path/'INPUT_LIST.json').write_bytes(canonical(pin))
        elif (self.path/'INPUT_LIST.json').read_bytes()!=canonical(pin):
            raise Stop('resume input list changed')
        for index,checkpoint in enumerate(sorted(self.path.glob('CHECKPOINT_*.json'))):
            if checkpoint.name!=f'CHECKPOINT_{index:02d}.json' or checkpoint.with_suffix('.json.sha256').read_text().strip()!=sha(checkpoint):
                raise Stop('resume checkpoint signature differs')
            value=json.loads(checkpoint.read_text())
            if value['index']!=index or value['pin_sha']!=self.pin_sha:
                raise Stop('resume checkpoint gap/key differs')
            for name,value_sha in value['files'].items():
                if name not in {f'BLOCK_{index:02d}_{k}.jsonl.gz' for k in KINDS}:
                    raise Stop('unsafe block path')
                if sha(self.path/name)!=value_sha:
                    raise Stop('resume block file SHA differs')
            for value_sha in value['objects']:
                self.object(value_sha)
            self.seen=value['seen'];self.completed=index+1
        permitted={f'BLOCK_{i:02d}_{k}.jsonl.gz' for i in range(self.completed) for k in KINDS}
        if any(p.name not in permitted for p in self.path.glob('BLOCK_*.jsonl.gz')):
            raise Stop('unsealed partial block preserved; automatic resume refused')

    def object(self,value_sha):
        if not re.fullmatch('[0-9a-f]{64}',value_sha):
            raise Stop('unsafe proof reference')
        with gzip.open(self.path/'objects'/(value_sha+'.json.gz'),'rt') as stream:
            payload=json.load(stream)
        if digest(payload)!=value_sha:
            raise Stop('proof object SHA differs')
        return payload

    def encode(self,kind,row,objects):
        result=copy.deepcopy(row)
        if kind=='geometry' and row.get('day_proof') is not None:
            proof=row['day_proof']
            obj=dict(A_sha256=proof['portable_A_sha256'],rank_proof=proof['rank_proof'])
            value_sha=digest(obj);objects[value_sha]=obj
            result['day_proof']['rank_proof']={'$rank_ref':value_sha}
        return result

    def decode(self,kind,row):
        result=copy.deepcopy(row)
        if kind=='geometry' and row.get('day_proof') is not None:
            reference=row['day_proof']['rank_proof']
            if set(reference)!={'$rank_ref'}:
                raise Stop('unknown proof transport')
            obj=self.object(reference['$rank_ref'])
            if obj['A_sha256']!=row['day_proof']['portable_A_sha256']:
                raise Stop('proof linked to different A')
            result['day_proof']['rank_proof']=obj['rank_proof']
            if digest(result['day_proof'])!=row['proof_sha256']:
                raise Stop('restored day proof differs')
        return result

    def block(self,index,payload):
        if index!=self.completed or index>=len(self.pin['blocks']):
            raise Stop('wrong next block')
        if set(payload)!=set(KINDS) or digest(payload)!=self.pin['blocks'][index]['sha256']:
            raise Stop('block object/key/type/SHA differs')
        encoded={k:[] for k in KINDS};objects={};seen=dict(self.seen)
        for kind in KINDS:
            for row in payload[kind]:
                key=canonical(record_key(kind,row)).decode().rstrip('\n')
                old=seen.get(key);current=digest(row)
                if old is not None:
                    if kind not in ['models','training'] or old!=current:
                        raise Stop('duplicate or changed key')
                    continue
                seen[key]=current
                encoded[kind].append(self.encode(kind,row,objects))
        required=sum(len(canonical(r)) for rs in encoded.values() for r in rs)+sum(len(canonical(r)) for r in objects.values())
        if shutil.disk_usage(self.path).free<2*required+1024*1024:
            raise Stop('insufficient free disk for artificial block')
        for value_sha,obj in objects.items():
            p=self.path/'objects'/(value_sha+'.json.gz')
            if p.exists():
                if self.object(value_sha)!=obj:
                    raise Stop('immutable proof object differs')
            else:
                with p.open('xb') as raw:
                    with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as stream:
                        stream.write(canonical(obj))
        files={}
        for kind,rows in encoded.items():
            name=f'BLOCK_{index:02d}_{kind}.jsonl.gz';p=self.path/name
            with p.open('xb') as raw:
                with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as stream:
                    for row in rows:
                        stream.write(canonical(row))
            files[name]=sha(p)
        value=dict(index=index,pin_sha=self.pin_sha,input_block_sha256=digest(payload),
                   files=files,objects=sorted(objects),seen=seen)
        checkpoint=self.path/f'CHECKPOINT_{index:02d}.json'
        with checkpoint.open('x') as stream:
            json.dump(value,stream,sort_keys=True,indent=2)
        with checkpoint.with_suffix('.json.sha256').open('x') as stream:
            stream.write(sha(checkpoint)+'\n')
        self.seen=seen;self.completed=index+1

    def run(self,blocks,stop_after=None):
        try:
            for index in range(self.completed,len(blocks)):
                self.block(index,blocks[index])
                if index==stop_after:
                    raise Stop('INJECTED_SYNTHETIC_STOP_AFTER_SEALED_BLOCK')
        except BaseException:
            import traceback
            p=self.path/'STOP_INITIAL.txt'
            if not p.exists():
                p.write_text(traceback.format_exc())
            raise
        if self.completed!=len(self.pin['blocks']):
            raise Stop('incomplete synthetic sequence')
        return dict(status='PASS_ARTIFICIAL_ADAPTER',blocks=self.completed,
                    unique_objects=len(list((self.path/'objects').glob('*.json.gz'))),
                    resumed_prior_stop=(self.path/'STOP_INITIAL.txt').exists(),E_openings=0)
