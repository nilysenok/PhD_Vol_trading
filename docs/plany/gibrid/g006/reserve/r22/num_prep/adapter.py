"""Synthetic blockwise metadata adapter with sealed resume boundaries."""
from pathlib import Path
import gzip,json
from safeio import canonical,sha,hexsha,verify

class Stop(RuntimeError):pass

def project(kind,row):
    fields={'parameters':('branch','block','cut','ticker','ready','coefficient_sha256'),
            'residuals':('branch','block','s','rule','rank','digits','score_sha256','certificate_sha256')}
    assert kind in fields and row['branch']=='SYNTHETIC'
    out={k:row[k] for k in fields[kind] if k in row}
    assert isinstance(out.get('ready',True),bool)
    if kind=='parameters':
        assert type(out['ticker']) is str and out['ticker']
        key=[out[k] for k in ('branch','block','cut','ticker')]
        if out['ready']:hexsha(out['coefficient_sha256'])
    else:
        assert type(out['rank']) is int and 0<=out['rank']<=5
        assert out['digits'] in (0,96,192,384,768)
        key=[out[k] for k in ('branch','block','s','rule')]
        hexsha(out['score_sha256']);hexsha(out['certificate_sha256'])
    from datetime import date
    date.fromisoformat(out['cut'] if kind=='parameters' else out['s'])
    return key,out

class Adapter:
    def __init__(self,path,plan,code_sha):
        self.path=Path(path);self.path.mkdir(exist_ok=True)
        assert self.path.name.startswith('SYNTHETIC_')
        self.plan=plan;self.code=hexsha(code_sha)
        self.plan_sha=sha(canonical(plan));self.done=[]
        existing=self.path/'CHECKPOINT.json'
        if existing.exists():
            checkpoint=json.loads(existing.read_bytes())
            assert checkpoint['code_sha256']==self.code and checkpoint['plan_sha256']==self.plan_sha
            for block in checkpoint['sealed']:
                manifest=json.loads(verify(self.path/f'{block}.json',checkpoint['blocks'][block],self.path))
                raw=verify(self.path/f'{block}.jsonl.gz',manifest['stream_sha256'],self.path)
                expected=plan[len(self.done)]
                assert block==expected['block']
                assert sha(gzip.decompress(raw))==expected['projected_stream_sha256']
                assert manifest['keys_sha256']==expected['keys_sha256']
                self.done.append(block)
            assert self.done==[p['block'] for p in plan[:len(self.done)]]
    def consume(self,block,records):
        assert block==self.plan[len(self.done)]['block']
        assert not (self.path/f'{block}.jsonl.gz').exists(),'No overwrite'
        expected=self.plan[len(self.done)];keys=[];encoded=[]
        for kind,row in records:
            key,p=project(kind,row)
            assert row['block']==block
            assert expected['cut']<=p.get('s',p.get('cut'))<expected['stop']
            keys.append([kind]+key);encoded.append(canonical({'kind':kind,'key':key,'record':p}))
        assert len({tuple(k) for k in keys})==len(keys)
        assert sha(canonical(keys))==expected['keys_sha256']
        assert sha(b''.join(encoded))==expected['projected_stream_sha256'],'object substitution'
        with (self.path/f'{block}.jsonl.gz').open('wb') as raw:
            with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as f:
                for line in encoded:f.write(line)
        m={'block':block,'keys':len(keys),'keys_sha256':expected['keys_sha256'],
           'stream_sha256':sha((self.path/f'{block}.jsonl.gz').read_bytes())}
        (self.path/f'{block}.json').write_bytes(canonical(m))
        self.done.append(block)
        checkpoint={'code_sha256':self.code,'plan_sha256':self.plan_sha,'sealed':self.done,
                    'blocks':{b:sha((self.path/f'{b}.json').read_bytes()) for b in self.done}}
        # New checkpoint sequence never overwrites an earlier signed checkpoint.
        sequence=self.path/f'CHECKPOINT_{len(self.done):02d}.json'
        sequence.write_bytes(canonical(checkpoint))
        # Operational pointer is not a prior signed object; retain every sequence.
        (self.path/'CHECKPOINT.json').write_bytes(canonical(checkpoint))
        return m
    def stop(self,reason):
        p=self.path/f'STOP_{len(self.done):02d}.json'
        assert not p.exists()
        p.write_bytes(canonical({'reason':reason,'sealed':self.done,'next_index':len(self.done)}))
