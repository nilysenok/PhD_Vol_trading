"""Streaming block outputs, disk reserve, signed obligations and fresh-run resume."""
import gzip,hashlib,json,shutil
from pathlib import Path
from bootstrap import canonical,digest,HERE,read
from history_sink import HistoricalSink
FILES=('models','training','daily','certificates','geometry','provenance')

class DiskStop(RuntimeError):pass

def capacity(required,free=None):
    free=shutil.disk_usage(HERE).free if free is None else free
    if free-required<2*1024**3:raise DiskStop('2 GiB reserve would be breached')

class LegacySink(HistoricalSink):
    def __init__(self,expected=None,streams=None,mode='fixture'):
        super().__init__(mode=mode)
        self.expected=expected;self.expected_streams=streams
        self.objects={};self.seen=set();self.daily=[]
    def emit(self,kind,branch,block,record):
        super().emit(kind,branch,block,record)
        if kind=='issuance':self.daily.append(record)
        if kind=='parameters':
            pairs=[([branch,block,record['cut'],record['ticker'],'coarse_coefficients'],record.get('coefficient_sha256'))]
        elif kind=='residuals':
            pairs=[([branch,block,record['s'],record['rule'],p],record[f'{p}_sha256']) for p in ('score','certificate')]
        else:pairs=[]
        for key,value in pairs:
            key=tuple(key);assert key not in self.seen
            self.seen.add(key);self.objects[key]=value
            if self.expected is not None:assert key in self.expected and self.expected[key]==value,('OLD_SHA_MISMATCH',key)
    def close_block(self,branch,block,*args,**kwargs):
        super().close_block(branch,block,*args,**kwargs)
        if self.expected_streams is not None:
            for k,hasher in self.hashes.items():
                if k[1:]==(branch,block):
                    assert self.expected_streams[k]==hasher.hexdigest(),('OLD_STREAM_MISMATCH',k)
    def finish(self,counters):
        out=super().finish(counters)
        if self.expected is not None:assert self.seen==set(self.expected),'old object composition changed'
        if self.expected_streams is not None:assert set(self.hashes)==set(self.expected_streams),'old stream composition changed'
        return out

class Tables:
    def __init__(self,folder,code_sha,inputs_sha,resume=None):
        self.folder=Path(folder);assert self.folder.parent==HERE and not self.folder.exists()
        capacity(10*1024**2);self.folder.mkdir()
        self.code_sha=code_sha;self.inputs_sha=inputs_sha;self.streams={};self.current=None;self.proofs={}
        self.blocks={};self.resume={} if resume is None else resume
        self.counts={k:0 for k in FILES};self.day_counts={};self.complete=[]
    def start(self,branch,block,cut,stop):
        assert self.current is None
        self.current=(branch,block);self.proofs={};self.day_counts={}
        self.skip=(branch+'_'+block) in self.resume
        if self.skip:return
        capacity(10*1024**2)
        self.blockdir=self.folder/(branch+'_'+block);self.blockdir.mkdir()
        self.raw={};self.streams={};self.counts={k:0 for k in FILES}
        for k in FILES:
            self.raw[k]=(self.blockdir/(k+'.jsonl.gz')).open('xb')
            self.streams[k]=gzip.GzipFile(filename='',fileobj=self.raw[k],mode='wb',mtime=0)
    def write(self,kind,row):
        if self.skip:return
        assert kind in FILES and (row['branch'],row['block'])==self.current
        payload=canonical(row);capacity(len(payload)+1024**2)
        self.streams[kind].write(payload);self.counts[kind]+=1
    def close(self):
        if self.current is None:return
        key='_'.join(self.current)
        if self.skip:
            self.blocks[key]=self.resume[key];self.current=None;return
        for k in FILES:self.streams[k].close();self.raw[k].close()
        files={k:{'sha256':hashlib.sha256((self.blockdir/(k+'.jsonl.gz')).read_bytes()).hexdigest(),'rows':self.counts[k]} for k in FILES}
        manifest=dict(branch=self.current[0],block=self.current[1],code_sha256=self.code_sha,
                      inputs_sha256=self.inputs_sha,files=files)
        capacity(len(canonical(manifest))+4096)
        (self.blockdir/'MANIFEST.json').write_bytes(canonical(manifest))
        self.blocks[key]={'run':self.folder.name,'sha256':digest(manifest)}
        self.current=None;self.checkpoint()
    def checkpoint(self):
        value={'code_sha256':self.code_sha,'inputs_sha256':self.inputs_sha,'blocks':self.blocks,'E_opened':0}
        p=self.folder/f'CHECKPOINT_{len(self.blocks):02d}.json'
        assert not p.exists();p.write_bytes(canonical(value))
        return value
    def stop(self,error):
        for stream in self.streams.values():
            try:stream.close()
            except Exception:pass
        for stream in getattr(self,'raw',{}).values():
            try:stream.close()
            except Exception:pass
        (self.folder/'STOP.json').write_bytes(canonical({'type':type(error).__name__,'reason':str(error),
              'current':self.current,'completed':self.blocks,'code_sha256':self.code_sha,'inputs_sha256':self.inputs_sha,'E_opened':0}))

def resume_blocks(path,expected_sha,code_sha,inputs_sha):
    path=Path(path);assert path.parent.parent==HERE and path.name.startswith('CHECKPOINT_')
    raw=read(path,HERE);assert hashlib.sha256(raw).hexdigest()==expected_sha
    value=json.loads(raw);assert value['code_sha256']==code_sha and value['inputs_sha256']==inputs_sha
    for key,entry in value['blocks'].items():
        assert entry['run'].startswith(('SYNTHETIC_','RUN_')) and Path(entry['run']).name==entry['run']
        assert key in [f'{b}_{n}' for b in ('E2016','E2018') for n in official_blocks(b)]
        root=HERE/entry['run']/key;m=json.loads(read(root/'MANIFEST.json',HERE))
        assert digest(m)==entry['sha256']
        for k,item in m['files'].items():
            assert k in FILES
            assert hashlib.sha256(read(root/(k+'.jsonl.gz'),HERE)).hexdigest()==item['sha256']
    return value['blocks']

def official_blocks(branch):
    final=int(branch[1:])
    return [f'{y}Q{q}' for y in range(2015,final) for q in range(1,5)]+[str(final)]
