"""Blockwise NUM sink, guarded writes and scoped immutable A witnesses."""
from pathlib import Path
import copy
import gzip
import hashlib
import json
import shutil
from bootstrap import Stop
from portable import canonical,digest
from adapter import record_key

KINDS=['models','training','daily','certificates','geometry','provenance']
RESERVE=2*1024**3


class DiskGuard:
    def __init__(self,path):
        self.path=Path(path)
    def check(self,required=0):
        parent=self.path
        while not parent.exists():
            parent=parent.parent
        free=shutil.disk_usage(parent).free
        if free-required<RESERVE:
            raise Stop('disk reserve below 2 GiB; preserve partial output')
        return free


class NumericSink:
    def __init__(self,path,branch,prefix_sha,bounds,artificial,driver_id,resumed=None):
        self.path=Path(path);self.branch=branch;self.prefix_sha=prefix_sha
        self.bounds=bounds;self.artificial=artificial;self.driver_id=driver_id
        self.guard=DiskGuard(self.path);self.guard.check(1024*1024)
        self.path.mkdir(parents=True,exist_ok=False)
        (self.path/'objects').mkdir()
        self.resumed=resumed or {}
        for block,root in self.resumed.items():
            value=json.loads((root/'manifest.json').read_text())
            if value['source_prefix_sha256']!=prefix_sha or (value['cut'],value['stop'])!=bounds[block]:
                raise Stop('resume source prefix/block boundary differs')
        self.active=None;self.closed=set(self.resumed);self.seen={};self.handles={}
        self.counts={};self.refinements=[]

    def begin(self,block,cut,stop):
        if self.bounds.get(block)!=(cut.isoformat(),stop.isoformat()):
            raise Stop('unregistered block identity/boundary')
        if block in self.resumed:
            return
        if block==self.active:
            return
        if self.active is not None or block in self.closed:
            raise Stop('wrong active/closed NUM block')
        self.guard.check(1024*1024)
        root=self.path/block;root.mkdir()
        self.active=block;self.seen={};self.counts={k:0 for k in KINDS};self.refinements=[]
        for kind in KINDS:
            raw=(root/(kind+'.jsonl.gz')).open('xb')
            self.handles[kind]=(raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0))

    def shared_geometry(self,row):
        result=copy.deepcopy(row)
        if row.get('day_proof') is None:
            return result
        proof=row['day_proof']
        obj=dict(branch=self.branch,prefix_sha256=self.prefix_sha,
                 A_sha256=proof['portable_A_sha256'],rank_proof=proof['rank_proof'])
        value_sha=digest(obj);path=self.path/'objects'/(value_sha+'.json.gz')
        if path.exists():
            with gzip.open(path,'rt') as stream:
                previous=json.load(stream)
            if digest(previous)!=value_sha or previous!=obj:
                raise Stop('shared witness changed')
        else:
            data=canonical(obj);self.guard.check(2*len(data)+1024)
            with path.open('xb') as raw:
                with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as stream:
                    stream.write(data)
        result['day_proof']['rank_proof']={'$rank_ref':value_sha}
        return result

    def put(self,values,refinements):
        self.refinements.extend(refinements)
        for kind in KINDS:
            for record in values.get(kind,[]):
                if record['branch']!=self.branch or record['block']!=self.active:
                    raise Stop('NUM branch/block identity differs')
                key=canonical(record_key(kind,record)).decode()
                value_sha=digest(record)
                if key in self.seen:
                    if kind not in ['models','training'] or self.seen[key]!=value_sha:
                        raise Stop('NUM duplicate/changed key')
                    continue
                self.seen[key]=value_sha
                encoded=self.shared_geometry(record) if kind=='geometry' else record
                data=canonical(encoded);self.guard.check(2*len(data)+1024)
                self.handles[kind][1].write(data);self.counts[kind]+=1

    def finish(self,block):
        if block in self.closed:
            return
        if block!=self.active:
            raise Stop('close unknown NUM block')
        for raw,gz in self.handles.values():
            self.guard.check(65536);gz.close();raw.close()
        root=self.path/block
        manifest=dict(stage='NUM_S',artificial_only=self.artificial,E_openings=0,
            branch=self.branch,block=block,source_prefix_sha256=self.prefix_sha,
            driver_id=self.driver_id,cut=self.bounds[block][0],stop=self.bounds[block][1],
            counts=self.counts,files={k+'.jsonl.gz':hashlib.sha256((root/(k+'.jsonl.gz')).read_bytes()).hexdigest() for k in KINDS},
            refinements=self.refinements)
        self.guard.check(65536)
        with (root/'manifest.json').open('x') as stream:
            json.dump(manifest,stream,indent=2)
        self.closed.add(block);self.active=None;self.handles={}

    def stop(self):
        for raw,gz in self.handles.values():
            try:
                gz.close();raw.close()
            except BaseException:
                pass


def guard_legacy(engine,guard):
    original=engine.output.write
    def write(kind,branch,block,value):
        guard.check(2*len(canonical(value))+1024)
        return original(kind,branch,block,value)
    engine.output.write=write


def close_legacy_partial(engine):
    errors=[]
    for raw,gz in engine.output.handles.values():
        try:
            gz.close()
        except BaseException as error:
            errors.append(str(error))
        finally:
            try:
                raw.close()
            except BaseException as error:
                errors.append(str(error))
    return errors
