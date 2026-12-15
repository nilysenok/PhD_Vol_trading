"""Append-only synthetic export with linked immutable day proofs."""
from pathlib import Path
import gzip
import hashlib
import json
from portable import canonical,Stop

KINDS=['models','training','daily','certificates','geometry','provenance']


class Writer:
    def __init__(self,path):
        self.path=Path(path).resolve()
        here=Path(__file__).resolve().parent
        if here not in self.path.parents or self.path.exists():
            raise Stop('new local num output directory required')
        self.path.mkdir()
        self.handles={};self.counts={k:0 for k in KINDS}
        for kind in KINDS:
            raw=(self.path/(kind+'.jsonl.gz')).open('xb')
            self.handles[kind]=(raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0))

    def put(self,kind,value):
        self.handles[kind][1].write(canonical(value))
        self.counts[kind]+=1

    def close(self,status):
        for raw,gz in self.handles.values():
            gz.close();raw.close()
        files={k+'.jsonl.gz':hashlib.sha256((self.path/(k+'.jsonl.gz')).read_bytes()).hexdigest() for k in KINDS}
        value=dict(status=status,artificial_only=True,counts=self.counts,files=files,E_openings=0)
        with (self.path/'manifest.json').open('x') as stream:
            json.dump(value,stream,indent=2)
        return value
