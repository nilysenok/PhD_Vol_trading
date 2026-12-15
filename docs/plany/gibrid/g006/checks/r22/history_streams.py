"""Deterministic compact R22-S streams, with block closure."""
from pathlib import Path
import gzip
import hashlib
import json


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


class Streams:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.handles, self.counts = {}, {}

    def ensure(self, kind, branch, block):
        name = f'{kind}_{branch}_{block}.jsonl.gz'
        if name not in self.handles:
            raw = (self.directory / name).open('xb')
            gz = gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0)
            self.handles[name] = (raw, gz)
            self.counts[name] = 0
        return name

    def write(self, kind, branch, block, value):
        name = self.ensure(kind, branch, block)
        self.handles[name][1].write(canonical(value) + b'\n')
        self.counts[name] += 1

    def close_block(self, branch, block):
        suffix = f'_{branch}_{block}.jsonl.gz'
        for name, (raw, gz) in self.handles.items():
            if name.endswith(suffix):
                gz.close()
                raw.close()

    def checkpoint(self, branch, block, metadata):
        suffix = f'_{branch}_{block}.jsonl.gz'
        value = dict(metadata)
        value['files'] = {name: dict(rows=self.counts[name], bytes=(self.directory / name).stat().st_size,
                        sha256=hashlib.sha256((self.directory / name).read_bytes()).hexdigest())
                        for name in sorted(self.handles) if name.endswith(suffix)}
        with (self.directory / f'BLOCK_MANIFEST_{branch}_{block}.json').open('x') as stream:
            json.dump(value, stream, indent=2)

    def close(self, metadata):
        for raw, gz in self.handles.values():
            gz.close()
            raw.close()
        manifest = dict(metadata)
        manifest['files'] = {name: {'rows': self.counts[name], 'bytes': (self.directory / name).stat().st_size,
                                  'sha256': hashlib.sha256((self.directory / name).read_bytes()).hexdigest()}
                             for name in sorted(self.handles)}
        with (self.directory / 'MANIFEST.json').open('x') as stream:
            json.dump(manifest, stream, indent=2, ensure_ascii=False)
        return manifest
