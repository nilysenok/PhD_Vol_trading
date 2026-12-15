"""Own mode-labelled streaming sink for fixture or authorized early S."""
import gzip
import hashlib
import re
from pathlib import Path
from s_digest import canonical, digest

KINDS = ('issuance', 'labels', 'parameters', 'geometry', 'residuals')


class HistoricalSink:
    def __init__(self, folder=None, code_version=None, mode='fixture'):
        if mode not in ('fixture', 'history'):
            raise ValueError('sink mode')
        self.mode = mode
        self.folder = None if folder is None else Path(folder)
        self.code_version, self.blocks = code_version, {}
        if self.folder is not None:
            if Path(__file__).resolve().parent not in self.folder.resolve().parents:
                raise PermissionError('synthetic output must stay under own r22')
            if not isinstance(code_version, str) or re.fullmatch('[0-9a-f]{64}', code_version) is None:
                raise ValueError('frozen code SHA required for file output')
            self.folder.mkdir(exist_ok=False)
        self.hashes, self.counts, self.streams, self.samples = {}, {}, {}, {}

    def start_block(self, branch, block, cut, stop, counters):
        self.blocks[(branch, block)] = dict(branch=branch, block=block,
            cut=cut.isoformat(), stop=stop.isoformat(), counters_at_fit=dict(counters))

    def close_block(self, branch, block, source_cut, counters, partial=False):
        self.blocks[(branch, block)].update(source_cut=source_cut.isoformat(),
            counters_at_end=dict(counters), partial_fixture=partial)

    def emit(self, kind, branch, block, record):
        if kind not in KINDS:
            raise ValueError('unregistered stream')
        key = (kind, branch, block)
        if key not in self.hashes:
            self.hashes[key], self.counts[key], self.samples[key] = hashlib.sha256(), 0, []
            if self.folder is not None:
                path = self.folder/f'{kind}_{branch}_{block}.jsonl.gz'
                raw = path.open('xb')
                self.streams[key] = (gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0), raw)
        line = canonical(record)+b'\n'
        self.hashes[key].update(line)
        self.counts[key] += 1
        if len(self.samples[key]) < 3:
            self.samples[key].append(record.copy())
        if key in self.streams:
            self.streams[key][0].write(line)

    def finish(self, counters):
        for compressed, raw in self.streams.values():
            compressed.close()
            raw.close()
        entries = []
        for key in sorted(self.hashes):
            kind, branch, block = key
            item = dict(kind=kind, branch=branch, block=block, rows=self.counts[key],
                        logical_sha256=self.hashes[key].hexdigest())
            if self.folder is not None:
                path = self.folder/f'{kind}_{branch}_{block}.jsonl.gz'
                item['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
                item['bytes'] = path.stat().st_size
            entries.append(item)
        blocks = []
        for key, meta in sorted(self.blocks.items()):
            own = [e for e in entries if (e['branch'], e['block']) == key]
            blocks.append(dict(meta, streams=own, keys=sum(e['rows'] for e in own if e['kind'] == 'issuance')))
        seal = {'synthetic_only': self.mode == 'fixture', 'historical_stage': 'R22_S' if self.mode == 'history' else None, 'streams': entries, 'counters': counters,
                'blocks': blocks, 'code_version': self.code_version,
                'S_historical_opened': int(self.mode == 'history'), 'E_opened': 0}
        if self.folder is not None:
            with (self.folder/'block_seal.json').open('xb') as out:
                out.write(canonical(seal)+b'\n')
        return seal
