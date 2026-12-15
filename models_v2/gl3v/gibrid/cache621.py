"""Reproduce the five already verified K621 development streams, per endpoint."""
from hashlib import sha256
import sys
import gzip
import subprocess
import numpy as np
import pandas as pd
from .screen591 import ROOT,guard,N
from .screen614 import validate


DIR = ROOT/'early_618'
PARENTS = ('B','XP','T','P','OR')
DIGEST = '29989b4404d294aeac5952d90bf528e9a2a3a05c6963538fec526ed7500f6fd7'
ENDS = {'full':2016,'T2019':2018}


def index():
    table = pd.read_csv(DIR/'ledger.csv',float_precision='round_trip')
    ref = (DIR/'storage.txt').read_text().splitlines()[-1]
    if ref!=f'<f8 C 8625120 {DIGEST}' or len(table)!=756:
        raise ValueError('K621 archive')
    return table


def target(tag):
    return ROOT/'g006'/'cache'/f'K621_S01_{ENDS[tag]}_{DIGEST}.gz'


def freeze():
    guard(618,True,618)
    packet = subprocess.check_output([sys.executable,'-W','error','-m',
                                      'models_v2.gl3v.gibrid.screen618','--check','--stream'])
    prior = index()
    if sha256(packet).hexdigest()!=DIGEST:
        raise ValueError('source checksum')
    validate(packet,prior)
    by_tag = {tag:bytearray() for tag in ENDS}
    pos = 0
    for r in prior.itertuples():
        end = pos+N*8*r.days
        if r.rule in PARENTS:
            by_tag[r.branch].extend(packet[pos:end])
        pos = end
    for tag,payload in by_tag.items():
        path = target(tag)
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            if gzip.decompress(path.read_bytes())!=payload:
                raise ValueError('replay')
        else:
            with path.open('xb') as f:
                f.write(gzip.compress(bytes(payload),mtime=0))
        data,_ = load(tag)
        print(tag,len(data),len(payload),sha256(payload).hexdigest())


def load(tag):
    table = index()
    ledger = table[table.branch.eq(tag)&table.rule.isin(PARENTS)].reset_index(drop=True)
    data = {}
    packet = gzip.decompress(target(tag).read_bytes())
    expected = {2016:'be3a9684fd916d7ee6dfc7a619d4ea5d0434dfebc97533fce521147df088c30f',
                2018:'424191585096022da89f6eb58d72c9955e2bb65b2835832e455647e7f41d1ce9'}
    if sha256(packet).hexdigest()!=expected[ENDS[tag]]:
        raise ValueError('prefix checksum')
    validate(packet,ledger)
    pos = 0
    for r in ledger.itertuples():
        size = N*r.days
        data.setdefault((tag,r.h,r.block),{})[r.rule] = np.frombuffer(
            packet,dtype='<f8',count=size,offset=pos).reshape(-1,N)
        pos += 8*size
    if not all(tuple(a)==PARENTS for a in data.values()):
        raise ValueError('expert keys')
    return data,ledger


if __name__=='__main__':
    freeze()
