"""Read one signed synthetic publication after START. No market imports."""
from decimal import Decimal as D
from pathlib import Path
import gzip
import io
import json
import zlib
import sys
import os

from audit06.aggregate import digest,read

HERE=Path(__file__).resolve().parent
S5=HERE.parent
TEMP=S5.parents[3]/'data/run/strategy40/S5'
B=2**20
FIX={"cash":"ecae768ab68a9316e247c25bea2deb0cb30c8d1c89c6474357c70a76362fb8f0","positive":"40a23933c3714967859a7146f7b685e64f4fce584420a92bb50b13c05380e224","matrix":"61cb518affea3be1895e8993b042a1d4cc2993a18de5cd3ff1937afb14c60527"}
INPUT={"cash":"e7968ab1bddf25e51e584f0e3f1e6cc673788cfabc4f93f9df8e4eb7db1784a7","positive":"1da71dbf9ebc1529f45e3476e2026f90455cf298c1e889ef61c2f500335aee87","matrix":"39c94feaa3de9ce234fdc294b7ea339e48698f031a8e05ab8353d96dc4a3e5dd"}
ROWS=dict(cash=16190,positive=19548,matrix=28984)
METHOD='3c75fb4d471c7ec41f6b0269d77fb53c75a4555f43a1e12f0d81d0b2f3301b2c'
STUDY='ed4071851ea31f00f913a8a686265ba8eef5a62e0db4db95e9917b7e08eef326'
KEYS=('slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units dividends '
      'scores risk moves differences composition windows shapes stages components reserve attrition intersections season delay '
      'support exclusions funnel maxT path gap timing barriers adjustment stage fronts complete cells margins exchange '
      'maxima targets').split()
assert len(set(KEYS))==len(KEYS)==44


def object_map(values):
    out=dict(values)
    assert len(out)==len(values)
    return out


def decode(raw):
    def invalid(x):
        raise ValueError('invalid token '+x)
    return json.loads(raw,parse_float=D,object_pairs_hook=object_map,parse_constant=invalid)


def pin(data):
    return digest((json.dumps(data,sort_keys=True,separators=(',',':'))+'\n').encode())


def unpack(blob,info):
    assert set(info)=={'sha','bytes','plain_bytes','plain_sha','rows'}
    assert digest(blob)==info['sha'] and len(blob)==info['bytes']
    n=info['plain_bytes']
    assert type(n) is int and 0<n<=64*B and blob[:10]==bytes.fromhex('1f8b08000000000002ff')
    # Positive output cap and exact end of a single member.
    dec=zlib.decompressobj(31)
    plain=dec.decompress(blob,n)
    assert dec.eof and not dec.unused_data and not dec.unconsumed_tail
    assert len(plain)==n and digest(plain)==info['plain_sha'] and plain.endswith(b'\n')
    assert gzip.compress(plain,compresslevel=9,mtime=0)==blob
    header,*chunks=map(decode,plain.splitlines())
    columns=header['columns']
    assert set(header)=={'columns','rows'} and type(header['rows']) is type(info['rows']) is int
    assert columns and all(isinstance(k,str) for k in columns) and len(set(columns))==len(columns)
    stride=max(16,(header['rows']+498)//499)
    assert len(chunks)<=499 and all(type(chunk) is list and 1<=len(chunk)<=stride for chunk in chunks)
    assert all(type(row) is list and len(row)==len(columns) for part in chunks for row in part)
    table=[dict(zip(columns,row)) for part in chunks for row in part]
    assert len(table)==header['rows']==info['rows']
    return table


def manifest(mode,a,b,prior):
    assert mode in FIX and (a['event'],b['event'])==('START','SUCCESS') and a['calls']==b['calls']==0
    assert a['inputs']==INPUT and a['study']==STUDY and pin(a['code'])==METHOD
    assert a['code']['compression']==[sys.version,zlib.ZLIB_VERSION,zlib.ZLIB_RUNTIME_VERSION,9,0,'']
    assert a['scope']==dict(mode=mode,trial='01',num='01',audit=INPUT[mode],round='S507',N=None,calls=0)
    assert a['cap']==16*B and a['reserve']==(9*1024+256)*B
    assert b['graph']=='AGREE' and b['coordinates']==b['edge_changes']==0
    assert b['charged']>0 and b['used']==prior+b['charged']<=16*B and b['total']==8568832+b['used']<=64*B
    assert set(b['files'])==set(KEYS) and sum(r['rows'] for r in b['files'].values())==ROWS[mode]


def load(mode,sha,prior):
    assert mode in FIX and sha==FIX[mode]
    root=TEMP/('published507_'+mode+'_01')
    log=root.with_suffix('.jsonl')
    a,b=map(decode,read(log,sha).splitlines())
    manifest(mode,a,b,prior)
    assert root.resolve(strict=True)==root and {p.name for p in root.iterdir()}=={k+'.jsonl.gz' for k in KEYS}
    total=65536
    bound={}
    for k,item in b['files'].items():
        file=root/(k+'.jsonl.gz')
        bound[k]=read(file,item['sha'])
        total+=max(len(bound[k]),file.stat().st_blocks*512)+4096
    assert total==b['charged']
    result={k:unpack(bound[k],v) for k,v in b['files'].items()}
    assert read(log,sha)
    return result,b['used']
