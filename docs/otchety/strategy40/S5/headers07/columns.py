"""Publish column names only from 132 already signed synthetic tables."""
from pathlib import Path
import gzip
import json
import re
import shutil
import signal
import sys
import zlib
from audit07.aggregate import emit,sources
from audit07.files import (B,FIX,KEYS,METHOD,S5,TEMP,decode,digest,manifest,pin,read)

FOLDER=Path(__file__).resolve().parent
AUDIT='0ab103ad31b9231f6bc2e70cedd330593d63d47f4845f85e60bec039553553a9'
UNITS='86247d1631176e3afa81214bed8b4d74f5c79468787c3e9f52d8e2784c034119'


def code():
    assert pin(sources())==AUDIT and read(S5/'report07'/'UNITS.md',UNITS)
    return dict(audit=AUDIT,units=UNITS,release=METHOD,proof=FIX,
                files={x:digest((FOLDER/x).read_bytes()) for x in ('columns.py','test_headers_s507.py','METHOD.md')})


def header(blob,item):
    assert set(item)=={'plain_bytes','bytes','sha','plain_sha','rows'}
    assert len(blob)==item['bytes'] and digest(blob)==item['sha']
    cap=item['plain_bytes']
    assert type(cap) is int and 0<cap<=64*B
    stream=zlib.decompressobj(31)
    raw=stream.decompress(blob,cap)
    assert stream.eof and not stream.unconsumed_tail and not stream.unused_data
    assert len(raw)==cap and digest(raw)==item['plain_sha'] and raw.endswith(b'\n')
    assert gzip.compress(raw,compresslevel=9,mtime=0)==blob
    # Bodies are opaque. Only the single header record is parsed.
    record=decode(raw[:raw.index(b'\n')])
    assert set(record)=={'columns','rows'} and type(record['rows']) is type(item['rows']) is int
    assert record['rows']==item['rows']>=0
    fields=record['columns']
    assert type(fields) is list and fields and all(isinstance(s,str) and s and s.isprintable() for s in fields)
    assert len(fields)==len(set(fields))
    return fields


def load():
    previous=0
    paths=[]
    for mode,proof in FIX.items():
        root=TEMP/('published507_'+mode+'_01')
        assert root.resolve(strict=True)==root and {p.name for p in root.iterdir()}=={k+'.jsonl.gz' for k in KEYS}
        log=root.with_suffix('.jsonl')
        first,last=map(decode,read(log,proof).splitlines())
        manifest(mode,first,last,previous)
        previous=last['used']
        paths.append((mode,root,log,proof,last))
    assert previous==1695744
    for _,root,_,_,last in paths:
        for k,r in last['files'].items():
            assert len(read(root/(k+'.jsonl.gz'),r['sha']))==r['bytes']
    for mode,root,log,proof,last in paths:
        fields={}
        for k,item in sorted(last['files'].items()):
            file=root/(k+'.jsonl.gz')
            fields[k]=header(read(file,item['sha']),item)
        assert read(log,proof)
        yield mode,fields


def registry(h):
    assert list(h)==list(FIX) and all(set(t)==set(KEYS) for t in h.values())
    dictionary={}
    references={}
    for mode in FIX:
        references[mode]={}
        for name,fields in sorted(h[mode].items()):
            key=pin(fields)
            assert dictionary.setdefault(key,fields)==fields
            references[mode][name]=key
    return dict(columns=dictionary,index=references)


def run(ver,sha):
    if not __debug__ or ver!='01' or pin(code())!=sha:
        raise ValueError('scope or method')
    log=FOLDER/'headers01.jsonl'
    with log.open('x') as out:
        emit(out,'START',modules=code(),method=sha)
        try:
            assert shutil.disk_usage(TEMP).free>(9*1024+256+64)*B
            h=dict(load())
            report=registry(h)
            assert pin(code())==sha and out.tell()+len(json.dumps(report,ensure_ascii=True))+4096<128*1024
        except BaseException as e:
            emit(out,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:250])
            raise
        emit(out,'SUCCESS',tables=132,**report)
    print(len(report['columns']),log.stat().st_size,digest(log.read_bytes()))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
