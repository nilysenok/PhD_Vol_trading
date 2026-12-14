"""Independent B gate: only own compared A D/T/F and one positions read per book."""
from pathlib import Path
import hashlib,io,json,stat,os
import pandas as pd
from revision_market_check_reader import Reader as Envelope,IDS,run_path,decode,need,digest
COLUMNS=('ticker','vremya','open','close','position','div')


def blob(path,expected=None):
    p=Path(path).absolute();need(p.resolve(strict=True)==p and stat.S_ISREG(p.lstat().st_mode) and p.stat().st_nlink==1,'Linked B input');fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as f:
        before=os.fstat(f.fileno());need(os.path.samestat(before,p.lstat()),'B input replacement');data=f.read();after=os.fstat(f.fileno())
    need((before.st_ino,before.st_dev,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_dev,after.st_size,after.st_mtime_ns),'B input changed during read')
    need(expected is None or digest(data)==expected,'B input SHA mismatch');return data


def market_A(root,expected,comparison,comparison_sha):
    root=Path(root).absolute();m=decode(blob(root/'manifest.json',expected));c=decode(blob(comparison,comparison_sha))
    need(c['status']=='PASS' and c['check_sha256']==expected and isinstance(c['author_sha256'],str) and len(c['author_sha256'])==64 and all(x in '0123456789abcdef' for x in c['author_sha256']),'Independent A comparison binding')
    need(m['status']=='PASS' and m['role']=='independent' and m['stage']=='A' and m['ids']==list(IDS),'A status/role/IDs');events=[decode(x) for x in blob(root/'journal.jsonl').splitlines()]
    for unit in ('run','meta124','meta125','meta126','meta128',*IDS):need([r['status'] for r in events if r['unit']==unit]==['START','SUCCESS'],'A unit journal')
    need(events[-1]['unit']=='run' and events[-1]['manifest_sha256']==expected,'A journal manifest binding')
    need(set(m['ref'])=={f'{n}:{s}' for n in (124,125,126,128) for s in ('S5','S6')} and all(type(v) is bool for v in m['ref'].values()),'A reference matrix schema')
    need(set(m['ref_reasons'])=={k for k,v in m['ref'].items() if not v} and all(isinstance(v,str) and v for v in m['ref_reasons'].values()),'A reference reasons')
    result={}
    for key in ('D','T','F'):
        name=key+'.parquet';record=m['tables'][key];data=blob(root/name,m['sha256'][name]);need(len(data)==record['bytes'],'A input length');frame=pd.read_parquet(io.BytesIO(data))
        need(len(frame)==record['rows'] and list(frame)==record['columns'] and [str(d) for d in frame.dtypes]==record['dtypes'],'A input schema');result[key]=frame
    return result,m


class Reader(Envelope):
    def __init__(self,repo,emit,A_inputs,pinned=None):
        super().__init__(repo,emit,pinned);self.A_inputs=A_inputs

    def read(self,relative,expected=None):
        need(relative in self.A_inputs and (expected is None or expected==self.A_inputs[relative]),'B source differs from A binding')
        return super().read(relative,self.A_inputs[relative])

    def book(self,i):
        need(i not in self.loaded,'Repeated B book');name=IDS[i];n=int(name[1:4]);view=self.manifest(n,name);record=view['artifacts']['positions'];relative=run_path(self.meta[n]['root'],record['path'])
        data=self.read(relative,record['sha256'])
        if relative in self.meta[n]['sha']:need(digest(data)==self.meta[n]['sha'][relative],'Positions evidence SHA')
        need(set(COLUMNS)<=set(record['columns']),'B source columns');frame=pd.read_parquet(io.BytesIO(data),columns=list(COLUMNS));need(len(frame)==record['rows'],'B positions rows')
        for c in COLUMNS:need(str(frame[c].dtype)==record['dtypes'][record['columns'].index(c)],'B source dtype')
        self.loaded.add(i);return frame
