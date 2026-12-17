"""Fixed DEV study domain and immutable native metadata projection only."""
from dataclasses import dataclass
import calendar
import numpy as np

NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
START=np.datetime64('2014-06-09','D');ENDS={'full':'2016-12-31','T2019':'2018-12-31'}
INVALID_KEY=(int(np.datetime64('2015-01-20','D').astype(int)),NAMES.index('IRAO'))
POLICY='DYN842_DATED_VALID_POSITIVE_JUNE09_IRAO_KEY_RETAINED_V1'


def day(value):
    a=np.asarray(value)
    if a.dtype.kind!='M' or a.shape or np.isnat(a):raise ValueError('842_DATE_SCALAR')
    d=a.astype('datetime64[D]')
    if a!=d:raise ValueError('842_NONMIDNIGHT_DATE')
    return int(d.astype(int))


def schedule():
    out={}
    for tag,year in [('full',2016),('T2019',2018)]:
        blocks=[(f'{y}Q{q}',y,3*q-2,3*q) for y in range(2015,year) for q in (1,2,3,4)]+[(str(year),year,1,12)]
        for block,y,first,last in blocks:
            cut=np.datetime64(f'{y:04d}-{first:02d}-01','D')
            end=np.datetime64(f'{y:04d}-{last:02d}-{calendar.monthrange(y,last)[1]:02d}','D')
            for h in (1,5,22):out[f'{tag}_{block}_{h}']=dict(tag=tag,block=block,h=h,cut=cut,end=end)
    return out


@dataclass(frozen=True)
class Native:
    key: str
    s: np.ndarray
    names: tuple
    tag: str
    block: str
    h: int
    cut: np.datetime64
    end: np.datetime64


def native(packet,key):
    """Only these two payload fields; remaining metadata comes from fixed key."""
    if key not in schedule():raise ValueError('842_NATIVE54_SCOPE')
    info=schedule()[key];names=tuple(packet['names']);raw=np.asarray(packet['query_s'])
    if names!=NAMES or raw.ndim!=1 or raw.dtype.kind!='M' or np.isnat(raw).any():raise ValueError('842_NATIVE_SCHEMA')
    s=raw.astype('datetime64[D]')
    if not np.array_equal(s,raw) or (s[1:]<=s[:-1]).any() or (s<info['cut']).any() or (s>info['end']).any():
        raise ValueError('842_NATIVE_CLOCK')
    s=s.copy();s.setflags(write=False)
    return Native(key,s,names,**info)
