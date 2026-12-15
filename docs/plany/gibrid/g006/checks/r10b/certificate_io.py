"""Independent strict v1 certificate decoder. Functions do not choose a path."""
import json
import re
from dataclasses import dataclass
from fractions import Fraction
import numpy as np
from aggregate import Bounds
NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
FIELDS=('C_H','C_M','C_Z','V_missing','V_bit','U_bit')


def integer(value):
    if not isinstance(value,str) or not re.fullmatch(r'-?(0|[1-9][0-9]*)',value):raise ValueError('Canonical decimal-string integer required')
    return int(value)


def rational(value):
    if not isinstance(value,dict) or set(value)!= {'numerator','denominator'}:raise ValueError('Fraction schema')
    n,d=integer(value['numerator']),integer(value['denominator'])
    if d<=0:raise ValueError('Positive denominator required')
    return Fraction(n,d)


def pair(value):
    if not isinstance(value,list) or len(value)!=2:raise ValueError('Interval pair schema')
    return Bounds(rational(value[0]),rational(value[1]))


def _unique(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Duplicate JSON object key')
        result[key]=value
    return result


def code(value,actions):
    j=integer(value)
    if not 0<=j<actions:raise ValueError('Action index outside complete inventory')
    return j


@dataclass(frozen=True)
class Cell:
    partition: str
    key: tuple
    n: int
    power: int
    lo: np.ndarray
    hi: np.ndarray
    upper_code: int
    possible_codes: tuple
    exact_code: object

    def interval(self,j):
        factor=Fraction(1,1<<self.power) if self.power>=0 else Fraction(1<<(-self.power))
        return Bounds(int(self.lo[j])*factor,int(self.hi[j])*factor)


def decode(payload,actions):
    obj=json.loads(payload,object_pairs_hook=_unique,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite JSON number')))
    if type(obj.get('version')) is not int or obj['version']!=1:raise ValueError('Version1 required')
    if obj.get('integer_encoding')!='decimal-string':raise ValueError('Integer encoding')
    if set(obj['bounds'])!=set(FIELDS):raise ValueError('Exactly six registered bounds required')
    bounds={key:pair(obj['bounds'][key]) for key in FIELDS};cells={}
    for row in obj['witness']['cells']:
        partition=row['partition'];key=row['key']
        if partition not in ['H','M','Z'] or not isinstance(key,list) or len(key)!={'H':2,'M':3,'Z':4}[partition]:raise ValueError('Cell key schema')
        if key[0] not in NAMES:raise ValueError('Unknown security')
        q=integer(key[1]);rest=tuple(integer(x) for x in key[2:]);key=(key[0],q,*rest)
        if q not in [1,2,3,4] or any(x not in [0,1] for x in rest):raise ValueError('Quarter/bit key')
        n,power=integer(row['n']),integer(row['power'])
        if n<0:raise ValueError('Negative cell count')
        lo=np.array([integer(x) for x in row['lo']],object);hi=np.array([integer(x) for x in row['hi']],object)
        if lo.shape!=hi.shape or lo.shape!=(actions,) or not np.all(lo<=hi):raise ValueError('All actions required in each cell')
        if n==0 and (np.any(lo!=0) or np.any(hi!=0)):raise ValueError('Empty cell must have exact zero sums')
        if partition=='Z' and n and rest[0]==1 and rest[1]!=0:raise ValueError('Z must be zero under missingness')
        upper=code(row['upper_code'],actions)
        possible=tuple(code(x,actions) for x in row['possible_codes'])
        if possible!=tuple(sorted(set(possible))):raise ValueError('Possible codes ordered without duplicates')
        exact=None if row['exact_code'] is None else code(row['exact_code'],actions)
        identity=(partition,key)
        if identity in cells:raise ValueError('Duplicate semantic cell key')
        cells[identity]=Cell(partition,key,n,power,lo,hi,upper,possible,exact)
    return obj,bounds,cells


def check_witness(cell):
    # Multiplication by a common positive dyadic scale preserves all orderings.
    j=int(np.argmin(cell.hi))
    if cell.upper_code!=j:raise ValueError('Upper witness must be first minimal upper endpoint')
    possible=tuple(k for k in range(len(cell.lo)) if cell.lo[k]<=cell.hi[j])
    if cell.possible_codes!=possible:raise ValueError('Possible-minimizer set is incomplete or enlarged')
    if cell.exact_code is not None:
        k=cell.exact_code
        proven=all(cell.hi[k]<cell.lo[t] if t<k else cell.hi[k]<=cell.lo[t] for t in range(len(cell.lo)) if t!=k)
        if not proven:raise ValueError('Exact index not proven, including earliest-tie order')
    return True
