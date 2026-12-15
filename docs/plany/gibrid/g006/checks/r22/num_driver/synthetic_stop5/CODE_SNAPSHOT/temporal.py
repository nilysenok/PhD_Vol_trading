"""Own artificial temporal prefix. Historical loader remains behind the gate."""
from pathlib import Path
from datetime import date,timedelta
from fractions import Fraction as F
import gzip
import hashlib
import json
from bootstrap import Stop

NAMES='AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
BLOCKS=[('2015Q1',date(2015,1,1),date(2015,4,1)),
        ('2015Q2',date(2015,4,1),date(2015,4,3))]
END=date(2015,4,2)


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'


def artificial(day):
    if day in {date(2015,1,3),date(2015,1,4)}:
        return {}
    result={}
    for i,name in enumerate(NAMES):
        if name=='MGNT' and day.toordinal()%23==0:
            continue
        value=float(F(5+(i*3+day.toordinal())%17,2**18))
        if name=='PHOR' and day==date(2015,2,1):
            value=float('nan')
        if name=='MOEX' and day==date(2015,2,15):
            value=0.
        if name=='IRAO' and day==date(2015,1,20):
            value=1.
        result[name]=value
    return result


def build_prefix(path):
    path=Path(path)
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as stream:
            day=date(2014,1,1)
            while day<=END:
                stream.write(canonical(dict(date=day.isoformat(),values={k:v.hex() for k,v in artificial(day).items()})))
                day+=timedelta(days=1)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ArtificialSource:
    artificial=True
    def __init__(self,path,expected):
        path=Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise Stop('synthetic prefix SHA differs')
        self.data={};self.receipts=[]
        with gzip.open(path,'rt') as stream:
            for line in stream:
                row=json.loads(line);day=date.fromisoformat(row['date'])
                if day in self.data or not date(2014,1,1)<=day<=END:
                    raise Stop('synthetic prefix date/key differs')
                if day!=date(2014,1,1)+timedelta(days=len(self.data)) or not isinstance(row['values'],dict):
                    raise Stop('synthetic prefix order/type differs')
                if not set(row['values']).issubset(NAMES):
                    raise Stop('extra synthetic input name')
                for value in row['values'].values():
                    if not isinstance(value,str) or float.fromhex(value).hex()!=value:
                        raise Stop('noncanonical synthetic input value')
                self.data[day]=row['values']
        if len(self.data)!=457:
            raise Stop('synthetic prefix completeness differs')

    def values(self,day,query,stop):
        if not date(2014,1,1)<=day<query or not day<stop or day>END:
            raise Stop('temporal input violates strict prefix')
        # Lookup and conversion occur only after every boundary above.
        raw=self.data[day]
        self.receipts.append((day.isoformat(),query.isoformat(),stop.isoformat(),len(raw)))
        return {k:float.fromhex(v) for k,v in raw.items()}
