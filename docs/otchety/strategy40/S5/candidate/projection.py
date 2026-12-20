"""Pure C105-to-conditional adapter, no disk entry points for markets."""
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from fractions import Fraction as Q
import hashlib
from importlib.util import spec_from_file_location, module_from_spec
import math

import numpy as np
import pandas as pd

from conditional.schedule05 import Bar
from r05_adapter import HERE, PAPERS, START, END, check_prices, require

GUARD = HERE.parent/'S6/units01.py'
GUARD_ID = '91e8b237db74fd4f3db6a71ea951023ebe939a204269b5ff953891d910105191'
AT = datetime(2015,1,20)
FIELDS = ('open','high','low','close')


def verifier():
    require(GUARD.resolve()==GUARD and hashlib.sha256(GUARD.read_bytes()).hexdigest()==GUARD_ID,
            'unit guard pin')
    spec = spec_from_file_location('s5_guard',GUARD)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.verify_sources()
    return module.verify_selected


def rational(paper,stamp,value,volume=False):
    """Exact decimal representation of an input quote before the share action."""
    number = str(float(value))
    require(math.isfinite(value) and float(number)==value and
            (value>=0 if volume else value>0),'raw quote')
    raw = Q(number)
    if paper=='IRAO' and stamp>=AT:
        return raw*100 if volume else raw/100
    return raw


def coefficient(paper,stamp,value,volume=False):
    if not math.isfinite(value) or value<0 or (not volume and value==0):
        raise ValueError('raw unit domain')
    decimal = Decimal(repr(float(value)))
    if float(decimal)!=value:
        raise ValueError('unrepresentable amount')
    sign, digits, exponent = decimal.as_tuple()
    if stamp.date().isoformat()>='2015-01-20' and paper=='IRAO':
        exponent += 2 if volume else -2
    numerator = int(''.join(map(str,digits)))*(-1 if sign else 1)
    return Q(numerator*10**max(exponent,0),10**max(-exponent,0))


@dataclass
class Panel:
    days: dict
    sources: dict
    required: dict
    markets: dict
    report: dict
    role: str

    def rows(self,day):
        """Return at most one fixed session in exact units. No later bars via this API."""
        require(START.date()<=day<=END.date(),'conditional date')
        convert = rational if self.role=='author' else coefficient
        result = []
        for p,(left,right) in self.days.get(day,{}).items():
            fields = self.sources[p]
            ban = self.required[p]
            axes = self.markets[p]
            for i in range(left,right):
                ts = fields['vremya'][i]
                if ts.weekday()>4 or not 10<=ts.hour<19 or ts.minute%10 or ts.second or ts.microsecond:
                    continue
                op,hi,lo,cl = [convert(p,ts,fields[k][i]) for k in FIELDS]
                v = convert(p,ts,fields['volume'][i],True)
                require(0<lo<=min(op,cl)<=max(op,cl)<=hi,'exact OHLC')
                for k,price in zip(FIELDS,(op,hi,lo,cl)):
                    binary = float(axes[k][i])
                    require(abs(float(price)-binary)<=math.ulp(binary),'binary scale drift')
                result.append(Bar(p,ts,op,hi,lo,cl,v,bool(ban[i])))
        return result


def build(views,role):
    """Preconditions on the same quoted instrument and full time axes in both contracts."""
    require(role in ('author','independent'),'role')
    full,_,_,inputs = views
    raw,norm = inputs['original_raw'],inputs['normalized_raw']
    check_prices(raw)
    check_prices(norm)
    report = verifier()(inputs)
    sources,markets,flags,indices = {},{},{},{}
    for p,r in raw.groupby('ticker',sort=False):
        frame = full['bary'][p]
        n = norm.loc[r.index]
        for k in ['vremya',*FIELDS,'volume']:
            require(np.array_equal(n[k].to_numpy(),frame[k].to_numpy()),'basis differs '+k)
        times = pd.DatetimeIndex(r.vremya)
        require(not times.nanosecond.any(),'submicrosecond bar')
        sources[p] = {k:r[k].to_numpy() for k in (*FIELDS,'volume')}
        sources[p]['vremya'] = times.to_pydatetime()
        markets[p] = {k:frame[k].to_numpy() for k in FIELDS}
        flags[p] = frame.zapret_div.to_numpy()
        days,start = np.unique(times.normalize().to_numpy(),return_index=True)
        for day,i,j in zip(days,start,[*start[1:],len(r)]):
            indices.setdefault(pd.Timestamp(day).date(),{})[p]=(int(i),int(j))
    require(set(sources)==set(PAPERS),'incomplete')
    return Panel(indices,sources,flags,markets,report,role)
