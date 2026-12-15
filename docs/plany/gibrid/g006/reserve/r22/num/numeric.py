"""Exact portable intervals and canonical records; no source/data access."""
from fractions import Fraction as F
import hashlib, json, math, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'fast'),str(ROOT)]
import mpmath as mp
from real import real, evaluate, rn_interval, NumericalStop, PRECISIONS

def canonical(x):
    return (json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()

def digest(x): return hashlib.sha256(canonical(x)).hexdigest()

def endpoint(t):
    sign,m,e,bits=t
    if bits<0: raise NumericalStop('nonfinite endpoint')
    return F((-1 if sign else 1)*m)*(F(2)**e)

def fraction(q):
    q=F(q);return f'{q.numerator}/{q.denominator}'

def interval(x):
    lo,hi=map(endpoint,x._mpi_)
    assert lo<=hi
    return {'lo':fraction(lo),'hi':fraction(hi)}

def parse(x):
    assert set(x)=={'lo','hi'}
    vals=[]
    for key in ('lo','hi'):
        q=F(x[key]);assert fraction(q)==x[key];vals.append(q)
    assert vals[0]<=vals[1]
    return vals

def exact(q):
    q=fraction(q);return {'lo':q,'hi':q}

def enclosure(x,precision=96,cache=None):
    assert precision in PRECISIONS
    mp.iv.dps=precision
    return interval(evaluate(real(x),cache))

def iv(q):
    q=F(q);return mp.iv.mpf(q.numerator)/q.denominator

def rn_proof(value,saved):
    assert math.isfinite(saved)
    lo,hi=parse(value)
    # Singleton exact midpoint, verified rationally, permits ties-to-even.
    if lo==hi:
        choice=float(lo)
        candidates=[math.nextafter(choice,-math.inf),choice,math.nextafter(choice,math.inf)]
        for a,b in zip(candidates,candidates[1:]):
            if math.isfinite(a) and math.isfinite(b) and lo==(F.from_float(a)+F.from_float(b))/2:
                assert choice==saved
                return {'method':'rational_tie_even','left':a.hex(),'right':b.hex(),
                        'midpoint':fraction(lo),'chosen':saved.hex(),'saved':saved.hex()}
    if float(lo)==float(hi)==saved:
        return {'method':'enclosure','saved':saved.hex()}
    raise NumericalStop('RN64 enclosure/tie unresolved')

def upper_pass(value):
    return parse(value)[1]<=F(1,10**12)

def validate_dates(s,cut,raw,role):
    from datetime import date,timedelta
    assert role in ('author','independent')
    before=(date.fromisoformat(s)-timedelta(days=1)).isoformat()
    assert cut<=s
    assert raw==(before if role=='author' else cut)
    return {'source_cut':before,'fit_cut':cut,'raw_source_cut':raw}

def certified_enclosures(values,saved):
    assert len(values)==len(saved)
    for precision in PRECISIONS:
        try:
            cache={}
            enc=[enclosure(x,precision,cache) for x in values]
            proofs=[rn_proof(i,v) for i,v in zip(enc,saved)]
            return enc,proofs,precision
        except NumericalStop:pass
    raise NumericalStop('saved mu RN64 unresolved through 768 digits')
