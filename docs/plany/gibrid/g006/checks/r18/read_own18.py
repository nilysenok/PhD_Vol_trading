"""Decode only already frozen independent R18 files, never author outputs."""
import gzip,json
from fractions import Fraction as Q
from model import Fit
from source18 import HERE


def load(p):
    with gzip.open(p,'rt')as f:return [json.loads(line)for line in f]


def queries(branch,block):
    rr=load(HERE/'own'/(branch+'_'+block+'_predictions.jsonl.gz'))
    for r in rr:
        a=r['answer']
        for k in ('z','z_next','zhat','eta','varz'):
            if a[k]is not None:a[k]=Q(a[k])
        if r['zbar']is not None:r['zbar']=Q(r['zbar'])
    return rr


def models(branch,block):
    result={}
    for r in load(HERE/'own'/(branch+'_'+block+'_fits.jsonl.gz')):
        a=r['fit']
        for k in ('C','qbar','varb','varz'):
            if a[k]is not None:a[k]=Q(a[k])
        for k in ('avg','beta0','betaR','betaJ','gamma','normal_errors'):
            if a[k]is not None:a[k]=tuple(Q(v)for v in a[k])
        if a['ranks']is not None:a['ranks']=tuple(a['ranks'])
        result[r['ticker']]=Fit(**a)
    return result
