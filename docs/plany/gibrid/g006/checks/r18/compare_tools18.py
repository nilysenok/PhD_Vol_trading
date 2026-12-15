"""Strict R18 comparisons: exact decimals, K569 bounds, and separate format notes."""
from fractions import Fraction as Q
from pathlib import Path
import csv,gzip,json,hashlib,os
from source18 import HERE,G006
from storage18 import write,checksum
AUTHOR=G006/'reserve/r18/out'
ISSUES=[];NOTES=[];COUNTS={}


def admit():
    p=HERE/'COMPARE_PERMISSION.json'
    if not p.exists():raise PermissionError('separate comparison signal')
    t=json.loads(p.read_text())
    if t.get('authorization_commit')!='2dc66f7b0':raise PermissionError('comparison signal')
    if checksum(HERE/'OWN_EVALUATION_SEAL.json.gz')!='81e27ca87b82d602233609ef2205cb6248a07bdd7d7fd26d2941bdc7f88a5f76':raise PermissionError('own evaluation freeze')


def csvrows(name):
    admit()
    if name not in ('forecasts','codes','coefficients','frozen','R18_EARLY_LEDGER','coverage','coverage_prepare','dates','decision','verdict','feature_prediction','price_diagnostics','manifest'):raise PermissionError('fixed output whitelist')
    with gzip.open(AUTHOR/(name+'.csv.gz'),'rt')as f:return list(csv.DictReader(f))


def problem(key,field,kind,a=None,b=None):ISSUES.append(dict(key=list(key)if isinstance(key,tuple)else key,field=field,kind=kind,own=str(a),author=str(b)))
def note(key,field,kind):NOTES.append(dict(key=list(key)if isinstance(key,tuple)else key,field=field,kind=kind))
def count(kind,n=1):COUNTS[kind]=COUNTS.get(kind,0)+n

def equal(a,b,key,field):
    count('exact_checks')
    if a!=b:problem(key,field,'exact',a,b)

def near(a,b,key,field,forecast=False,strict=False):
    a,b=Q(a),Q(b);tol=Q(1,10**(14 if forecast else 11))+Q(1,10**10)*abs(b)
    count('K569_checks')
    if abs(a-b)>tol:problem(key,field,'K569',a,b)
    if strict and((a>0)-(a<0))!=((b>0)-(b<0)):problem(key,field,'strict_sign',a,b)


def flag(s):
    if s in ('1','True','true',True):return True
    if s in ('0','False','false',False):return False
    if s in ('',None):return None
    raise ValueError('flag '+repr(s))

def rational(r,k):
    n,d=r.get(k+'_num',''),r.get(k+'_den','')
    if n==d=='':return None
    if not n or not d:raise ValueError('partial rational '+k)
    if int(d)<=0:raise ValueError('nonpositive denominator')
    return Q(int(n),int(d))


def certificate(row,k,key):
    st=row.get(k+'_status','');text=row.get(k,'');reason=row.get(k+'_reason','')
    lo,hi=row.get(k+'_lo',''),row.get(k+'_hi','');count('author_certificates')
    if st=='NA':
        if any(s not in ('',None)for s in (text,lo,hi))or not reason:problem(key,k,'NA_contract',(text,lo,hi),reason)
        return None
    if st not in ('exact','interval'):problem(key,k,'certificate_status',None,st);return None
    try:a,b,v=Q(lo),Q(hi),Q(text)
    except(ValueError,ZeroDivisionError):problem(key,k,'finite_decimal',None,(text,lo,hi));return None
    if a>b or not a<=v<=b:problem(key,k,'point_outside_own_interval',None,(v,a,b))
    if v!=(a+b)/2:problem(key,k,'not_exact_midpoint',None,(v,a,b))
    if(st=='exact')!=(a==b):problem(key,k,'exact_status',None,(st,a,b))
    if st=='exact'and not reason:problem(key,k,'missing_reason')
    return a,b,v


def metric(own,row,k,key,own_field=None):
    of=own_field or k;auth=certificate(row,k,key)
    count('metric_comparisons')
    if own.get(of+'_status')=='NA':
        if auth is not None:problem(key,k,'expected_NA',None,auth)
        return
    if auth is None:problem(key,k,'unexpected_NA',own.get(of),None);return
    a,b,v=auth;c,d,u=Q(own[of+'_lo']),Q(own[of+'_hi']),Q(own[of]);near(u,v,key,k)
    tol=Q(1,10**11)+Q(1,10**10)*abs(v)
    if max(c-b,a-d,Q(0))>tol:problem(key,k,'interval_distance',(c,d),(a,b))
    sign=lambda x,y:1 if x>0 else-1 if y<0 else 0 if x==y==0 else None
    if sign(a,b)!=sign(c,d):problem(key,k,'strict_interval_sign',sign(c,d),sign(a,b))


def finish(name,summary):
    label=os.environ.get('R18_COMPARE_LABEL','INITIAL')
    if label not in ('INITIAL','R1','R2'):raise PermissionError('fixed comparison label')
    write(HERE/(name+'_ISSUES_'+label+'.jsonl.gz'),ISSUES);write(HERE/(name+'_NOTES_'+label+'.jsonl.gz'),NOTES)
    result=dict(summary,counters=COUNTS,issues=len(ISSUES),notes=len(NOTES))
    write(HERE/(name+'_RESULT_'+label+'.jsonl.gz'),[result]);print(result,flush=True)
    if ISSUES:raise AssertionError(name+' differences '+str(len(ISSUES)))
