"""Independent comparisons: certified signs/endpoints separate from printed decimals."""
from fractions import Fraction as Q
from decimal import Decimal
from numeric import binary

issues=[]
format_notes=[]

def problem(key,field,kind,own=None,author=None):
    issues.append(dict(key=list(key)if isinstance(key,tuple)else key,field=field,kind=kind,own=str(own),author=str(author)))

def equal(a,b,key,field):
    if a!=b:problem(key,field,'exact',a,b)

def near(a,b,key,field,forecast=False):
    a,b=float(Q(a))if isinstance(a,str)else float(a),float(Q(b))if isinstance(b,str)else float(b);tol=(1e-14 if forecast else 1e-11)+1e-10*abs(b)
    if abs(a-b)>tol:problem(key,field,'tolerance',a,b)

def scalar(expected,row,field,key,strict=True):
    text=row.get(field,'')
    if expected is None:
        if text!='':problem(key,field,'expected_NA',None,text)
        return
    if text=='':problem(key,field,'unexpected_NA',expected,None);return
    if isinstance(expected,dict):
        a,b=Q(expected['lo']),Q(expected['hi']);value=expected['value'];sgn=expected['sign']
    else:
        value=expected;a=b=Q(expected);sgn=(a>0)-(a<0)
    v=Q(text);near(value,v,key,field)
    if row.get(field+'_lo','')!='':
        lo,hi=Q(row[field+'_lo']),Q(row[field+'_hi'])
        if lo>hi:problem(key,field,'reversed_interval',lo,hi);return
        e=Decimal(text).as_tuple().exponent
        unit=Q(10**e)if e>=0 else Q(1,10**(-e))
        if v+unit/2<lo or v-unit/2>hi:
            format_notes.append(dict(key=key,field=field,kind='last_decimal_rounding_not_certified'))
        tol=Q(1,10**11)+Q(1,10**10)*abs(v)
        if max(lo-v,v-hi,Q(0))>tol:problem(key,field,'display_outside_K569_interval_tolerance',v,(lo,hi))
        if max(a-hi,lo-b,Q(0))>tol:problem(key,field,'interval_distance',(a,b),(lo,hi))
        ss=1 if lo>0 else -1 if hi<0 else 0 if lo==hi==0 else None
        if strict and ss!=sgn:problem(key,field,'strict_sign',sgn,ss)
    elif strict and (v>0)-(v<0)!=sgn:problem(key,field,'strict_sign',sgn,(v>0)-(v<0))

def flag(s):
    if s in ('1','True','true'):return True
    if s in ('0','False','false'):return False
    raise ValueError('flag '+repr(s))

def rational(row,name):
    a,b=row.get(name+'_num',''),row.get(name+'_den','')
    if a==b=='':return None
    if not a or not b:raise ValueError('incomplete rational '+name)
    return Q(int(a),int(b))
