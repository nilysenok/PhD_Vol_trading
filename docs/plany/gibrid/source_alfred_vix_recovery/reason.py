"""Bounded structured error details; no repr/headers or credential propagation."""
import re

def trace(error):
    underlying=getattr(error,'reason',error)
    kind=type(underlying).__module__+'.'+type(underlying).__name__
    value=getattr(underlying,'errno',None)
    value=value if type(value) is int else None
    message=str(underlying)
    # Strip userinfo and whole credential-bearing fields before truncation.
    message=re.sub(r'(https?://)[^\s/@]+@',r'\1[REDACTED]@',message,flags=re.I)
    message=re.sub(r'\b(authorization|proxy-authorization|cookie|set-cookie)\s*[:=][^\r\n]*',
        r'\1=[REDACTED]',message,flags=re.I)
    message=re.sub(r'\b(password|token|secret|api[_-]?key)\s*[:=]\s*[^;\r\n,&]+',
        r'\1=[REDACTED]',message,flags=re.I)
    message=re.sub(r'[\x00-\x1f\x7f-\x9f]',' ',message)
    return dict(reason_type=kind,reason_errno=value,reason_detail=message[:300])
