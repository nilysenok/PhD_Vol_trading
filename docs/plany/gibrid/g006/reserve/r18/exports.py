"""Typed scalar exports: exact midpoint of original decimal certificate."""
from numeric import I


def serialize(data):
    out={};reason=data.get('reason','undefined')
    for key,value in data.items():
        if isinstance(value,I):
            out[key]=value.export();out[key+'_lo'],out[key+'_hi']=value.bounds()
            exact=value.lo==value.hi
            out[key+'_status']='exact' if exact else 'interval'
            out[key+'_reason']='zero' if exact and value.lo==0 else 'terminating_rational' if exact else ''
        elif value is None:
            out[key]='';out[key+'_lo']='';out[key+'_hi']=''
            out[key+'_status']='NA';out[key+'_reason']=reason
        else:out[key]=value
    return out
