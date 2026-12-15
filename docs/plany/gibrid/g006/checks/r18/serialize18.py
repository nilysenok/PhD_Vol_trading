"""Deterministic small gzip exports with exact finite-decimal certificates."""
import csv,gzip,hashlib,io,json
from fractions import Fraction as Q
from numeric import Expression as E
from export18 import metric

KEY=('branch','block','h','kind','rule','ticker','estimate')
CERT={'point','lo','hi','status','reason'}


def flatten(values):
    out={}
    for key,value in values.items():
        if isinstance(value,dict)and CERT<=set(value):
            for k,v in value.items():out[key if k=='point'else key+'_'+k]=v
        elif isinstance(value,(Q,E)):
            for k,v in metric(value).items():out[key if k=='point'else key+'_'+k]=v
        elif value is None:
            reason=values.get('reason')or'missing_by_definition'
            for k,v in metric(reason=reason).items():out[key if k=='point'else key+'_'+k]=v
        elif isinstance(value,(str,int,bool)):out[key]=value
        else:raise TypeError('unregistered/unbounded metric '+key+': '+type(value).__name__)
    return out


def rows(records):
    out=[]
    for r in records:
        a=dict(zip(KEY,r['key']));a.update(flatten(r['values']))
        a.update(attempts=r['attempts'],repeat=r['repeat']);out.append(a)
    return out


def csv_gzip(path,records):
    """Caller chooses an allowed fixed path; never follows manifest paths."""
    cols=list(dict.fromkeys(k for r in records for k in r))
    buff=io.StringIO(newline='');w=csv.DictWriter(buff,fieldnames=cols,lineterminator='\n')
    w.writeheader();w.writerows(records);data=buff.getvalue().encode('utf-8')
    with open(path,'xb')as handle:
        with gzip.GzipFile(fileobj=handle,filename='',mode='wb',mtime=0)as stream:stream.write(data)
    return hashlib.sha256(data).hexdigest()


def seal(branch,block,name,queries,values):
    if len(queries)!=len(values):raise ValueError('key/value count')
    import numpy as np
    h=hashlib.sha256()
    for q in queries:
        key=[branch,block,22,q['ticker'],q['s']]
        h.update((json.dumps(key,ensure_ascii=True,separators=(',',':'))+'\n').encode('ascii'))
    array=np.asarray(values,dtype='<f8')
    if not np.isfinite(array).all():raise ValueError('nonfinite seal')
    return dict(branch=branch,block=block,h=22,rule=name,rows=len(queries),
                index_sha256=h.hexdigest(),sha256=hashlib.sha256(array.tobytes(order='C')).hexdigest())
