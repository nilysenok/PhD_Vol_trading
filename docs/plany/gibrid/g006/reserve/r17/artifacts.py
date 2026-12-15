"""Deterministic compressed artifacts; no dataset loaders or implicit reads."""
import csv,gzip,hashlib,io,json,struct
from pathlib import Path
from fractions import Fraction as Q
from model import Fit,RULES


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def write(path,rows,columns=None):
    rows=list(rows)
    if path.exists():raise FileExistsError(path)
    fields=columns or list(dict.fromkeys(k for r in rows for k in r))
    if not fields:raise ValueError('explicit schema needed for empty table')
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as zipped:
            with io.TextIOWrapper(zipped,newline='') as text:
                writer=csv.DictWriter(text,fieldnames=fields)
                writer.writeheader();writer.writerows(rows)


def read(path):
    with gzip.open(path,'rt',newline='') as f:return list(csv.DictReader(f))


def encode_prediction(r):
    out={k:v for k,v in r.items() if not k.startswith('_')}
    for key in ('bhat','eta'):
        value=r['_'+key]
        out[key+'_num']=str(value.numerator) if value is not None else ''
        out[key+'_den']=str(value.denominator) if value is not None else ''
    return out


def decode_predictions(records):
    ints=('h','eta_sign');bools=('ready_T','ready_meta','var_b_positive','eta_zero','beta_b_zero','active','identity_checked')
    floats=('B','XP','T','x0','x1','b','bhat','eta','mu0','mu1','muE',*RULES)
    out=[]
    for r in records:
        row=dict(r)
        for k in ints:row[k]=int(r[k]) if r[k] else None
        for k in bools:
            if r[k] not in ('True','False',''):raise ValueError('bad boolean artifact')
            row[k]={'True':True,'False':False,'':None}[r[k]]
        for k in floats:row[k]=float(r[k]) if r[k] else None
        for k in ('bhat','eta'):
            row['_'+k]=Q(int(r[k+'_num']),int(r[k+'_den'])) if r[k+'_num'] else None
        out.append(row)
    return out


def decode_fit(r):
    f=Fit(r['branch'],r['ticker'],r['cut'],int(r['n']),int(r['n_dates']),r['ready']=='1')
    f.last_s=r['last_s'];f.last_tp=r['last_tp']
    if not f.ready:return f
    exact=lambda k:Q(int(r[k+'_num']),int(r[k+'_den']))
    f.C=exact('C');f.var_b=exact('var_b');f.qbar=exact('qbar');f.bbar=exact('bbar')
    f.xbar=tuple(exact('xbar'+str(j)) for j in range(2))
    f.beta0=tuple(exact('beta0_'+str(j)) for j in range(2))
    f.beta1=tuple(exact('beta1_'+str(j)) for j in range(3))
    f.gamma=tuple(exact('gamma'+str(j)) for j in range(2))
    f.ranks=tuple(map(int,r['ranks'].split('/')))
    return f


def frozen(branch,block,rows):
    records=[]
    index=''.join(json.dumps([r[k] for k in ('branch','block','h','ticker','s')],separators=(',',':'))+'\n' for r in rows)
    index_sha=hashlib.sha256(index.encode()).hexdigest()
    for field in (*RULES,'mu0','mu1','muE'):
        values=b''.join(struct.pack('<d',r[field]) for r in rows)
        records.append(dict(branch=branch,block=block,h=22,rule=field,rows=len(rows),
                            kind='policy' if field in RULES else 'internal_mean',
                            sha256=hashlib.sha256(values).hexdigest(),index_sha256=index_sha))
    return records


def json_gz(path,obj):
    if path.exists():raise FileExistsError(path)
    with gzip.open(path,'xb') as f:f.write(json.dumps(obj,indent=2).encode())
