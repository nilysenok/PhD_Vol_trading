"""Deterministic compressed output, wide exact fits and typed query roundtrip."""
import csv,gzip,hashlib,io,json,struct
from fractions import Fraction as Q
from constants import RULES,ESTIMATES
from numeric import I
from exports import serialize
from model import Fit


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()


def write(path,rows,columns=None):
    rows=list(rows);fields=columns or list(dict.fromkeys(k for r in rows for k in r))
    if not fields:raise ValueError('explicit schema for empty table')
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as zipped:
            with io.TextIOWrapper(zipped,newline='') as text:
                writer=csv.DictWriter(text,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def read(path):
    with gzip.open(path,'rt',newline='') as f:return list(csv.DictReader(f))


def json_gz(path,obj):
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as f:f.write(json.dumps(obj,indent=2).encode())


def exact_fields(f):
    values={'C_train':f.C,'qbar':f.qbar,'Varb':f.varb,'Varz':f.varz}
    for key,n in (('xbar',3),('beta0_',2),('betaR_',3),('betaJ_',4),('gamma_',3)):
        seq=f.centers[:3] if key=='xbar' and f.ready else getattr(f,key.rstrip('_'),None)
        for j in range(n):values[key+str(j)]=seq[j] if seq is not None else None
    values['zbar']=f.centers[3] if f.ready else None
    return values


def encode_fit(f,block):
    out=dict(branch=f.branch,block=block,h=22,ticker=f.ticker,cut=f.cut,n=f.n,n_dates=f.dates,
             n_zero_Y=f.n_zero,ready=f.ready,last_s=f.last_s,last_tp=f.last_tp,
             last_s_reason='' if f.last_s else 'no_history',last_tp_reason='' if f.last_tp else 'no_history',
             train_keys_sha256=f.keys_sha,moments_sha256=f.moments_sha)
    for key,value in exact_fields(f).items():
        out[key+'_num']=str(value.numerator) if value is not None else ''
        out[key+'_den']=str(value.denominator) if value is not None else ''
        out.update(serialize({key:I.of(value) if value is not None else None,'reason':'cold_n_lt22' if value is None else ''}))
    for j,key in enumerate(('rank0','rankR','rankJ','rankOLS')):out[key]=f.ranks[j] if f.ready else ''
    for key in ('beta0','betaR','betaJ','gamma'):
        out.update(serialize({'normal_'+key+'_error':I.of(0) if f.ready else None,'reason':'cold_n_lt22' if not f.ready else ''}))
    return out


def decode_fit(r):
    f=Fit(r['branch'],r['ticker'],r['cut'],int(r['n']),int(r['n_dates']),r['ready']=='True',
          last_s=r['last_s'],last_tp=r['last_tp'],n_zero=int(r['n_zero_Y']),keys_sha=r['train_keys_sha256'],moments_sha=r['moments_sha256'])
    if not f.ready:return f
    exact=lambda key:Q(int(r[key+'_num']),int(r[key+'_den']))
    f.C=exact('C_train');f.qbar=exact('qbar');f.varb=exact('Varb');f.varz=exact('Varz')
    f.centers=tuple(exact('xbar'+str(j)) for j in range(3))+(exact('zbar'),)
    for attr,n in (('beta0',2),('betaR',3),('betaJ',4),('gamma',3)):
        setattr(f,attr,tuple(exact(attr+'_'+str(j)) for j in range(n)))
    f.ranks=tuple(int(r[key]) for key in ('rank0','rankR','rankJ','rankOLS'))
    return f


def encode_prediction(row):
    out={k:v for k,v in row.items() if not k.startswith('_')}
    for key in ('x0','z','z_next','zhat','eta','eta_zero','eta_sign','next_equal','var_z_positive','var_b_positive','beta_z_zero'):
        value=row[key]
        out[key+'_na_reason']=('not_ready_T' if key in ('z','z_next','zhat','eta','eta_zero','eta_sign','next_equal') and not row['ready_T'] else 'cold_n_lt22') if value is None else ''
    out['d_na_reason']='not_ready_T' if not row['d'] else ''
    for key in ('zhat','eta'):
        value=row['_'+key]
        out[key+'_num']=str(value.numerator) if value is not None else ''
        out[key+'_den']=str(value.denominator) if value is not None else ''
    return out


def decode_predictions(records):
    boolean=('ready_T','ready_meta','active','var_z_positive','var_b_positive','beta_z_zero','identity_checked','eta_zero','next_equal')
    floating=('B','XP','T','x0','x1','b','z','z_next','zhat','eta',*RULES,*('mu_'+k for k in ESTIMATES))
    out=[]
    for r in records:
        row=dict(r);row['h']=int(r['h']);row['eta_sign']=int(r['eta_sign']) if r['eta_sign'] else None
        for key in boolean:
            if r[key] not in ('True','False',''):raise ValueError('invalid boolean')
            row[key]={'True':True,'False':False,'':None}[r[key]]
        for key in floating:row[key]=float(r[key]) if r[key] else None
        for key in ('zhat','eta'):row['_'+key]=Q(int(r[key+'_num']),int(r[key+'_den'])) if r[key+'_num'] else None
        out.append(row)
    return out


def frozen(branch,block,rows):
    stream=''.join(json.dumps([r['branch'],r['block'],22,r['ticker'],r['s']],separators=(',',':'))+'\n' for r in rows)
    index_sha=hashlib.sha256(stream.encode()).hexdigest()
    return [dict(branch=branch,block=block,h=22,rule=field,rows=len(rows),index_sha256=index_sha,
                 sha256=hashlib.sha256(b''.join(struct.pack('<d',r[field]) for r in rows)).hexdigest())
            for field in (*RULES,*('mu_'+k for k in ESTIMATES))]
