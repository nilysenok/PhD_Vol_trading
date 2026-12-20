"""Parquet metadata only. Both inputs are immutable synthetic publications."""
from collections import Counter
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq

from s506.forecast import HOME,SOURCES,BIND,ROLES,TEMP,NAMES,inspect,freeze,method
from s506.forecast import checked_bytes,digest,packed,inventory,parse_entry,require,emit,pins

STOP='7dc4fbed8b4370141152a2daed1204ac9e9f9f5702b0da1c6513645e11f9a484'


def footer(blob):
    f=pq.ParquetFile(pa.BufferReader(blob))
    schema=f.schema_arrow
    meta=json.loads(schema.metadata[b'pandas'])
    pandas={q['field_name']:[q['pandas_type'],q['numpy_type']] for q in meta['columns']}
    fields=[]
    for i,field in enumerate(schema):
        q=f.schema.column(i)
        require(q.name==field.name and q.name in pandas,'nonflat schema')
        fields.append([field.name,str(field.type),field.nullable,q.physical_type,
                       str(q.logical_type),q.converted_type,*pandas[field.name]])
    require(len(fields)==f.metadata.num_columns==len(pandas),'unexpected field layout')
    return f.metadata.num_rows,fields


def scan(source,role,schemas):
    root=TEMP/('candidate506_'+source)
    require(source in SOURCES and role in ROLES and root.resolve()==root,'scope')
    raw=checked_bytes(root/'wave.jsonl')
    require(digest(raw)==SOURCES[source],'publication proof')
    rows=[parse_entry(b) for b in raw.splitlines()]
    mode=source.split('_')[0]
    require(len(rows)==62 and rows[0]['sources']==freeze() and rows[0]['mode']==mode and
            rows[-1]['status']=='SUCCESS','status')
    if mode=='matrix':
        require(rows[0]['matrix02']==method() and digest(packed(method()))==BIND,'matrix method')
    j=1+30*ROLES.index(role)
    entries=rows[j:j+30]
    base=root/role
    require(all(e['role']==role for e in entries) and entries[-1]['files']==inventory(base),'inventory')
    views,_=inspect(base,mode,role,entries[1]['proof'],entries[3:-1])
    panel={}
    for name in NAMES:
        for kind,info in sorted(views[name]['artifacts'].items()):
            blob=checked_bytes(base/'selected'/info['path'])
            require(digest(blob)==info['sha256'],'table digest')
            n,fields=footer(blob)
            require(n==info['rows'] and [x[0] for x in fields]==info['columns'],'manifest columns')
            index=digest(packed(fields))
            require(schemas.setdefault(index,fields)==fields,'schema index')
            panel[name+'/'+kind]=dict(sha=info['sha256'],rows=n,schema=index,empty=n==0)
    require(len(panel)==288,'expected 288')
    return panel


def differences(left,right):
    out=[]
    for i in range(max(len(left),len(right))):
        x=left[i] if i<len(left) else None
        y=right[i] if i<len(right) else None
        if x!=y:
            out.append((i,x,y))
    return out


def run():
    log=HOME/'schema01.jsonl'
    require(not os.path.lexists(log),'fresh journal')
    code=lambda:{k:digest(checked_bytes(HOME/k)) for k in ('inspect06.py','test_inspect_s506.py','forecast.py')}
    fixed=code()
    emit(log,'START',code=fixed,sources=SOURCES,prior=STOP,method=BIND,
         columns=['name','arrow','nullable','physical','logical','converted','pandas','numpy'])
    counts={}
    try:
        prior=checked_bytes(HOME/'estimate01.jsonl')
        start,end=map(parse_entry,prior.splitlines())
        require(digest(prior)==STOP and start['code']==pins() and start['sources']==SOURCES and
                end['event']=='ERROR' and end['calls']==0,'prior stop')
        for role in ROLES:
            schemas={}
            a,b=(scan(s,role,schemas) for s in SOURCES)
            require(a.keys()==b.keys(),'addresses')
            diff={}
            states=Counter()
            for k in a:
                states[str(int(a[k]['empty']))+str(int(b[k]['empty']))]+=1
                x,y=schemas[a[k]['schema']],schemas[b[k]['schema']]
                if x!=y:
                    diff[k]=dict(order=[v[0] for v in x]==[v[0] for v in y],
                                 fields=differences(x,y))
            counts[role]=dict(total=len(a),groups=dict(states),changed=len(diff),
                              order=sum(not r['order'] for r in diff.values()))
            emit(log,'FOOTERS',role=role,schemas=schemas,matrix=a,positive=b,differences=diff)
            print(role,counts[role],flush=True)
        require(fixed==code(),'source drift')
    except BaseException as e:
        emit(log,'ERROR',reason=repr(e)[:500])
        raise
    emit(log,'SUCCESS',counts=counts)
    print(digest(checked_bytes(log)))


if __name__=='__main__':
    run()
