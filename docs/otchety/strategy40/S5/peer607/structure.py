"""Static schema validation and unique keys for the S6-07 inventory."""
import csv
import hashlib
import io
from .ledger import ALL,EXPECTED,SCHEMA

HEADERS='c106dadbd59bc5e53fe6c799c35831897d1b23f44a2f5e706c512fde0eacf069'


def docs(raw,pin):
    assert hashlib.sha256(raw).hexdigest()==pin
    for line in raw.decode('utf-8').splitlines():
        if line.startswith('| ') and line.endswith(' |'):
            name,identity,cols=line[2:-2].split(' | ')
            if name in ALL:
                yield name,identity,cols


def headers(raw):
    order={}
    count=0
    for key,modes,fields in docs(raw,HEADERS):
        count+=1
        if 'matrix_01' not in modes.split(', '):
            continue
        cols=fields.split()
        assert key not in order and cols and '∅' not in cols and len(cols)==len(set(cols))
        order[key]=cols
    assert count==52 and set(order)==ALL
    return order


def axes(raw,columns):
    keys={}
    for name,value,_ in docs(raw,SCHEMA):
        assert name not in keys
        fields=value.replace(',','').replace('ключ ','').split()
        if fields[0] in ('means','state','trades'):
            fields=keys[fields[0]]+[f for f in fields[1:] if f!='и']
        assert set(fields)<=set(columns[name]) and len(fields)==len(set(fields))
        keys[name]=fields
    assert set(keys)==ALL
    return keys


def decode(raw,order,fields,rows):
    """Input is a buffer already authenticated by the caller."""
    source=csv.reader(io.StringIO(raw.decode('utf-8'),newline=''),strict=True)
    assert next(source)==order
    index={}
    for values in source:
        assert len(values)==len(order)
        row=dict(zip(order,values))
        tag=tuple(row[k] for k in fields)
        assert tag not in index
        index[tag]=row
    assert len(index)==rows
    return index


def decode_all(blobs,meta,labels,keys):
    assert set(blobs)==set(meta)==set(labels)==set(keys)==ALL
    for k,item in meta.items():
        assert type(item['rows']) is int and item['rows']>=0
        assert item['rows']==EXPECTED.get(k,item['rows'])
        assert len(blobs[k])==item['bytes'] and hashlib.sha256(blobs[k]).hexdigest()==item['sha']
    return {k:decode(b,labels[k],keys[k],meta[k]['rows']) for k,b in blobs.items()}
