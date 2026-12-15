"""R20-E byte-only hashing. Text decoding is deliberately absent."""
import hashlib,re
COMMIT='26a2d256dd7e929f58f648a3104cf7a091c0be82'
PREFIX='docs/plany/gibrid/kartochki/'
class ScopeError(Exception):pass

def scope(refs,ids,full=True):
    if full and (len(refs)!=122 or len(ids)!=1053):raise ScopeError('coverage')
    mapping={}
    paths=set()
    for r in refs:
        p=r['path'];name=p[len(PREFIX):] if isinstance(p,str) and p.startswith(PREFIX) else ''
        if not re.fullmatch(r'K[0-9][A-Za-z0-9_.-]*\.md',name) or '..' in name:raise ScopeError('path')
        if r['commit']!=COMMIT:raise ScopeError('version')
        if not re.fullmatch('[0-9a-f]{64}',r['expected_sha256']):raise ScopeError('sha')
        if r['git_presence']!='ordinary_file' or r['reference_status']!='confirmed_metadata':raise ScopeError('unconfirmed_D')
        if r['conflicting_declared_version'] or r['actual_sha256_status']!='not_read':raise ScopeError('D_status')
        if r['reference_id'] in mapping or p in paths:raise ScopeError('duplicate_reference')
        mapping[r['reference_id']]=r;paths.add(p)
    for i in ids:
        for k in ('card_reference_id','amendment_reference_id'):
            if i[k] is not None and i[k] not in mapping:raise ScopeError('unknown_reference')
    return mapping

def hash_one(ref,metadata,open_stream):
    """metadata -> (mode,type,size); stream -> (read,finish), never yields bytes outward."""
    result={k:ref[k] for k in ('reference_id','path','commit','expected_sha256')}
    result.update(actual_sha256=None,status='unknown',reason=None)
    meta=metadata(ref['commit'],ref['path'])
    if meta is None:result['reason']='absent';return result
    mode,kind,size=meta
    if mode not in ('100644','100755') or kind!='blob':result['reason']='not_ordinary_file';return result
    if not isinstance(size,int) or size<0:result['reason']='invalid_size';return result
    h=hashlib.sha256();count=0
    read,finish=open_stream(ref['commit'],ref['path'])
    try:
        while True:
            b=read(65536)
            if not isinstance(b,bytes):raise TypeError('nonbytes')
            if not b:break
            h.update(b);count+=len(b)
    except Exception:
        finish(True);result['reason']='stream_error';return result
    rc=finish(False)
    if rc!=0:result['reason']='blob_return_code';return result
    if count!=size:result['reason']='incomplete_stream';return result
    result['actual_sha256']=h.hexdigest()
    if result['actual_sha256']!=ref['expected_sha256']:result['reason']='sha_mismatch'
    else:result['status']='verified_document_version'
    return result

def evaluate(refs,ids,metadata,open_stream,full=True):
    scope(refs,ids,full) # Scope guard precedes any tree/blob request.
    checked=[hash_one(r,metadata,open_stream) for r in refs]
    lookup={r['reference_id']:r for r in checked};out=[]
    for i in ids:
        row={k:i[k] for k in ('ordinal','n','pravilo','card_reference_id','amendment_reference_id')}
        for kind in ('card','amendment'):
            rid=i[kind+'_reference_id']
            row[kind+'_status']='no_recorded_amendment' if rid is None and kind=='amendment' else ('unknown' if rid is None else lookup[rid]['status'])
            row[kind+'_reason']=None if rid is None else lookup[rid]['reason']
        out.append(row)
    return checked,out
