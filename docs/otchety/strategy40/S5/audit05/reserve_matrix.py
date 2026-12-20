"""One aggregate-only diagnostic of denominators after the failed artificial test."""
from aggregate import HERE,TEMP,read,digest,FIX,decode
import os,json

PREFIX='4c95af2ee6c1f116354e3fef845f603a5461092ae9c70dd2ace5edf8867812ea'
STEM='published505_matrix_01'
FIELDS='n accepted wanted wanted_lost own_denial strict reserve_denied need_full different'.split()


def report():
    prior=read(HERE/'paths_fixtures_01.jsonl',PREFIX)
    assert decode(prior.splitlines()[-1])['event']=='ERROR'
    a,b=map(decode,read(TEMP/(STEM+'.jsonl'),FIX['matrix']).splitlines())
    assert a['event']=='START' and b['event']=='SUCCESS' and a['calls']==b['calls']==0
    file=b['files']['reserve']
    data=read(TEMP/STEM/'reserve.jsonl',file['sha'])
    header,*body=map(decode,data.splitlines())
    assert len(data)==file['bytes'] and sum(map(len,body))==file['rows']==header['rows']
    selected=[]
    for group in body:
        for record in group:
            assert len(record)==len(header['columns'])
            if record[header['columns'].index('book')]!='E_M':
                continue
            row=dict(zip(header['columns'],record))
            assert row['wanted']==row['wanted_lost']+row['own_denial']+row['strict']
            assert row['wanted'] in (0,row['n'])
            selected.append(row)
    result=[]
    def add(key,items):
        result.append(dict(group=key,**{f:sum(v[f] for v in items) for f in FIELDS}))
    for k,s,o in sorted({(x['kind'],x['state'],x['outcome']) for x in selected}):
        add([k,s,o],[x for x in selected if (x['kind'],x['state'],x['outcome'])==(k,s,o)])
    add('all',selected)
    add('fills',[x for x in selected if x['wanted']])
    add('rest',[x for x in selected if not x['wanted']])
    for f in FIELDS:
        assert result[-3][f]==result[-2][f]+result[-1][f]
        assert result[-3][f]==sum(q[f] for q in result[:-3])
    return file['sha'],result


if __name__=='__main__':
    if not __debug__:
        raise ValueError('assertions')
    file=HERE/'reserve_matrix01.jsonl'
    with file.open('x') as out:
        def log(event,**fields):
            print(json.dumps(dict(event=event,calls=0,**fields),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',source=digest((HERE/'reserve_matrix.py').read_bytes()),reader=digest((HERE/'aggregate.py').read_bytes()),
            prefix=PREFIX,publication=FIX['matrix'],table='reserve',book='E_M')
        try:
            sha,rows=report()
        except BaseException as e:
            log('ERROR',reason=repr(e)[:160])
            raise
        log('SUCCESS',sha=sha,rows=rows)
    print(digest(file.read_bytes()))
    for r in rows:
        print(r['group'],*[r[f] for f in FIELDS])
