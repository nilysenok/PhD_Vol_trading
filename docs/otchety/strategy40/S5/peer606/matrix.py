"""One approved S606_sample_matrix_02 review, 39 sealed CSVs under a new START."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from .invariants import require, same_keys
from .packet import decode, Seal
from .reconcile import audit
from .record import receipt
from .universe import TABLES

HERE=Path(__file__).resolve().parent
S6=HERE.parents[1]/'S6/study06'
DIRECTORY=HERE.parents[4]/'data/run/strategy40/S6/S606_sample_matrix_02'
GRANT={
    'totals02.jsonl':('483ee44a2','0f04079c2efa768886dd141c25331d9b00f7bdb359a289a4186fee837158e08c'),
    'METHOD.md':('551b47574','dab8bbb0305ec99bc6fca8be159f6609d1f64cedf80333f5d808db989e0b852c'),
    'PROTOCOL.md':('c79e04897','1ad71e262a54bd711391fa7d18eb054654062aab1b6f0ebf31f6d8a334fe62e9'),
    'UNITS.md':('bdd04ff86','a784afe5bb208f728d6c4b3f6d86241204d21bd21ff7fb8901f398947fa96159'),
    'HEADERS.md':('9d4f26861','8ccaeef54eb8680af030cff3e2b1d565a78d0cc2605ce3208ed06a5c5bb168d8'),
}
ENGINE=('charges','decide','invariants','ledger','links','masks','matrix','packet','periods',
        'reconcile','record','selection','universe','verify_grids','weights')
CODE=(*(name+'.py' for name in ENGINE),'PLAN.md','RESOLUTION.md','MATRIX.md')


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    require(path==path.resolve() and path.is_file() and path.stat().st_nlink==1,
            'file',path.name)
    return path.read_bytes()


def versioned(path,rev):
    name = str(path.relative_to(HERE.parents[4]))
    b = subprocess.check_output(['git','show',rev+':'+name],cwd=HERE)
    require(b==read(path),'source drift',name)
    return b


def program():
    return {f:digest(versioned(HERE/f,'HEAD')) for f in CODE}


def grants():
    docs = {f:versioned(S6/f,r) for f,(r,_) in GRANT.items()}
    require(all(digest(raw)==GRANT[f][1] for f,raw in docs.items()),'study document')
    return docs['totals02.jsonl']


def pairs(entries):
    require(len(dict(entries))==len(entries),'duplicate key')
    return dict(entries)


def seals(raw):
    rows = [json.loads(line,object_pairs_hook=pairs) for line in raw.splitlines()]
    require(rows[0]['event']=='START' and rows[-1]['event']=='PASS' and
            rows[0]['calls']==rows[-1]['calls']==0,'synthetic receipt')
    sealed, = (r for r in rows if r['event']=='SEALED')
    require(sealed==rows[-2] and sealed['label']=='matrix_01','scope')
    meta, = (r for r in rows if r['event']=='CONFIRMED' and r['label']==sealed['label'])
    headers, files = meta['headers'], sealed['files']
    same_keys(files,TABLES,'signed packet')
    same_keys(headers,TABLES,'headers')
    require(meta['files']==39 and sum(f['rows'] for f in files.values())==69048,
            'packet size')
    for k,hdr in headers.items():
        require(isinstance(hdr,list) and set(TABLES[k].split())<=set(hdr),k,'key columns')
    return {k:Seal(s['sha'],s['rows'],tuple(headers[k]),s['bytes']) for k,s in files.items()}


def run():
    initial = program()
    def work():
        bindings=seals(grants())
        tables=decode({f:read(DIRECTORY/(f+'.csv')) for f in bindings},bindings)
        result=audit(tables,None)
        require(program()==initial and seals(grants())==bindings,'changed during review')
        return dict(**result,files={k:s.digest for k,s in bindings.items()})
    return receipt(HERE/'matrix01.jsonl',
                   {**initial,**{f:d for f,(_,d) in GRANT.items()}},
                   dict(label='matrix_01',folder=DIRECTORY.name,files=39,rows=69048),work)


if __name__=='__main__':
    require(len(sys.argv)==2 and sys.argv[1]=='01','only 01')
    print(run())
