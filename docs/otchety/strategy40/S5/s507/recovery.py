"""CHECK02 fixes module discovery only. Bind the failed collection and prove the prior text."""
from s507.storage import checked_bytes,digest,require,parse_entry,HERE

FOLDER=HERE/'s507'
ZERO='e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
STOP='3e8d138f2def27e1c79c26293eb24edd4bb5ca315a094ddfa17264c3f7e61372'
FORMER={
    'check.py':'aa599be8520a5fdccac456214556e48ce7956379c34de14d3e288550487e8165',
    'admission.py':'229de8d604762a3b9d4ac2a8a9e20fecefc8a4ab47248acd4fb81b759e65cd44',
    'test_admission_s507.py':'38ad441cd7f392fec7097c798bd2ca2abb188087e4ec05bfd3103e9fc25aebfb',
    'test_check_s507.py':'cd77c6059faa16457a7663251db90666d201978c3c5a6891c248e15e8a9f0234',
}
PREFIX='S5/s507/'
ADDED=('recovery.py','test_recovery_s507.py','ENTRY02.md','__init__.py','check01.jsonl')
EXPECTED={PREFIX+'__init__.py':ZERO,PREFIX+'check01.jsonl':STOP}


def original(name,data):
    if name=='check.py':
        data=data.replace(b'from s507 import recovery\n',b'')
        data=data.replace(b"require(num=='02'",b"require(num=='01'")
        data=data.replace(b",stop=recovery.STOP,package=recovery.ZERO",b"")
        data=data.replace(b"    old_step=expected()\n    old_step.pop('stop')\n    old_step.pop('package')\n"
                          b"    origins=recovery.bind(old_step,pins)\n",b"")
        data=data.replace(b",prior_check=origins",b"")
        data=data.replace(b"    paths.extend(HERE.parent/k for k in recovery.EXPECTED if k.endswith('.jsonl'))\n",b"")
    else:
        data=data.replace(b'check02.jsonl',b'check01.jsonl')
        if name=='test_check_s507.py':
            data=data.replace(b"check.run('02')",b"check.run('01')")
    require(digest(data)==FORMER[name],'uncertified delta '+name)
    return data


def stopped(data,expected):
    require(digest(data)==STOP,'previous CHECK SHA')
    events=[parse_entry(q) for q in data.splitlines()]
    require([e['status'] for e in events]==['START','BOUND','TEST','ERROR']
            and all(type(e['calls_R']) is int and e['calls_R']==0 for e in events),'prior order')
    start,bound,test,stop=events
    require(start['mode']=='SYNTHETIC' and start['version']=='01'
            and start['expected']==expected,'changed previous pins')
    output=test['output']
    require(test['exit']==2 and test['test']=='pytest' and digest(output.encode())==test['digest']
            and 'import file mismatch' in output and all(k+'/test_groups_s507.py' in output
            for k in ('s507','audit07')) and stop['reason']=="ValueError('tests')",'different error')
    return bound['sources']


def bind(expected,pins):
    require(EXPECTED.items()<=pins.items() and checked_bytes(FOLDER/'__init__.py')==b'','package bytes')
    sources=stopped(checked_bytes(FOLDER/'check01.jsonl'),expected)
    earlier=pins.copy()
    for name in ADDED:
        del earlier[PREFIX+name]
    for name in FORMER:
        raw=checked_bytes(FOLDER/name)
        require(digest(raw)==pins[PREFIX+name],'changed wrapper')
        earlier[PREFIX+name]=digest(original(name,raw))
    require(earlier==sources['files'],'nontechnical changes')
    return dict(stop=STOP,package=ZERO,old=FORMER,events=4,exit=2)
