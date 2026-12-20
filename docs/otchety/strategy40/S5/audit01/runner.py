"""Approved descriptive study after a failed ordinal agreement and successful identity check."""
from pathlib import Path
import os
import shutil
import signal
import sys
import time
import numpy as np
from control05_scores import emit
from study import runner as old
from study.source import SYNTH,ROLES,fixture
from study.measure import measure,compare
from candidate.admission import Grant
from candidate.storage import require,checked_bytes,digest,parse_entry,TEMP,HERE,MIB,NAMES,BASE,directory_sync
from key02 import supplement as extra
from key01.link import DT,fingerprint,RANK

HOME = HERE/'audit01'
TEST = '760212a6e8d9b69cefcc977cb1b7b335edbebd9459fc3380db52454afdfcff08'
GO2 = 'c0e221357161a98645c1b1693528fc2c776292b8439e49927eb86b7cdaeceb41'
SUPPLEMENT = '8d32f922274d1d9448f979e981de02e4f54fd474ab76b11e478a54f16d12bbd8'
SAMPLES = dict(num='01',cash='d428d26e16460e0ca9d5092779914df3f062d59020c982521b5c9a5225339d2d',
               positive='10dc1ae379c7acc8a121945a74c2f8450d03e03956b70e70aaf1a8589a9a25e9')


def binding():
    return dict(audit={p.name:digest(checked_bytes(p)) for p in [HOME/'METHOD.md',*HOME.glob('*.py')]},
                study=old.binding(),supplement=extra.code())


def packet(pin,witness):
    return dict(round='S501',review='audit01',decision='GO',calls=0,mode='R',study=pin,prior=extra.PAIR,
        error=extra.FAILURE,diag=extra.DIAG,proof=extra.PROOF,extra=SUPPLEMENT,extra_go=GO2,
        code=binding(),runs=extra.RUNS,counters=[9499,11109],count_sha=extra.COUNTS,
        strict_order='FAIL',advance=False,witness=witness)


def origin(mode,num):
    if mode=='R':
        return old.journal(mode,num)
    tag = 'audit05_'+mode+'_'+num
    return HOME/(tag+'.jsonl'),TEMP/tag


def validate(mode,num,pin,before):
    log,root = origin(mode,num)
    rows = extra.load(log,pin)
    records = {q['role']:q['files'] for q in rows if q['event']=='PUBLISHED'}
    require(list(records)==list(ROLES) and rows[0]['event']=='START' and
            rows[0]['mode']==mode and rows[0]['code']==before and rows[-1]['event']=='SUCCESS' and
            all(r['calls']==0 for r in rows) and rows[-1]['advance'] is False
            and set(rows[-1]['maximum'])==old.TABLES and max(rows[-1]['maximum'].values())<=2.e-12,
            'audit synthetic receipts')
    old.verify_files(root,records)


def permissions(pin):
    permission, = extra.load(HOME/'act01.json',pin)
    data,h = old.grant('01')
    require(data['runs']==extra.RUNS and data['pair']==SUPPLEMENT and data['witness']==SAMPLES,
            'study act')
    proof = permission['witness']
    require(set(proof)==set(SYNTH) and permission==packet(h,proof),'audit act')
    for mode in SYNTH:
        validate(mode,'01',proof[mode],permission['code'])
    return data,h


def maps(mode):
    real = mode=='R'
    if real:
        approval = extra.decision(GO2)
        start,event,end = extra.load(HERE/'key02/supplement02.jsonl',SUPPLEMENT)
        require(start['approval']==approval and start['pin']==GO2 and start['event']=='START' and
                end['event']=='SUCCESS' and event['event']=='CASE' and event['mode']==mode and
                not end['advance'] and all(q['calls']==0 for q in (start,event,end)),'supplement')
    else:
        start,_,cash,pos,end = extra.load(HERE/'key02/synth02.jsonl',TEST)
        require(start['code']==extra.code() and end['event']=='SUCCESS','sample maps')
        event = cash if mode=='cash' else pos
    out = event['result']
    require(out['advance'] is False and out['strict_order']==('FAIL' if real else 'PASS')
            and all(len(out['roles'][r])==17 for r in ROLES),'ordinal verdict')
    results = out['links']
    stamps = extra.preliminary(mode)
    require({k:v['diagnostic'] for k,v in results.items()}==stamps,'forensics')
    root = TEMP/('key05_supplement_02' if real else 'key05_synth_02')/mode
    extra.confirm(root,results)
    return root,results


def bound(iterator,role,root,links):
    def check(label,col,tables):
        item = links[label]
        raw = checked_bytes(root/(label+'.i32'))
        require(len(raw)==12*len(tables['trades'])==12*item['rows'] and digest(raw)==item['sha256']
                and fingerprint(tables['trades'])==item['keys'],'key identity')
        data = np.frombuffer(raw,dtype=DT).reshape((-1,3))
        keys = tables[RANK].trade_id.to_numpy(int)
        require(np.array_equal(data[:,0],tables['trades'].trade_id.to_numpy(int)) and
                np.array_equal(data[keys,col],tables[RANK]['rank'].to_numpy(int)) and
                np.array_equal(data[np.argsort(data[:,col]),0],keys),'original rank replay')
    for k in NAMES:
        tables,score = next(iterator)
        check(k,1+ROLES.index(role),tables)
        if k in (BASE,'E_REF'):
            check('size_'+role,1 if k==BASE else 2,tables)
        yield tables,score
    require(next(iterator,None) is None,'unregistered policy')


def run(mode,num,approval=None):
    real = mode=='R'
    require(num=='01' and (real and approval or mode in SYNTH and not approval),'scope')
    log,root = origin(mode,num)
    require(not os.path.lexists(log) and not os.path.lexists(root) and TEMP.resolve()==TEMP,'new output')
    before = binding()
    study,pin = permissions(approval) if real else (None,SYNTH[mode])
    reserve = (1024 if real else 256)*MIB
    start = time.monotonic()
    emit(log,'START',code=before,mode=mode,num=num,pin=pin,approval=study,permit=approval,
         maps=SUPPLEMENT if real else TEST,bound=old.MAXIMUM,reserve=reserve,advance=False)
    try:
        if real:
            grants = {r:Grant(r,'01',old.CHECK) for r in ROLES}
        folder,links = maps(mode)
        require(shutil.disk_usage(TEMP).free>old.MAXIMUM+reserve,'reserve')
        root.mkdir()
        directory_sync(TEMP)
        used = MIB
        out,files = {},{}
        for role in ROLES:
            def step(book):
                require(old.code()==before['study'] and
                        (not real or digest(checked_bytes(HOME/'act01.json'))==approval and
                         old.grant(num)==(study,pin)),'permission drift')
                emit(log,'STEP',role=role,book=book)
            step('input')
            meta,iterator = old.publication(study,grants,role) if real else fixture(mode,role)
            out[role] = measure(role,mode,meta,bound(iterator,role,folder,links),step)
            used,files[role] = old.write(root,root/role,out[role],used,reserve)
            emit(log,'PUBLISHED',role=role,files=files[role],charged=used)
        peak = compare(*out.values())
        old.verify_files(root,files)
        if real:
            require(permissions(approval)==(study,pin),'approval drift')
            for role in ROLES:
                old.publication(study,grants,role)
        else:
            witness,_ = old.journal(mode,'01')
            require(digest(checked_bytes(witness))==SAMPLES[mode],'study proof')
            old.validate(witness,mode,'01',before['study'])
            rows = extra.load(witness,SAMPLES[mode])
            saved = {v['role']:v['files'] for v in rows if v['event']=='PUBLISHED'}
            require(all(saved[r][key]['sha256']==files[r][key]['sha256']
                        for r in ROLES for key in old.TABLES),'study changed')
            for role in ROLES:
                fixture(mode,role)
        require((folder,links)==maps(mode) and before==binding() and log.stat().st_size<MIB//2,'drift')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=type(e).__name__)
        raise
    emit(log,'SUCCESS',maximum=peak,charged=used,seconds=time.monotonic()-start,
         strict_order='FAIL' if real else 'PASS',advance=False)
    print(mode,max(peak.values()),digest(checked_bytes(log)),flush=True)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
