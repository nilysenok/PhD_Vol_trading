"""One pre-authorized R role. No import-time I/O on historical inputs."""
import os
from pathlib import Path
import re
import resource
import sys
import time
import traceback

from envelope import HERE, KRUGI, TEMP, PROJECT, ROLES, require, sha
from forecast import GIB, META, journal
from rupture import room, strict_clone
from r_inputs import (DIAP, PINS, nominal, selected, bars_panel, assemble, fingerprints, signed)
from publication import WaveBudget, Session, binding, ALL
from bridge import PIN, context, dispatch, complete
from c104_artifacts import directory_sync
from c110_stage import control_descriptors
from c131_budget import checked_bytes, parse_entry
from c131_generated import _descriptors
from c131_stage import packed

COORD = HERE.parents[1]
AUX_RECEIPT = '7bf2eea0cc4db27d72258b9cbd05dc80ec553125cbb96a6fa7185b3c9d2d66c6'
AUX_PINS = ('d6f2695a01c9ad52298620f739152c3dc73fabb09b05aceec80f188f8cb41ae8',)*2


def request(role, attempt, proof_sha):
    require(role in ROLES and re.fullmatch('[0-9]{2}',attempt) and attempt!='00','scope')
    require(re.fullmatch('[a-f0-9]{64}',proof_sha),'proof SHA')
    return dict(decision='GO',round='C131',role=role,attempt=attempt,proof_sha256=proof_sha,
                out='data/run/strategy40/S6/C131_'+role+'_'+attempt,calls=8,cutoff='2021-12-30')


def decision(raw, role, attempt, proof_sha):
    item = parse_entry(raw)
    expected = request(role,attempt,proof_sha)
    require(item==expected and all(type(item[k]) is type(v) for k,v in expected.items()),'not authorized')
    return item


def check_published(folder,role,pin):
    log = list(map(parse_entry,checked_bytes(folder/'run.jsonl').splitlines()))
    require(log[0]['event']=='START' and log[-1]['event']=='SUCCESS' and log[0]['role']==role
            and log[0]['proof']==pin,'missing prior success')
    published, = [e for e in log if e['event']=='PUBLISHED']
    require(published['role']==role and published['binding']==binding(folder/role)
            and [e['start']['name'] for e in log if e['event']=='CALL']==list(ALL),'prior binding')
    return published


def check_approval(role,attempt,proof):
    from acceptance import verify_proof
    require(role in ROLES and re.fullmatch('[0-9]{2}',attempt) and attempt!='00','role/version')
    require(proof.parent==HERE and re.fullmatch('check[0-9]{2}[.]jsonl',proof.name),'fixed CHECK path')
    path = COORD/f'C131_{role}_{attempt}.json'
    raw = checked_bytes(path)
    proof_sha = sha(checked_bytes(proof))
    authority = decision(raw,role,attempt,proof_sha)
    out = PROJECT/authority['out']
    require(out.parent==TEMP and out.resolve()==out and not os.path.lexists(out),'new output only')
    receipt = list(map(parse_entry,signed(COORD/'R_1734_01.jsonl',AUX_RECEIPT).splitlines()))
    require([e['event'] for e in receipt]==['START','PASS'] and
            (receipt[-1]['inputs_sha256'],receipt[-1]['manifest_sha256'])==AUX_PINS,'1734 pins')
    if role=='independent':
        check_published(TEMP/f'C131_author_{attempt}','author',proof_sha)
    elif (TEMP/f'C131_independent_{attempt}').exists():
        raise ValueError('inverted order')
    verify_proof(proof)
    require(sha(checked_bytes(proof))==proof_sha and checked_bytes(path)==raw,'approval changed')
    return authority,path,sha(raw),out


def history_inputs(sess,go,pin,proof):
    meta, role = sess.meta, sess.role
    grant = meta['approval']
    require(sess.kind=='R' and not sess.closed and not sess.starts and not meta['synthetic']
            and sess.b.root==PROJECT/grant['out']/role and
            go==COORD/('C131_'+role+'_'+grant['attempt']+'.json'),'unapproved R context')
    require(decision(signed(go,pin),role,grant['attempt'],sha(checked_bytes(proof)))==grant,
            'approval drift before ETL')
    log = parse_entry(checked_bytes(sess.boot))
    require(log['role']==role and log['run_id']==sess.uid and log['attempt_id']=='BOOT'
            and log['status']=='START' and log['provenance_sha256']==sess.h,'missing BOOT')
    sess.b.check()
    legacy = DIAP/'data/run'/f'diap_c118_{role}_01'/'selected'
    aux = selected(DIAP/'data/run/diap_s5_1734_R_independent_01',AUX_PINS)
    steps,proof,seal = nominal(legacy,role,PINS[role],aux['rate'])
    descriptors = control_descriptors()
    require(descriptors==proof['control_descriptors']==_descriptors(),'355 or 1401 changed')
    raw = bars_panel(DIAP/'moex_discovery/data/final_v6/candles_10m/stocks')
    views = assemble(raw,aux,steps)
    fx = fingerprints(views)
    for k,v in fx.items():
        if isinstance(v,dict):
            require(set(proof[k])==set(v),'selected inventory')
            for name,value in v.items():
                require(proof[k][name]==value,'selected input mismatch '+name)
        else:
            require(proof[k]==v,'market mismatch '+k)
    return views,fx,seal,descriptors


def probe(b):
    # Same volume and budget. A separate tree, never part of a role's selected archive.
    src,dst = b.root/'probe.bin',b.root/'clone.bin'
    data = bytes(range(256))*256
    b.write(src,data)
    with b.operation(META+len(data),META+len(data),len(data)):
        strict_clone(src,b.destination(dst))
        directory_sync(b.root)
        require(checked_bytes(src)==checked_bytes(dst)==data and
                not os.path.samestat(src.stat(),dst.stat()),'same-volume clone')


def run(role,attempt,proof):
    authority,go,pin,out = check_approval(role,attempt,proof)
    before = context()
    start = time.monotonic()
    require(room(TEMP)>(3 if role=='author' else 2)*GIB+10*META,'insufficient reserve')
    out.mkdir()
    directory_sync(TEMP)
    with (out/'run.jsonl').open('xb') as f:
        emit = journal(f)
        emit('START',role=role,attempt=attempt,proof=authority['proof_sha256'],go=pin,
             sources=sha(packed(before)))
        directory_sync(out)
        sess = None
        try:
            target = out/role
            target.mkdir()
            directory_sync(out)
            b = WaveBudget(target,role,PIN)
            probe(b)
            meta = dict(role=role,kind='R',synthetic=False,approval=authority,approval_sha=pin,
                        source_pins=PINS[role],aux_pins=AUX_PINS,context_sha=sha(packed(before)),
                        descriptors=_descriptors())
            signed(go,pin)
            sess = Session(b,meta)
            emit('BOOT',role=role,run=sess.uid,boot=sha(checked_bytes(sess.boot)))
            views,fx,seal,descriptors = history_inputs(sess,go,pin,proof)
            signed(go,pin)
            require(context()==before,'environment changed before CTRL')
            def guard(event,**values):
                signed(go,pin)
                b.check()
                emit(event,**values)
            dispatch(sess,views,descriptors,seal,
                     dict(inputs=fx,approved=role,source_pins=list(PINS[role])),guard)
            del views
            complete(b,'R',role,emit)
            require(context()==before,'source changed after analysis')
            signed(go,pin)
            signed(proof,authority['proof_sha256'])
            b.check()
            emit('SUCCESS',role=role,elapsed=time.monotonic()-start,
                 charged=b.charged,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except BaseException as e:
            try:
                if sess is not None and not sess.closed:
                    sess.aborted(e)
            finally:
                emit('INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',role=role,
                     error=repr(e),trace=traceback.format_exc()[-1200:])
            raise


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],Path(sys.argv[3]).absolute())
