"""Fixed two-call role dispatch. This command launches generated pairs only."""
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys

from r05_adapter import HERE, PROJECT, SOURCE, FINANCE, fingerprints, require
from r05_replay import ROLES, TEMP, bindings, emit, sha
from r05_restore import restore, metadata118
from r05_projection import pinned
from r05_check import pins1734
from wave05_fixture import generate
from wave05_review import compare, validate
from wave05_store import (PLAN, REF, Role, GIB, checked_bytes, digest, parse_entry, packed,
                          directory_sync)
from c104_provenance import source_closure
from c131_generated import _descriptors


def freeze():
    refs = bindings()
    files = [Path(__file__).resolve(), HERE/'CHECK_PROTOCOL.md', HERE.parent/'R_1734_01.jsonl',
             SOURCE/'c131_generated_descriptors.json', HERE.parent/'R_RESTORE.md',
             HERE/'CTRL_PROTOCOL.md', HERE/'RATE_PROTOCOL.md']
    for path in source_closure(files, [HERE, SOURCE, FINANCE]):
        refs['files'][str(path.relative_to(PROJECT.parent))] = sha(path)
    refs['interpreter'] = sys.executable
    refs['aux'] = pins1734()
    return refs


def inventory(root):
    require(root.resolve()==root and root.is_dir() and TEMP in root.parents,'root')
    files = {}
    seen = set()
    for p in root.rglob('*'):
        require(not p.is_symlink(),'link')
        if not p.is_file():
            require(p.is_dir(),'not regular')
            continue
        st = p.stat()
        require(st.st_nlink==1 and st.st_ino not in seen,'inode')
        seen.add(st.st_ino)
        files[str(p.relative_to(root))] = digest(checked_bytes(p))
    return files


def dispatch(session, price, selected, old, spec, descriptors, gate, log):
    role = session.role
    gate()
    session.guard()
    require(not session.starts and parse_entry(checked_bytes(session.boot))['status']=='START',
            'unopened BOOT required')
    source, _ = metadata118(old,role,spec['pins118'])
    require(source['control_descriptors']==descriptors==_descriptors()
            and (source.get('synthetic') is True)==(session.mode!='R'), 'control or scope')
    history = list(map(parse_entry, pinned(old,'lifecycle.jsonl',spec['pins118'][1]).splitlines()))
    success, = [e for e in history if e['name']==REF and e['status']=='SUCCESS']
    views,fx = restore(price,selected,old,role,**spec)
    gate()
    session.inputs(dict(run_id=session.uid,role=role,inputs=fx,descriptors=descriptors,
                        reference=dict(manifest=success['manifest'],sha256=success['manifest_sha256'])))
    impl = importlib.import_module('c118_'+('independent_' if role=='independent' else '')+'pipeline')
    for name in PLAN:
        def call():
            emit(log,'CALL', start=session.starts[-1], csv=session.prefix[session.registry])
            # Both callbacks are built lazily inside the corresponding START.
            return impl.callbacks(*views[:3], descriptors)[name]()
        session.attempt(name,call,impl.score_result,gate)
    require(fingerprints(views)==fx,'input mutation')
    gate()
    session.finish()


def run_role(root,mode,role,evidence,gate,locations,log):
    require(root.resolve()==root and TEMP in root.parents and root.name==role,'role output')
    need = 3 if role=='author' else 2
    require(shutil.disk_usage(TEMP).free > need*GIB+16*1024**2,'space')
    gate()
    root.mkdir(exist_ok=False)
    directory_sync(root.parent)
    session = Role(root,mode,role,evidence)
    try:
        emit(log,'BOOT',role=role,run_id=session.uid,boot=sha(session.boot))
        session.probe()
        price,aux,old,spec,descriptors = locations(session)
        dispatch(session,price,aux,old,spec,descriptors,gate,log)
        _,_,summary = validate(root,session.meta)
        files = inventory(root)
        session.b.check()
        gate()
        emit(log,'PUBLISHED',role=role,meta=session.meta,files=files,summary=summary,
             charged=session.b.charged,logical=session.b.logical,observed=session.b.observed)
    except BaseException as exc:
        if not session.closed:
            session.aborted(exc)
        raise


def audit(root, log):
    events = list(map(parse_entry,checked_bytes(log).splitlines()))
    mode = events[0]['mode']
    require(mode in ('positive','cash') and events[0]['name']==root.name,'scope')
    published = [e for e in events if e['status']=='PUBLISHED']
    require([e['role'] for e in published]==list(ROLES),'two independent roles needed')
    folders,metadata,refs,writers = [],[],[],[]
    for role, pub in zip(ROLES,published):
        folder = root/role
        require(inventory(folder)==pub['files'] and pub['meta']['role']==role
                and pub['meta']['mode']==mode and pub['charged']<GIB, 'publication')
        folders.append(folder)
        metadata.append(pub['meta'])
        oracle = root/'generated'/role
        refs.append(oracle/'C118')
        writers.append(oracle/'writer')
    return compare(folders, metadata, refs, writers)


def run(root,mode):
    before = freeze()
    root.mkdir(exist_ok=False,parents=True)
    log = root/'wave.jsonl'
    emit(log,'START',mode=mode,name=root.name,sources=before)
    try:
        specs = {}
        for role in ROLES:
            emit(log,'SETUP_START',role=role)
            specs[role] = generate(root/'generated',role,mode)
            emit(log,'SETUP_DONE',role=role,inputs=specs[role])
        for role in ROLES:
            oracle = root/'generated'/role
            spec = specs[role]

            def gate():
                require(mode in ('cash','positive') and root.parent==TEMP and root.resolve()==root
                        and root.name.startswith('sample05_') and oracle.resolve()==oracle, 'generated only')

            def locations(session):
                gate()
                require(session.mode==mode and session.role==role,'mode')
                return oracle/'M10',oracle/'1734',oracle/'C118',spec,_descriptors()
            evidence = dict(method=digest(packed(before)), inputs=spec, generated=True)
            run_role(root/role,mode,role,evidence,gate,locations,log)
        result = audit(root,log)
        require(freeze()==before,'code drift')
    except BaseException as exc:
        emit(log,'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR',reason=repr(exc))
        raise
    emit(log,'SUCCESS',result=result)
    return result


def verify(root,mode):
    log = root/'wave.jsonl'
    events = list(map(parse_entry,checked_bytes(log).splitlines()))
    require([r['status'] for r in events]==['START']+['SETUP_START','SETUP_DONE']*2+
            ['BOOT','CALL','CALL','PUBLISHED']*2+['SUCCESS'] and events[0]['mode']==mode
            and events[0]['sources']==freeze(),'proof')
    result = audit(root,log)
    require(result==events[-1]['result'],'comparison changed')
    return result


if __name__ == '__main__':
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    action,mode,version = sys.argv[1:]
    require(action in ('run','verify') and mode in ('positive','cash') and
            re.fullmatch('[0-9]{2}',version) and TEMP.resolve()==TEMP,'generated pair only')
    out = TEMP/('sample05_'+mode+'_'+version)
    result = (run if action=='run' else verify)(out,mode)
    print(sha(out/'wave.jsonl'), result['ref'])
