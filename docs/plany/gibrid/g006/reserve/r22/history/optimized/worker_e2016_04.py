"""Authorized S only: one separately admitted early branch per process."""
import argparse
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
import time
import traceback
from resources04 import resources

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent
BASE, FAST = HISTORY.parent, HISTORY.parent/'fast'
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(FAST))
sys.path.insert(0, str(HISTORY))
sys.path.insert(0, str(HERE))
import real
import model
import pandas as pd
import pyarrow
from adapter import load_history, ENDS
from history_flow_opt import HistoricalFlow
from history_sink import HistoricalSink


def write(path, value):
    with path.open('x') as out:
        json.dump(value, out, indent=2, ensure_ascii=False)


def verify_code(path):
    path = path.resolve()
    if path.parent != HERE:
        raise PermissionError('own historical code lock required')
    raw = path.read_bytes()
    lock = json.loads(raw)
    groups = [(HERE, lock['files']), (FAST, lock['fast']), (BASE, lock['common']),
              (HISTORY, lock['history'])]
    for folder, entries in groups:
        for name, sha in entries.items():
            if re.fullmatch('[a-zA-Z0-9_]+[.]py', name) is None:
                raise ValueError('only code filenames')
            file = folder/name
            if file.is_symlink() or hashlib.sha256(file.read_bytes()).hexdigest() != sha:
                raise ValueError('code changed '+name)
    return hashlib.sha256(raw).hexdigest()


def verify_registered_cache():
    card04 = BASE.parent/'R22_S_CACHE04.md'
    if hashlib.sha256(card04.read_bytes()).hexdigest() != '95ab56f3128aa8767ad686bec0e7de121e4a320b66f2e8b79322253f43ae65a7':
        raise PermissionError('distinct E2016-04 registration changed')
    frozen04 = (HERE/'E2016_04_ADAPTER_FREEZE.json').read_bytes()
    if hashlib.sha256(frozen04).hexdigest() != 'ce8e9be1801922dc26f2ef57f707c9f23d36ca40d1599bf976a48abbdb51b559':
        raise PermissionError('E2016-04 adapter freeze changed')
    data04 = json.loads(frozen04)
    for name,digest in data04['adapter_identical_to_E2018'].items():
        if hashlib.sha256((HISTORY/name).read_bytes()).hexdigest() != digest:
            raise PermissionError('adapter changed '+name)
    for name,digest in data04['cache_core'].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest() != digest:
            raise PermissionError('cache core changed '+name)
    card = BASE.parent/'R22_S_CACHE.md'
    if hashlib.sha256(card.read_bytes()).hexdigest() != '294942b203b516561cef9fc626dcceb3ebf628f1b042a2a0e2c7332dc3f019b5':
        raise PermissionError('cache registration changed')
    payload = (HERE/'CACHE_FREEZE_01.json').read_bytes()
    if hashlib.sha256(payload).hexdigest() != 'ed4cb90c4b1c2945892aefbf4a9f9614d35b890b04ba85f68dbbfaecc24418a2':
        raise PermissionError('registered cache freeze changed')
    for name, digest in json.loads(payload)['files'].items():
        if Path(name).name != name or hashlib.sha256((HERE/name).read_bytes()).hexdigest() != digest:
            raise PermissionError('registered cache file changed '+name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--branch', choices=['E2016'], required=True)
    parser.add_argument('--folder', required=True)
    parser.add_argument('--code-lock', required=True)
    args = parser.parse_args()
    folder = Path(args.folder).resolve()
    if folder.parent != HERE or folder.exists():
        raise PermissionError('fresh output directly under own history folder required')
    verify_registered_cache()
    version = verify_code(Path(args.code_lock))
    branch = subprocess.run(['git', 'branch', '--show-current'], cwd=BASE,
                            capture_output=True, text=True, check=True).stdout.strip()
    if branch != 'gl3-v-gibrid':
        raise PermissionError('wrong working branch')
    current_resources = resources()
    if not current_resources['resource_gate_passed']:
        raise RuntimeError('insufficient available resources for additional E2016-04')
    sink = HistoricalSink(folder, code_version=version, mode='history')
    write(folder/'RESOURCE_CHECK.json',current_resources)
    started, cpu = time.monotonic(), time.process_time()
    report = dict(stage='source_admission', branch=args.branch, code_version=version,
                  E_opened=0, source_path_overridden=False,
                  python=sys.version.split()[0], pandas=pd.__version__, pyarrow=pyarrow.__version__)
    flow = None
    def first_open(details):
        write(folder/'FIRST_SOURCE_OPEN.json', dict(details, status='READ_STARTED',
              time=datetime.now(timezone.utc).isoformat(), E_opened=0))
        print('SOURCE_READ_STARTED', args.branch, details['end'], flush=True)
    try:
        source = load_history(args.branch, on_open=first_open)
        write(folder/'SOURCE_ADMISSION.json', source.evidence)
        report['stage'] = 'S_replay'
        flow = HistoricalFlow(source, args.branch, sink)
        ordinary = flow.issue
        def logged(day):
            if day.day == 1:
                print('S_BEFORE_QUERY', args.branch, day, 'issued', flow.counts['issued'], flush=True)
            ordinary(day)
            if day.day == 1 or day.day == 15:
                print('S_AFTER_QUERY', args.branch, day, 'issued', flow.counts['issued'], flush=True)
        flow.issue = logged
        stop = date(int(ENDS[args.branch][:4])+1, 1, 1)
        seal = flow.run(date(2015, 1, 1), stop)
        expected = 17*(stop-date(2015, 1, 1)).days
        if seal['counters']['issued'] != expected:
            raise ValueError('not all calendar/name requests issued')
        report.update(status='PASS_OWN_S_FROZEN', stage='own_frozen', seal=seal,
                      wall_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu)
        files = sorted(folder.glob('*.jsonl.gz'))+[folder/'block_seal.json', folder/'SOURCE_ADMISSION.json', folder/'FIRST_SOURCE_OPEN.json']
        report['files'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    except BaseException as error:
        report.update(status='STOP', error_type=type(error).__name__, error=str(error),
                      counters=None if flow is None else dict(flow.counts))
        with (folder/'INITIAL_STOP.txt').open('x') as out:
            traceback.print_exc(file=out)
        for compressed, raw in sink.streams.values():
            try: compressed.close(); raw.close()
            except Exception: pass
        raise
    finally:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report['process_peak_bytes'] = rss if sys.platform == 'darwin' else rss*1024
        write(folder/'RUN_PROTOCOL.json', report)
    print('OWN_S_FROZEN', args.branch, expected, 'E_opened=0', flush=True)


if __name__ == '__main__':
    main()
