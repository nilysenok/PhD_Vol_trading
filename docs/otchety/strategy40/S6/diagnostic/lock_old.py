"""One fixed metadata operation. Never parse R results or open working-tree versions."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[4]
ROOT = PROJECT.parent/'PhD_Vol_trading_gl3v_diap'
HEAD = 'd1aaf05365a5bb4df5b986ab7c3353401077362d'
PINS = {
 'author_01/journal.jsonl':'c4d0ed586894e9118903781fcab93589d94d195d',
 'author_01/result.json':'0a7bd1a81e5ff68c28e8a85ba55d58c1be020a3e',
 'check_01/journal.jsonl':'71a4263268c8151724335361b348f25e0718f2cb',
 'check_01/result.json':'a7ed991cf4e22e2a9cb4137e6a049ab3e794b126'}
FILES = {'docs/plany/diap/state/revision_stats_'+k:v for k,v in PINS.items()}


def git(*args):
    return ['git','--no-replace-objects','-C',str(ROOT),*args]


def lock():
    with (HERE/'old01.jsonl').open('xb') as f:
        def save(event,**fields):
            f.write((json.dumps(dict(event=event,calls=0,**fields),sort_keys=True)+'\n').encode())
            f.flush()
            os.fsync(f.fileno())
        save('START',commit=HEAD,blobs=FILES)
        fd = os.open(HERE,os.O_RDONLY)
        try:
            os.fsync(fd)
            sha = {}
            for path,blob in FILES.items():
                expected = f'100644 blob {blob}\t{path}\n'.encode()
                if subprocess.check_output(git('ls-tree',HEAD,'--',path))!=expected:
                    raise ValueError('binding')
                h = hashlib.sha256()
                with subprocess.Popen(git('cat-file','blob',blob),stdout=subprocess.PIPE) as p:
                    for part in iter(lambda:p.stdout.read(65536),b''):
                        h.update(part)
                    if p.wait():
                        raise ValueError('cat-file')
                sha[path] = h.hexdigest()
            save('PASS',sha256=sha)
        except BaseException as e:
            save('ERROR',error=type(e).__name__)
            raise
        finally:
            os.close(fd)


if __name__=='__main__':
    lock()
