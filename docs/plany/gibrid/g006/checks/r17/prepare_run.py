"""Preparation only: hard stop at prediction seal before any new loss call."""
from pathlib import Path
import gzip,subprocess,sys,json

HERE=Path(__file__).resolve().parent


def child():
    import engine
    class PreparationComplete(Exception):pass
    original=engine.write
    def seal(path,rows):
        original(path,rows)
        if Path(path).name=='LOCK.jsonl.gz':raise PreparationComplete()
    engine.write=seal
    try:engine.run()
    except PreparationComplete:
        print('OWN_R17_PREPARATION_COMPLETE_NO_LOSSES',flush=True)
        return
    raise AssertionError('preparation exited without all18 prediction seal')


def launch():
    with (HERE/'PREPARE_INITIAL.txt.gz').open('xb')as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0)as log:
            proc=subprocess.Popen([sys.executable,'-B','-W','error::RuntimeWarning','-u',str(Path(__file__)),'--child'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            for line in iter(proc.stdout.readline,b''):
                log.write(line);log.flush();sys.stdout.buffer.write(line);sys.stdout.buffer.flush()
            code=proc.wait();log.write(('EXIT_CODE '+str(code)+'\n').encode())
    raise SystemExit(code)

if __name__=='__main__':child()if'--child'in sys.argv else launch()
