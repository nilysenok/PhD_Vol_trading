"""Explicitly gated independent R16 runner. Import never reads historical inputs."""
import argparse
import gzip
import hashlib
from pathlib import Path
import subprocess
import sys
from storage import HERE, freeze
from reporting import assess, compare_old


def synthetic():
    process=subprocess.run([sys.executable,'-W','error::RuntimeWarning','-m','unittest',
               'discover','-s',str(HERE),'-p','test_*.py','-v'],
               stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    dest=HERE/'SYNTHETIC_02.txt.gz'
    with dest.open('xb') as f:
        f.write(gzip.compress(process.stdout,mtime=0))
    print(process.stdout.decode())
    if process.returncode:
        raise SystemExit(process.returncode)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--synthetic',action='store_true')
    parser.add_argument('--approved-history-r16',action='store_true')
    args=parser.parse_args()
    if args.synthetic:
        synthetic()
    elif args.approved_history_r16:
        out=HERE/'own'
        freeze(out)
        print('OWN_PREDICTIONS_FROZEN',flush=True)
        losses,refs=assess(out)
        print('OWN_RESULTS_FROZEN',flush=True)
        compare_old(out,losses,refs)
        print('OWN_R16_COMPLETE',flush=True)
    else:
        parser.error('explicit synthetic or authorized-history stage required')


if __name__=='__main__':
    main()
