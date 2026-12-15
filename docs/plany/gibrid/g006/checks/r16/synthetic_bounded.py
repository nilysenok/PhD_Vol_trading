"""Preserved full synthetic transcript after numerical-only optimization."""
import gzip
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
proc=subprocess.run([sys.executable,'-W','error::RuntimeWarning','-m','unittest','discover',
                     '-s',str(here),'-p','test_*.py','-v'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
with (here/'SYNTHETIC_BOUNDED.txt.gz').open('xb') as f:
    f.write(gzip.compress(proc.stdout,mtime=0))
print(proc.stdout.decode(),flush=True)
raise SystemExit(proc.returncode)
