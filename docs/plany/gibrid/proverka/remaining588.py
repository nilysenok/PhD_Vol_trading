"""Run only registered remaining checks after own forecast freeze."""
from pathlib import Path
import subprocess,time
R=Path(__file__).resolve().parents[4];P=R/'docs/plany/gibrid/proverka'
start=time.monotonic()
while not (P/'FROZEN_588_REPEAT.csv').exists():
 assert time.monotonic()-start<1800
 time.sleep(2)
for script,log,args in [
 ('d0_588.py','CHECK_588_D0_INITIAL.txt',[]),
 ('aggregate588.py','CHECK_588_AGGREGATE_INITIAL.txt',[]),
 ('parameters588_repeat.py','CHECK_588_PARAMETERS_FINAL_INITIAL.txt',['--final-approved']),
 ('otchet588.py','CHECK_588_ANALIZ_INITIAL.txt',[])]:
 with (P/log).open('x') as out:
  done=subprocess.run(['/usr/bin/python3','-B',str(P/script),*args],cwd=R,stdout=out,stderr=subprocess.STDOUT)
 print(script,done.returncode,flush=True)
 if done.returncode:raise SystemExit(done.returncode)
