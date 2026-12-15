"""Run registered ancillary checks after completed independent final comparison."""
from pathlib import Path
import subprocess,time
R=Path(__file__).resolve().parents[4];P=R/'docs/plany/gibrid/proverka';start=time.monotonic()
while 'PASS590 all own forecasts/statistics/CHANNELS' not in (P/'CHECK_590_FINAL_INITIAL.txt').read_text():
 assert time.monotonic()-start<3600
 time.sleep(2)
for script,log in [('d0_590.py','CHECK_590_D0_INITIAL.txt'),('aggregate590.py','CHECK_590_AGGREGATE_INITIAL.txt'),('metadata590.py','CHECK_590_METADATA_INITIAL.txt'),('registry590.py','CHECK_590_REGISTER_INITIAL.txt'),('otchet590_tables.py','CHECK_590_REPORT_INITIAL.txt'),('otchet590.py','CHECK_590_ANALIZ_INITIAL.txt')]:
 with (P/log).open('x') as out:result=subprocess.run(['/usr/bin/python3','-B',str(P/script)],cwd=R,stdout=out,stderr=subprocess.STDOUT)
 print(script,result.returncode,flush=True)
 if result.returncode:raise SystemExit(result.returncode)
