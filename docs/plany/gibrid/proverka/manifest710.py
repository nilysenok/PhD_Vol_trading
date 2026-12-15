"""Recheck immutable hashes, including two documents subsequently appended."""
from pathlib import Path
import hashlib
base=Path(__file__).parent
for src,first in [('SYNTH710.txt',{'STOP710.md':'STOP710_initial.md'}),('FREEZE710.txt',{'VERDIKT_710.md':'PRE_710.md'}),('ISSUED710.txt',{}),('PREFREEZE710.txt',{})]:
 lines=(base/src).read_text().splitlines()
 for line in lines:
  sig,name=line.split('  ')
  t=(base/first.get(name,name)).read_bytes()
  assert hashlib.sha256(t).hexdigest()==sig,name
  if name in first:assert (base/name).read_bytes().startswith(t)
 print(src,len(lines),'PASS')
