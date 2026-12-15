"""K661-A. Only new decision export vs frozen independent result."""
from pathlib import Path
import hashlib,csv,sys
D=Path(__file__).resolve().parent
def read(file):
 with file.open() as f:rows=list(csv.DictReader(f))
 out={(r['branch'],int(r['h']),r['signal']):r for r in rows}
 assert len(rows)==len(out)==18
 return out
assert hashlib.sha256((D/'decision658.csv').read_bytes()).hexdigest()==next(line.split()[0] for line in (D/'FREEZE658.txt').read_text().splitlines() if 'decision658.csv' in line)
own=read(D/'decision658.csv')
old=read(D/'decision658.initial')
fix=read(Path(sys.argv[1]))
assert own==fix
diff=[(key,col,old[key][col],fix[key][col]) for key in old for col in old[key] if old[key][col]!=fix[key][col]]
assert len(diff)==3
print(diff)
assert not any(r['passed']=='True' for r in fix.values())
print('PASS 18 decisions, no new scores, 0 admissions',hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())
