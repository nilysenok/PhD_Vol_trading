"""One remaining independent request, after refusal for 09, no retry."""
import audit as a
from pathlib import Path
assert a.digest(Path('../../sources/S52_A.md').read_bytes())==a.PIN
pin=a.json.loads(Path('freeze.json').read_text())
assert pin['tested'] and a.digest(Path('audit.py').read_bytes())==pin['program']
assert a.path('10')==pin['paths'][1] and '10 GET' not in Path('requests.log').read_text()
with Path('request10.log').open('x') as out:
    con=a.HTTPSConnection(a.HOST,timeout=100)
    print('10 GET',a.path('10'),file=out,flush=True)
    try:
        con.request('GET',a.path('10'),headers={'Accept':'application/json','Connection':'close'})
        r=con.getresponse()
        print('10',r.status,r.getheader('Content-Type'),file=out,flush=True)
        if r.status==200:
            blob=r.read()
            print('10',len(blob),a.digest(blob),file=out,flush=True)
            rows=a.validate(blob,'10')
            with Path('10.json').open('xb') as f:
                f.write(blob)
            a.table('years10.csv',a.annual('10',rows))
    finally:
        con.close()
