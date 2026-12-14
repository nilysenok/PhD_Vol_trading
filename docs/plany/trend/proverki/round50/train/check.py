import hashlib,json,tarfile
from pathlib import Path
p=Path(__file__).with_name('SNAPSHOT.tar.gz')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='c5e7f138fea57055237356b33781867ff336671db924c1fadf34c4b6274edcde'
with tarfile.open(p) as t:
 r=json.load(t.extractfile('ROSTER.json'))
 for x in r['files']:assert hashlib.sha256(t.extractfile('objects/'+x['sha256']).read()).hexdigest()==x['sha256']
print('PASS',len(r['files']),'metadata/source objects; D crosscheck pending')
