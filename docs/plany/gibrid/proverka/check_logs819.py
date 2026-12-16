from pre819 import *
for name in ['RUN','RELEASE','RECHECK']:
 lines=[line.split() for line in (P/'deep_819'/(name+'.txt')).read_text().splitlines() if '.csv ' in line and len(line.split())==3]
 assert len(lines)==(12 if name=='RUN' else 19)
 for i,(file,n,h) in enumerate(lines):
  archive='early_816' if i<9 else 'early_819'
  buf=(P/archive/file).read_bytes()
  assert int(n)==len(buf) and hashlib.sha256(buf).hexdigest()==h
  print(name,archive,file,'PASS')
