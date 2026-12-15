import run691 as p
from io import StringIO
def check(tag,items):
 buf=StringIO()
 p.pd.DataFrame(items).to_csv(buf,index=False)
 raw=buf.getvalue().encode()
 assert raw==(p.D/(tag+'691.csv')).read_bytes()
 print(tag,len(items),p.hashlib.sha256(raw).hexdigest())
p.write=check
p.output()
