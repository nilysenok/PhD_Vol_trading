import json,urllib.parse,urllib.request,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
q=urllib.parse.urlencode(dict(url='www.cboe.com/micro/vxv/',matchType='prefix',output='json',**{'from':'20140101','to':'20171231','filter':'statuscode:200','collapse':'urlkey','limit':'30','fl':'timestamp,original,statuscode,mimetype,digest'}))
url='https://web.archive.org/cdx/search/cdx?'+q
with urllib.request.urlopen(url,timeout=25) as f:body=f.read(50001);status=f.status
assert len(body)<=50000
(R/'method_cdx.json').write_bytes(body)
(R/'method_request.json').write_text(json.dumps(dict(url=url,status=status,bytes=len(body),sha256=hashlib.sha256(body).hexdigest()),indent=2)+'\n')
print(body.decode())
