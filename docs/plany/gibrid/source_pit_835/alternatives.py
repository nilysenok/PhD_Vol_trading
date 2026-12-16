import concurrent.futures,hashlib,json,urllib.parse,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parent
TARGETS=['www.cboe.com/publish/scheduledtask/mktdata/datahouse/','www.cboe.com/micro/VVIX/']
def fetch(pair):
 i,target=pair
 params=[('url',target),('matchType','prefix'),('output','json'),('from','20140101'),('to','20161231'),('filter','statuscode:200'),('filter','original:(?i).*vvix.*'),('collapse','urlkey'),('limit','30'),('fl','timestamp,original,statuscode,mimetype,digest')]
 url='https://web.archive.org/cdx/search/cdx?'+urllib.parse.urlencode(params)
 try:
  with urllib.request.urlopen(url,timeout=25) as f:body=f.read(50001);status=f.status
  assert len(body)<=50000
 except Exception as e:body=str(e).encode();status=getattr(e,'code',None)
 name=f'alternative_{i}.txt';(R/name).write_bytes(body)
 return dict(url=url,file=name,status=status,bytes=len(body),sha256=hashlib.sha256(body).hexdigest())
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(fetch,enumerate(TARGETS)))
(R/'alternatives.json').write_text(json.dumps(records,indent=2)+'\n')
for r in records:print(r['status'],r['bytes'],r['file'])
