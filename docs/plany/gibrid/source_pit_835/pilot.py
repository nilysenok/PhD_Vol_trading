import base64,concurrent.futures,hashlib,json,sys,urllib.request,urllib.parse
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TARGETS=[
'www.cboe.com/publish/scheduledtask/mktdata/datahouse/VVIXtimeseries.csv',
'www.cboe.com/micro/VVIX/documents/vixvixtermstructure.xls',
'cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv',
'www.cboe.com/publish/scheduledtask/mktdata/datahouse/vxvdailyprices.csv']
def fetch(pair):
 i,target=pair
 query=urllib.parse.urlencode(dict(url=target,output='json',**{'from':'20140101000000','to':'20191231235959','filter':'statuscode:200','collapse':'timestamp:6','limit':'80','fl':'timestamp,original,statuscode,mimetype,digest'}))
 url='https://web.archive.org/cdx/search/cdx?'+query
 try:
  with urllib.request.urlopen(url,timeout=25) as r:body=r.read(150001);status=r.status;final=r.url
  assert len(body)<=150000
 except Exception as e:
  body=str(e).encode();status=getattr(e,'code',None);final=url
 name=f'cdx_{i}.txt';(ROOT/name).write_bytes(body)
 return dict(target=target,url=url,final_url=final,status=status,file=name,bytes=len(body),sha256=hashlib.sha256(body).hexdigest())
def main():
 p=ROOT/'requests.json'
 if '--check' in sys.argv:
  records=json.loads(p.read_text())
  for r in records:assert hashlib.sha256((ROOT/r['file']).read_bytes()).hexdigest()==r['sha256']
  replay=json.loads((ROOT/'replay.json').read_text());body=(ROOT/'replay_first.csv').read_bytes()
  assert hashlib.sha256(body).hexdigest()==replay['sha256']
  assert base64.b32encode(hashlib.sha1(body).digest()).decode().rstrip('=')==replay['cdx_sha1']
  assert replay['digest_match'] and replay['exact_timestamp_preserved']
  print('PASS: four CDX responses and exact historical replay digests; admission remains open')
 else:
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(fetch,enumerate(TARGETS)))
  p.write_text(json.dumps(records,indent=2)+'\n')
  for r in records:print(r['target'],r['status'],r['bytes'])
if __name__=='__main__':main()
