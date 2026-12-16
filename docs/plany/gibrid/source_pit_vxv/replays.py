import base64,hashlib,json,sys,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parent
rows=json.loads((R/'cdx.json').read_text())[1:];records=[];total=0
(R/'versions').mkdir(exist_ok=True)
for stamp,original,_,_,sha in rows:
 path=R/'versions'/f'{stamp}.csv';url=f'https://web.archive.org/web/{stamp}id_/{original}'
 if '--check' in sys.argv:
  old=next(x for x in json.loads((R/'manifest.json').read_text()) if x['capture_utc']==stamp);body=path.read_bytes();final=old['final_url'];headers=old['headers']
 else:
  with urllib.request.urlopen(url,timeout=35) as f:body=f.read(250001);final=f.url;headers=dict(f.headers)
  path.write_bytes(body)
 total+=len(body)
 record=dict(capture_utc=stamp,original=original,url=url,final_url=final,headers=headers,file=str(path.relative_to(R)),bytes=len(body),sha1=sha,sha256=hashlib.sha256(body).hexdigest())
 assert len(body)<=250000 and total<=2000000
 assert f'/web/{stamp}id_/' in final
 assert base64.b32encode(hashlib.sha1(body).digest()).decode().rstrip('=')==sha
 records.append(record);print(stamp,len(body),flush=True)
if '--check' in sys.argv:assert records==json.loads((R/'manifest.json').read_text())
else:(R/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
print('PASS',len(records),total)
