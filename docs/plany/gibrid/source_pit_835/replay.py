import base64,csv,hashlib,io,json,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parent
rows=json.loads((R/'cdx_0.txt').read_text());stamp,original,status,mime,digest=rows[1]
url=f'https://web.archive.org/web/{stamp}id_/{original}'
with urllib.request.urlopen(url,timeout=25) as f:
 body=f.read(250001);final=f.url;headers=dict(f.headers)
assert len(body)<=250000
(R/'replay_first.csv').write_bytes(body)
actual=base64.b32encode(hashlib.sha1(body).digest()).decode().rstrip('=')
info=dict(capture_utc=stamp,original=original,url=url,final_url=final,bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),cdx_sha1=digest,body_sha1=actual,digest_match=actual==digest,exact_timestamp_preserved=f'/web/{stamp}id_/' in final,headers=headers)
(R/'replay.json').write_text(json.dumps(info,indent=2)+'\n')
print(json.dumps({k:v for k,v in info.items() if k!='headers'},indent=2))
print(body[:300].decode(errors='replace'))
