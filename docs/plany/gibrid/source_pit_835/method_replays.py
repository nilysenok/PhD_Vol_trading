import base64,concurrent.futures,hashlib,json,urllib.request
from pathlib import Path
R=Path(__file__).resolve().parent
rows=json.loads((R/'alternative_1.txt').read_text())[1:]
rows=[x for x in rows if any(v in x[1].lower() for v in ['faq.aspx','whitepaper.aspx','termstructure.pdf'])]
def fetch(row):
 stamp,original,_,_,sha=row;url=f'https://web.archive.org/web/{stamp}id_/{original}'
 with urllib.request.urlopen(url,timeout=35) as f:body=f.read(500001);final=f.url
 assert len(body)<=500000 and f'/web/{stamp}id_/' in final
 assert base64.b32encode(hashlib.sha1(body).digest()).decode().rstrip('=')==sha
 name=f'method_{stamp}'+('.pdf' if '.pdf' in original else '.html');(R/name).write_bytes(body)
 return dict(capture_utc=stamp,original=original,url=url,final_url=final,sha1=sha,sha256=hashlib.sha256(body).hexdigest(),bytes=len(body),file=name)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:out=list(pool.map(fetch,rows))
(R/'method_replays.json').write_text(json.dumps(out,indent=2)+'\n')
for r in out:print(r['file'],r['bytes'])
