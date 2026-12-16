import base64,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent
rows=json.loads((R/'method_replays.json').read_text());assert len(rows)==2
for row in rows:
 body=(R/row['file']).read_bytes()
 assert hashlib.sha256(body).hexdigest()==row['sha256']
 assert base64.b32encode(hashlib.sha1(body).digest()).decode().rstrip('=')==row['sha1']
 text=body.decode('cp1252')
 if '133724' in row['capture_utc']:
  assert 'multiply it by 100' in text
  assert '30-day forward price' in text
  assert '/publish/scheduledtask/mktdata/datahouse/VVIXtimeseries.csv' in text
 else:assert 'deannualized and expressed in decimals' in text
print('PASS: two historical methodology HTML bodies, CDX digests, units and direct CSV link')
