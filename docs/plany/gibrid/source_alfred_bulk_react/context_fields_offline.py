"""Offline narrow download context identifiers/paths, never snippets or values."""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
record = json.loads((ROOT/'response.json').read_text())
body = (ROOT/'local_raw/response.body').read_bytes()
assert sha256(body).hexdigest() == record['body_sha256']
text = body.decode('utf-8', errors='replace')
known = ('href', 'path', 'pathname', 'search', 'origin', 'location', 'host', 'window', 'series_id',
         'seriesId', 'seid', 'vintage_date', 'vintage_dates', 'output_type', 'file_type', 'file_format')
rows = []
for match in re.finditer('downloaddata', text, re.I):
    context = text[max(0, match.start()-300):match.end()+300]
    candidates = sorted(set(re.findall(r'[A-Za-z0-9_./-]*downloaddata[A-Za-z0-9_./-]*', context, re.I)))
    rows.append(dict(context_sha256=sha256(context.encode()).hexdigest(),
        path_like_tokens=[s for s in candidates if len(s) <= 160],
        nearby_allowed_field_names=[s for s in known if re.search(r'\b'+s+r'\b', context)]))
result = dict(http_requests=0, scripts_executed=False, data_exports=False, body_sha256=record['body_sha256'],
              download_context_metadata=rows, no_request_semantics_inferred=True)
with (ROOT/'context_fields_offline.json').open('x') as out:
    json.dump(result, out, sort_keys=True, indent=2)
print(json.dumps(result, sort_keys=True, indent=2))
