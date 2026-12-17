"""Offline literal path/field pass only; no URLs are invoked, no code snippets."""
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
record = json.loads((ROOT/'response.json').read_text())
body = (ROOT/'local_raw/response.body').read_bytes()
assert sha256(body).hexdigest() == record['body_sha256']
text = body.decode('utf-8', errors='replace')
literals = re.findall(r'"((?:\\.|[^"\\])*)"', text)+re.findall(r"'((?:\\.|[^'\\])*)'", text)
found, query_names = set(), set()
for literal in literals:
    literal = literal.replace('\\/', '/')
    if len(literal) > 2000 or not any(w in literal.lower() for w in ('download', 'vintage', 'realtime', 'real-time')):
        continue
    if any(w in literal.lower() for w in ('api_key=', 'token=', 'secret=', 'auth=')):
        continue
    if '/' in literal and not any(ch in literal for ch in '<>{};() '):
        parts = urlsplit(literal)
        path = parts.path
        if path and re.fullmatch(r'[A-Za-z0-9_./-]+', path):
            found.add(path)
        query_names.update(re.findall(r'(?:\?|&)([A-Za-z_][A-Za-z0-9_]*)=', literal))
result = dict(http_requests=0, scripts_executed=False, data_exports=False,
    body_sha256=record['body_sha256'], literal_endpoint_paths=sorted(found),
    query_field_names=sorted(n for n in query_names if not any(w in n.lower() for w in ('key', 'token', 'secret', 'auth'))),
    literal_paths_are_not_proven_complete_workflows=True)
with (ROOT/'paths_offline.json').open('x') as out:
    json.dump(result, out, sort_keys=True, indent=2)
print(json.dumps(result, sort_keys=True, indent=2))
