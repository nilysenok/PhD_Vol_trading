"""Offline URL-component metadata, including slashless relative components."""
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
components, query_names = set(), set()
for literal in literals:
    literal = literal.replace('\\/', '/')
    literal = re.sub(r'\\x([0-9a-fA-F]{2})', lambda m: chr(int(m.group(1), 16)), literal)
    literal = re.sub(r'\\u([0-9a-fA-F]{4})', lambda m: chr(int(m.group(1), 16)), literal)
    if len(literal) > 400 or not any(w in literal.lower() for w in ('download', 'vintage', 'realtime', 'real-time')):
        continue
    if any(w in literal.lower() for w in ('api_key=', 'token=', 'secret=', 'auth=')):
        continue
    parts = urlsplit(literal)
    if parts.path and re.fullmatch(r'[A-Za-z0-9_./-]+', parts.path):
        components.add(parts.path)
        query_names.update(re.findall(r'(?:\?|&)([A-Za-z_][A-Za-z0-9_]*)=', literal))
result = dict(http_requests=0, scripts_executed=False, data_exports=False, body_sha256=record['body_sha256'],
    route_or_mode_components=sorted(components), query_field_names=sorted(query_names),
    components_do_not_prove_complete_URL_or_bulk_support=True)
with (ROOT/'components_offline.json').open('x') as out:
    json.dump(result, out, sort_keys=True, indent=2)
print(json.dumps(result, sort_keys=True, indent=2))
