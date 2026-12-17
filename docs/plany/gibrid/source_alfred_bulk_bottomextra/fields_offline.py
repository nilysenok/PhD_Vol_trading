"""Offline bounded identifier pass; never exposes values/snippets or sends HTTP."""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
record = json.loads((ROOT/'response.json').read_text())
body = (ROOT/'local_raw/response.body').read_bytes()
assert sha256(body).hexdigest() == record['body_sha256']
text = body.decode('utf-8', errors='replace')
words = set(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\b', text))
words = sorted(w for w in words if len(w) <= 80 and any(x in w.lower() for x in ('download', 'vintage', 'realtime', 'real_time'))
    and not any(x in w.lower() for x in ('key', 'token', 'secret', 'password', 'auth')))
result = dict(body_sha256=record['body_sha256'], http_requests=0, scripts_executed=False,
    related_identifiers=words, identifiers_are_not_proven_request_fields=True)
with (ROOT/'fields_offline.json').open('x') as out:
    json.dump(result, out, sort_keys=True, indent=2)
print(json.dumps(result, sort_keys=True, indent=2))
