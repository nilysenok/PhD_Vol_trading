"""One published first-party JS GET; static path/field metadata only, no JS execution."""
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlsplit
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
BUDGET = 5000000


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main():
    assert not (ROOT/'response.json').exists(), 'one attempt only'
    metadata_path = ROOT.parent/'source_alfred_bulk_series/offline_structure.json'
    metadata = json.loads(metadata_path.read_text())
    candidates = [s for s in metadata['script_src'] if s.endswith('.fred-graph-react.umd.js')]
    assert len(candidates) == 1
    url = urljoin('https://alfred.stlouisfed.org/series?seid=VIXCLS', candidates[0])
    assert urlsplit(url).netloc == 'alfred.stlouisfed.org' and not urlsplit(url).query
    assert urlsplit(url).path == '/assets/stlrch-fred/fred-graph-react/1797432704.fred-graph-react.umd.js'
    raw = ROOT/'local_raw'; raw.mkdir(exist_ok=True)
    record = dict(url=url, metadata_sha256=sha256(metadata_path.read_bytes()).hexdigest(),
        requests_attempted=1, redirects_followed=0, scripts_executed=False, data_exports=False,
        timeout_seconds=30, byte_budget=BUDGET)
    started = time.monotonic()
    try:
        opener = urllib.request.build_opener(NoRedirect())
        try:
            response = opener.open(urllib.request.Request(url, method='GET'), timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            body = response.read(BUDGET)
            headers = dict(response.headers.items())
            record.update(status=response.code, final_url=response.geturl(), bytes=len(body),
                body_sha256=sha256(body).hexdigest(), truncated=len(body) == BUDGET)
        (raw/'response.body').write_bytes(body)
        (raw/'headers.json').write_text(json.dumps(headers, indent=2, sort_keys=True)+'\n')
        mime = headers.get('Content-Type', headers.get('content-type', '')).lower()
        html = 'html' in mime or body.lstrip().lower().startswith(b'<!doctype html')
        challenged = any(mark in body.lower() for mark in (b'cf-chl-', b'verify you are human', b'access denied'))
        if response.code == 200 and not html and not challenged and not record['truncated']:
            text = body.decode('utf-8', errors='replace')
            paths = set()
            for literal in re.findall(r'''["']((?:https?://|/)[^"'\s<>]{1,400})["']''', text):
                parts = urlsplit(literal)
                path = parts.path
                if any(word in path.lower() for word in ('download', 'vintage', 'realtime', 'real-time')):
                    if re.fullmatch(r'/[A-Za-z0-9_./-]+', path):
                        paths.add(path)
            identifiers = set(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\b', text))
            related = ('download', 'vintage', 'realtime', 'real_time', 'output_type', 'file_format', 'file_type')
            fields = sorted(s for s in identifiers if len(s) <= 80 and any(w in s.lower() for w in related)
                and not any(w in s.lower() for w in ('key', 'token', 'secret', 'password', 'auth')))
            known_modes = ('csv', 'xlsx', 'xls', 'txt', 'json', 'xml', 'zip', 'observations_by_vintage_date',
                           'observations_by_realtime_period', 'initial_release_only')
            literals = set(re.findall(r"[\"']([A-Za-z_][A-Za-z0-9_ ]{0,79})[\"']", text))
            modes = sorted(s for s in literals if s.lower() in known_modes)
            record.update(verdict='STATIC_PATH_FIELD_METADATA_ONLY', endpoint_paths=sorted(paths),
                field_names=fields, mode_names=modes, identifiers_are_not_proven_request_fields=True)
        else:
            record.update(verdict='STOP_NO_FOLLOWUP', is_html=html, challenge_markers=challenged)
    except Exception as error:
        record.update(verdict='STOP_EXCEPTION_NO_RETRY', error_type=type(error).__name__)
    record['elapsed_seconds'] = time.monotonic()-started
    (ROOT/'response.json').write_text(json.dumps(record, sort_keys=True, indent=2)+'\n')
    print(json.dumps({k: record[k] for k in ('verdict', 'status', 'bytes', 'body_sha256', 'endpoint_paths', 'field_names', 'mode_names') if k in record}, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
