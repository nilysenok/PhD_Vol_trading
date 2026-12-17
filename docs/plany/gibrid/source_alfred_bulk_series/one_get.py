"""One official series HTML GET; parser exposes only download UI metadata."""
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
URL = 'https://alfred.stlouisfed.org/series?seid=VIXCLS'
BUDGET = 250000


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def safe(value):
    return value is not None and not any(word in value.lower() for word in
        ('token=', 'api_key=', 'session=', 'auth=', 'signature=', 'csrf='))


class DownloadUI(HTMLParser):
    def __init__(self):
        super().__init__()
        self.elements, self.stack = [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ('a', 'button', 'form'):
            record = dict(tag=tag, attributes={k: v for k, v in attrs if k in
                ('href', 'action', 'method', 'id', 'class', 'type', 'name', 'data-target', 'data-url') and safe(v)})
            selected = any('download' in v.lower() for v in record['attributes'].values())
            self.stack.append((tag, record, selected))
            if selected:
                self.elements.append(record)

    def handle_data(self, data):
        if 'download' not in data.lower():
            return  # never retains ordinary page text/quotes
        for tag, record, selected in self.stack:
            record['download_label'] = ' '.join(data.split())
            if not selected and record not in self.elements:
                self.elements.append(record)

    def handle_endtag(self, tag):
        for j in range(len(self.stack)-1, -1, -1):
            if self.stack[j][0] == tag:
                self.stack.pop(j)
                break


def main():
    assert not (ROOT/'response.json').exists(), 'one attempt only'
    raw = ROOT/'local_raw'; raw.mkdir(exist_ok=True)
    record = dict(url=URL, requests_attempted=1, timeout_seconds=30, byte_budget=BUDGET,
        redirects_followed=0, authentication=False, post=False, data_export=False, followup_requests=0)
    started = time.monotonic()
    try:
        opener = urllib.request.build_opener(NoRedirect())
        try:
            response = opener.open(urllib.request.Request(URL, method='GET'), timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            body = response.read(BUDGET)
            headers = dict(response.headers.items())
            record.update(status=response.code, final_url=response.geturl(), bytes=len(body),
                body_sha256=sha256(body).hexdigest(), truncated=len(body) == BUDGET)
        (raw/'response.body').write_bytes(body)
        (raw/'headers.json').write_text(json.dumps(headers, indent=2, sort_keys=True)+'\n')
        record['public_headers'] = {k: v for k, v in headers.items() if k.lower() not in ('set-cookie', 'set-cookie2')}
        html = 'html' in headers.get('Content-Type', headers.get('content-type', '')).lower()
        challenge = any(mark in body.lower() for mark in (b'cf-chl-', b'captcha', b'verify you are human', b'access denied'))
        if response.code == 200 and html and not challenge and not record['truncated']:
            parser = DownloadUI(); parser.feed(body.decode('utf-8', errors='replace'))
            record.update(verdict='DOWNLOAD_UI_METADATA_ONLY', download_elements=parser.elements)
        else:
            record.update(verdict='STOP_NO_FOLLOWUP', challenge_markers=challenge, is_html=html)
    except Exception as error:
        record.update(verdict='STOP_EXCEPTION_NO_RETRY', error_type=type(error).__name__, error=str(error))
    record['elapsed_seconds'] = time.monotonic()-started
    (ROOT/'response.json').write_text(json.dumps(record, sort_keys=True, indent=2)+'\n')
    print(record['verdict'], record.get('status'), record.get('bytes'), record.get('body_sha256'))
    print(json.dumps(record.get('download_elements', []), sort_keys=True))


if __name__ == '__main__':
    main()
