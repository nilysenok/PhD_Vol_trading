"""One root-authorized public HTML-form GET. Never submits a form/export."""
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
URL = 'https://alfred.stlouisfed.org/downloaddata/?seid=VIXCLS'
BUDGET = 250000


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Structure(HTMLParser):
    def __init__(self):
        super().__init__()
        self.forms, self.links, self.form, self.select, self.option = [], [], None, None, None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'form':
            self.form = {k: a.get(k) for k in ('action', 'method', 'enctype', 'id', 'name')}
            self.form['fields'] = []
            self.forms.append(self.form)
        if tag in ('input', 'textarea', 'button') and self.form is not None:
            self.form['fields'].append(dict(tag=tag, name=a.get('name'), type=a.get('type')))
        if tag == 'select' and self.form is not None:
            self.select = dict(tag=tag, name=a.get('name'), multiple='multiple' in a, options=[])
            self.form['fields'].append(self.select)
        if tag == 'option' and self.select is not None:
            self.option = dict(value=a.get('value'), label='')
            self.select['options'].append(self.option)
        if tag == 'a' and 'href' in a:
            href = a['href']
            if not any(key in href.lower() for key in ('token=', 'api_key=', 'session=', 'auth=')):
                self.links.append(href)

    def handle_data(self, data):
        if self.option is not None:
            self.option['label'] += data.strip()

    def handle_endtag(self, tag):
        if tag == 'option':
            self.option = None
        if tag == 'select':
            self.select = self.option = None
        if tag == 'form':
            self.form = self.select = self.option = None


def main():
    assert not (ROOT/'response.json').exists(), 'one attempt only: no overwrite or retry'
    raw = ROOT/'local_raw'
    raw.mkdir(exist_ok=True)
    record = dict(url=URL, requests_attempted=1, timeout_seconds=30, byte_budget=BUDGET,
                  redirects_followed=0, authentication=False, post=False, data_export=False)
    started = time.monotonic()
    try:
        opener = urllib.request.build_opener(NoRedirect())
        request = urllib.request.Request(URL, method='GET')
        try:
            response = opener.open(request, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            body = response.read(BUDGET)
            headers = dict(response.headers.items())
            record.update(status=response.code, final_url=response.geturl(), bytes=len(body),
                body_sha256=sha256(body).hexdigest(), truncated=len(body) == BUDGET)
        (raw/'response.body').write_bytes(body)
        (raw/'headers.json').write_text(json.dumps(headers, indent=2, sort_keys=True)+'\n')
        public = {k: v for k, v in headers.items() if k.lower() not in ('set-cookie', 'set-cookie2')}
        record['public_headers'] = public
        html = 'html' in headers.get('Content-Type', headers.get('content-type', '')).lower()
        challenged = any(mark in body.lower() for mark in (b'cf-chl-', b'captcha', b'verify you are human', b'access denied'))
        if response.code == 200 and html and not challenged and not record['truncated']:
            parser = Structure()
            parser.feed(body.decode('utf-8', errors='replace'))
            record.update(verdict='HTML_STRUCTURE_ONLY', forms=parser.forms, links=sorted(set(parser.links)))
        else:
            record.update(verdict='STOP_NO_SUBMIT', challenge_markers=challenged, is_html=html)
    except Exception as error:
        record.update(verdict='STOP_EXCEPTION_NO_RETRY', error_type=type(error).__name__, error=str(error))
    record['elapsed_seconds'] = time.monotonic()-started
    (ROOT/'response.json').write_text(json.dumps(record, sort_keys=True, indent=2)+'\n')
    print(record['verdict'], record.get('status'), record.get('bytes'), record.get('body_sha256'))


if __name__ == '__main__':
    main()
