"""One public download-form HTML GET, never submits/downloads observations."""
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
URL = 'https://alfred.stlouisfed.org/series/downloaddata?seid=VIXCLS'
BUDGET = 500000


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def clean_url(value):
    u = urlsplit(value)
    q = [(k, '[REDACTED]' if any(s in k.lower() for s in ('key', 'token', 'secret', 'auth', 'session', 'nonce', 'csrf')) else v)
         for k, v in parse_qsl(u.query, keep_blank_values=True)]
    return urlunsplit((u.scheme, u.netloc, u.path, urlencode(q), u.fragment))


class FormMetadata(HTMLParser):
    def __init__(self):
        super().__init__()
        self.forms, self.form, self.select, self.option = [], None, None, None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'form':
            self.form = dict(action=clean_url(a.get('action', '')), method=a.get('method', 'GET'),
                             id=a.get('id'), fields=[])
            self.forms.append(self.form)
        if tag in ('input', 'textarea', 'button') and self.form is not None:
            item = dict(tag=tag, name=a.get('name'), type=a.get('type'))
            name = a.get('name', '').lower()
            if a.get('type', '').lower() != 'hidden' and any(s in name for s in ('format', 'output_type', 'file_type')):
                value = a.get('value', '')
                if re.fullmatch(r'[A-Za-z0-9_-]{1,32}', value):
                    item['mode_code'] = value
            self.form['fields'].append(item)
        if tag == 'select' and self.form is not None:
            self.select = dict(tag=tag, name=a.get('name'), multiple='multiple' in a, options=[])
            self.form['fields'].append(self.select)
        if tag == 'option' and self.select is not None:
            self.option = dict(value=a.get('value'), label='')
            self.select['options'].append(self.option)

    def handle_data(self, data):
        if self.option is not None:
            self.option['label'] += data.strip()

    def handle_endtag(self, tag):
        if tag == 'option':
            self.option = None
        if tag == 'select' and self.select is not None:
            options = self.select['options']
            if options and all(re.fullmatch(r'\d{4}-\d{2}-\d{2}', o.get('value') or '') for o in options):
                dates = sorted(o['value'] for o in options)
                self.select.pop('options')
                self.select['vintage_dates_metadata'] = dict(count=len(dates), first=dates[0], last=dates[-1],
                                                           first_three=dates[:3], last_three=dates[-3:])
            self.select = self.option = None
        if tag == 'form':
            self.form = self.select = self.option = None


def main():
    assert not (ROOT/'response.json').exists(), 'one attempt only'
    raw = ROOT/'local_raw'; raw.mkdir(exist_ok=True)
    record = dict(url=URL, requests_attempted=1, redirects_followed=0, scripts_executed=False,
        post=False, data_exports=False, followup_requests=0, timeout_seconds=30, byte_budget=BUDGET)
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
            record.update(status=response.code, final_url=clean_url(response.geturl()), bytes=len(body),
                body_sha256=sha256(body).hexdigest(), truncated=len(body) == BUDGET)
        (raw/'response.body').write_bytes(body)
        (raw/'headers.json').write_text(json.dumps(headers, indent=2, sort_keys=True)+'\n')
        mime = headers.get('Content-Type', headers.get('content-type', '')).lower()
        record['content_type'] = mime
        html = 'html' in mime
        challenge = any(mark in body.lower() for mark in (b'cf-chl-', b'captcha', b'verify you are human', b'access denied'))
        if response.code == 200 and html and not challenge and not record['truncated']:
            parser = FormMetadata(); parser.feed(body.decode('utf-8', errors='replace'))
            record.update(verdict='FORM_STRUCTURE_ONLY_NO_SUBMIT', forms=parser.forms)
        else:
            record.update(verdict='STOP_OPAQUE_NO_PARSE_NO_SUBMIT', challenge_markers=challenge)
    except Exception as error:
        record.update(verdict='STOP_EXCEPTION_NO_RETRY', error_type=type(error).__name__)
    record['elapsed_seconds'] = time.monotonic()-started
    (ROOT/'response.json').write_text(json.dumps(record, sort_keys=True, indent=2)+'\n')
    print(json.dumps({k: record[k] for k in ('verdict', 'status', 'bytes', 'body_sha256', 'content_type', 'forms') if k in record}, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
