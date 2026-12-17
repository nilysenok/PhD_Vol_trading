"""Offline structural inspection only; no HTTP, JS, quotes or hidden values."""
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parent
SENSITIVE = ('token', 'key', 'auth', 'session', 'signature', 'csrf', 'nonce', 'password', 'secret', 'credential')


def url_metadata(value):
    parts = urlsplit(value)
    query = [(key, '[REDACTED]' if any(word in key.lower() for word in SENSITIVE) else val)
             for key, val in parse_qsl(parts.query, keep_blank_values=True)]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


class Structure(HTMLParser):
    def __init__(self):
        super().__init__()
        self.titles, self.h1, self.errors, self.forms = [], [], [], []
        self.scripts, self.iframes, self.relevant = [], [], []
        self.heading, self.text = None, []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ('title', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
            self.heading, self.text = tag, []
        if tag == 'form':
            self.forms.append(dict(action=url_metadata(a.get('action', '')), method=a.get('method', 'GET'), id=a.get('id')))
        if tag == 'script' and a.get('src'):
            src = url_metadata(a['src'])
            path = urlsplit(src).path
            if not urlsplit(src).netloc and not path.startswith(('/js/', '/assets/')):
                src = '[OPAQUE_NON_ASSET_SCRIPT_PATH_SHA256:'+sha256(a['src'].encode()).hexdigest()+']'
            self.scripts.append(src)
        if tag == 'iframe' and a.get('src'):
            self.iframes.append(url_metadata(a['src']))
        if any(word in a.get(key, '').lower() for key in ('id', 'class', 'name') for word in ('download', 'vintage', 'format')):
            keep = {key: a[key] for key in ('id', 'class', 'name', 'type', 'role', 'data-target', 'aria-controls') if key in a}
            keep.update({key: url_metadata(a[key]) for key in ('href', 'src', 'action', 'method') if key in a})
            self.relevant.append(dict(tag=tag, attributes=keep,
                omitted_attribute_names=sorted(set(a)-set(keep))))

    def handle_data(self, data):
        if self.heading is not None:
            self.text.append(data)

    def handle_endtag(self, tag):
        if tag == self.heading:
            text = ' '.join(''.join(self.text).split())
            if tag == 'title':
                self.titles.append(text)
            elif tag == 'h1':
                self.h1.append(text)
            elif any(word in text.lower() for word in ('error', 'not found', 'denied', 'unavailable', 'blocked', '403', '404')):
                self.errors.append(dict(tag=tag, text=text))
            self.heading, self.text = None, []


def main():
    record = json.loads((ROOT/'response.json').read_text())
    body = (ROOT/'local_raw/response.body').read_bytes()
    assert sha256(body).hexdigest() == record['body_sha256']
    parser = Structure(); parser.feed(body.decode('utf-8', errors='replace'))
    report = dict(http_requests=0, scripts_executed=False, data_exports=False, body_sha256=record['body_sha256'],
        titles=parser.titles, h1=parser.h1, error_headings=parser.errors, forms=parser.forms,
        script_src=parser.scripts, iframe_src=parser.iframes, relevant_elements=parser.relevant)
    report['classification'] = 'STRUCTURE_MATCHES_SERIES_UI_NO_ERROR_HEADINGS' if any('VIXCLS' in s for s in parser.titles+parser.h1) and not parser.errors else 'UNRESOLVED_FROM_STRUCTURE'
    with (ROOT/'offline_structure.json').open('x') as out:
        json.dump(report, out, sort_keys=True, indent=2)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
