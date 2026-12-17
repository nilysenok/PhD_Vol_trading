"""Offline-only second UI pass: input buttons count as buttons, no HTTP."""
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class Buttons(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack, self.records = [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        is_button = tag == 'button' or (tag == 'input' and a.get('type', '').lower() in ('button', 'submit'))
        if tag in ('a', 'form') or is_button:
            record = dict(tag=tag, attributes={k: a[k] for k in ('href', 'action', 'method', 'id', 'name', 'type') if k in a})
            selected = any('download' in value.lower() for value in record['attributes'].values())
            if is_button and a.get('value', '').strip().lower() in ('download', 'download data'):
                record['button_label'] = a['value'].strip()
                selected = True
            if selected:
                self.records.append(record)
            if tag != 'input':
                self.stack.append((tag, record))

    def handle_data(self, data):
        if data.strip().lower() in ('download', 'download data'):
            for tag, record in self.stack:
                record['button_label'] = data.strip()
                if record not in self.records:
                    self.records.append(record)

    def handle_endtag(self, tag):
        for j in range(len(self.stack)-1, -1, -1):
            if self.stack[j][0] == tag:
                self.stack.pop(j)
                break


def main():
    body = (ROOT/'local_raw/response.body').read_bytes()
    recorded = json.loads((ROOT/'response.json').read_text())
    assert sha256(body).hexdigest() == recorded['body_sha256']
    parser = Buttons(); parser.feed(body.decode('utf-8', errors='replace'))
    result = dict(http_requests=0, body_sha256=recorded['body_sha256'], download_ui=parser.records,
                  scripts_executed=False, data_exports=False)
    with (ROOT/'button_metadata.json').open('x') as out:
        json.dump(result, out, sort_keys=True, indent=2)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
