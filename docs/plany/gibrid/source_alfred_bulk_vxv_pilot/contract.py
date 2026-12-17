"""Pure public form/ZIP contract. No network or observation numeric parser."""
from datetime import date
from hashlib import sha256
from html.parser import HTMLParser
import csv
import io
from pathlib import PurePosixPath
import re
import stat
from urllib.parse import urljoin, urlsplit, urlencode
import zipfile

URL = 'https://alfred.stlouisfed.org/series/downloaddata?seid=VXVCLS'
VINTAGES = ('2014-06-07', '2018-01-03')
FORM_LIMIT, ZIP_LIMIT, REDIRECT_LIMIT, UNZIP_LIMIT = 500000, 512000, 16384, 5000000
TOTAL_LIMIT, MEMBER_LIMIT = FORM_LIMIT+ZIP_LIMIT+REDIRECT_LIMIT+3, 8
FIELDS = {'form[units]', 'form[obs_start_date]', 'form[obs_end_date]',
    'form[selected_vintage_dates][]', 'form[entered_vintage_dates]',
    'form[file_type]', 'form[file_format]', 'form[download_data]'}


def same_origin(url):
    a, b = urlsplit(URL), urlsplit(url)
    return (a.scheme, a.netloc) == (b.scheme, b.netloc) and not b.username and not b.password and not b.fragment


def payload():
    fields = {'form[units]': 'lin', 'form[obs_start_date]': '2014-05-17',
        'form[obs_end_date]': '2018-01-03', 'form[entered_vintage_dates]': ' '.join(VINTAGES),
        'form[file_type]': '2', 'form[file_format]': 'csv', 'form[download_data]': ''}
    assert 'form[selected_vintage_dates][]' not in fields  # browser cleared multiselect
    return urlencode(fields).encode('ascii')


class FormParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.forms=[]; self.form=None; self.select=None; self.option=None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == 'form':
            self.form = dict(action=a.get('action', ''), method=a.get('method', 'GET'), fields={}, options={}, hidden=[], duplicates=[])
            self.forms.append(self.form)
        if self.form is None:
            return
        if tag == 'input' and a.get('type', '').lower() == 'hidden':
            self.form['hidden'].append(a.get('name', 'UNNAMED'))
        if tag in ('input', 'textarea', 'button', 'select') and a.get('name'):
            if a['name'] in self.form['fields']: self.form['duplicates'].append(a['name'])
            self.form['fields'][a['name']] = dict(tag=tag, type=a.get('type'), multiple='multiple' in a)
        if tag == 'select':
            self.select = a.get('name')
        if tag == 'option' and self.select in ('form[units]', 'form[file_type]', 'form[file_format]'):
            self.option=dict(value=a.get('value'),label='')
            self.form['options'].setdefault(self.select, []).append(self.option)

    def handle_data(self, data):
        if self.option is not None: self.option['label']+=data

    def handle_endtag(self, tag):
        if tag == 'option': self.option=None
        if tag == 'select': self.select=None; self.option=None
        if tag == 'form': self.form=None; self.select=None


def form_contract(body):
    parser=FormParser(); parser.feed(body.decode('utf-8', errors='strict'))
    choices=[f for f in parser.forms if 'form[download_data]' in f['fields']]
    assert len(choices)==1, 'unique download form required'
    f=choices[0]; action=urljoin(URL, f['action'])
    assert action==URL and f['method'].lower()=='post', 'form action/method drift'
    assert not f['hidden'] and not f['duplicates'] and set(f['fields'])==FIELDS, 'unexpected fields/hidden values: STOP before POST'
    assert f['fields']['form[selected_vintage_dates][]']['multiple'], 'multiselect schema drift'
    for key, value, label in (('form[units]', 'lin', 'Levels'),
            ('form[file_type]', '2', 'Observations by Vintage Date, All Observations'),
            ('form[file_format]', 'csv', 'Zipped CSV')):
        matches=[o for o in f['options'].get(key, []) if o['value']==value]
        assert len(matches)==1 and ' '.join(matches[0]['label'].split())==label, 'required public mode/label drift'
    return dict(action_path=urlsplit(action).path, method='POST', field_names=sorted(FIELDS),
                selected_default_cleared=True, payload_sha256=sha256(payload()).hexdigest())


def vintage_header(header):
    assert len(header)==3 and header[0].lower() in ('date', 'observation_date'), 'unexpected FULLsnapshot header'
    dates=[]
    for label in header[1:]:
        match=re.fullmatch(r'VXVCLS_(\d{8}|\d{4}-\d{2}-\d{2})', label)
        assert match, 'wrong series or unsuffixed current fallback'
        text=match.group(1)
        if len(text)==8: text=text[:4]+'-'+text[4:6]+'-'+text[6:]
        date.fromisoformat(text); dates.append(text)
    assert len(set(dates))==2 and set(dates)==set(VINTAGES), 'extra/current/wrong vintages'
    return dates


def zip_metadata(body):
    assert len(body)<=ZIP_LIMIT and body.startswith(b'PK'), 'ZIP required; no HTML/CSV fallback'
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        members=archive.infolist()
        assert 1<=len(members)<=MEMBER_LIMIT, 'ZIP member cap'
        assert sum(m.file_size for m in members)<=UNZIP_LIMIT, 'declared unzip cap'
        names=[]; values={}; observed=0
        for m in members:
            path=PurePosixPath(m.filename)
            assert not path.is_absolute() and '..' not in path.parts and '\\' not in m.filename
            assert '\x00' not in m.orig_filename and str(path)==m.filename.rstrip('/'), 'noncanonical/NUL member'
            assert m.compress_type in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED), 'unsupported ZIP compression'
            assert len(m.filename)<=128 and re.fullmatch(r'[A-Za-z0-9_./-]+',m.filename), 'unsafe member name'
            assert not stat.S_ISLNK(m.external_attr>>16) and not (m.flag_bits&1), 'symlink/encrypted ZIP'
            assert m.filename not in names, 'duplicate ZIP members'
            names.append(m.filename)
        for m in members:
            if m.is_dir(): continue
            with archive.open(m) as stream:
                data=stream.read(UNZIP_LIMIT-observed+1)  # bounded opaque bytes; EOF verifies CRC
                assert not stream.read(1), 'member exceeds bounded read'
            observed+=len(data); assert observed<=UNZIP_LIMIT and len(data)==m.file_size
            values[m.filename]=data
    readmes=[n for n in values if 'readme' in n.lower()]
    csvs=[n for n in values if n.lower().endswith('.csv') and n not in readmes]
    assert len(readmes)==1 and len(csvs)==1 and len(values)==2, 'one README plus one data CSV required'
    readme=values[readmes[0]].decode('utf-8-sig',errors='strict')
    assert 'VXVCLS' in readme, 'README wrong series'
    section=re.search(r'^vintage\s+dates?(?:\s+specified)?\s*:[ \t]*\r?\n(.*)',readme,re.I|re.S|re.M)
    assert section, 'explicit README vintage section required'
    dates=re.findall(r'\b\d{4}-\d{2}-\d{2}\b',section.group(1))
    assert len(dates)==2 and set(dates)==set(VINTAGES), 'README exact vintage pair required'
    first_bytes=values[csvs[0]].partition(b'\n')[0]
    assert len(first_bytes)<=4096, 'bounded header line required before decode'
    first=first_bytes.decode('utf-8-sig',errors='strict').rstrip('\r')
    header=next(csv.reader([first])); order=vintage_header(header)
    return dict(zip_sha256=sha256(body).hexdigest(), member_names=names, uncompressed_bytes=observed,
        readme_sha256=sha256(values[readmes[0]]).hexdigest(), readme_vintages=dates,
        data_member=csvs[0], csv_header=header, vintage_order=order, numeric_values_parsed=False,
        source_model_admission=False, predictor_admission=False)
