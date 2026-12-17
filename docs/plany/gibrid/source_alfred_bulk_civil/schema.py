"""Parameterized FULLsnapshot metadata. No CSV observation values interpreted."""
from hashlib import sha256
from datetime import date
import csv,io,re,stat,zipfile
from pathlib import PurePosixPath
from urllib.parse import urljoin
from docs.plany.gibrid.source_alfred_bulk_pilot.contract import FormParser,FIELDS
from .spec import url,ZIP_CAP,UNZIP_CAP


def form(body,series):
    p=FormParser();p.feed(body.decode('utf-8'))
    choices=[f for f in p.forms if 'form[download_data]' in f['fields']]
    assert len(choices)==1
    f=choices[0]
    assert f['method'].lower()=='post' and urljoin(url(series),f['action'])==url(series)
    assert not f['hidden'] and not f['duplicates'] and set(f['fields'])==FIELDS
    assert f['fields']['form[selected_vintage_dates][]']['multiple']
    for k,v,label in (('form[units]','lin',{'VIXCLS':'Levels','VXVCLS':'Index'}[series]),('form[file_type]','2','Observations by Vintage Date, All Observations'),('form[file_format]','csv','Zipped CSV')):
        matches=[o for o in f['options'].get(k,[]) if o['value']==v]
        assert len(matches)==1 and ' '.join(matches[0]['label'].split())==label
    return dict(series=series,method='POST',default_selection_cleared=True)


def members(body):
    assert len(body)<=ZIP_CAP and body.startswith(b'PK')
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        infos=archive.infolist();assert 1<=len(infos)<=8 and sum(m.file_size for m in infos)<=UNZIP_CAP
        names=set()
        for m in infos:
            p=PurePosixPath(m.filename)
            assert not p.is_absolute() and '..' not in p.parts and '\\' not in m.filename
            assert '\x00' not in m.orig_filename and str(p)==m.filename.rstrip('/')
            assert len(m.filename)<=128 and re.fullmatch(r'[A-Za-z0-9_./-]+',m.filename)
            assert m.filename not in names and not stat.S_ISLNK(m.external_attr>>16) and not(m.flag_bits&1)
            assert m.compress_type in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED)
            names.add(m.filename)
        out={};total=0
        for m in infos:
            if m.is_dir():continue
            with archive.open(m) as stream:
                value=stream.read(UNZIP_CAP-total+1);assert not stream.read(1)
            total+=len(value);assert total<=UNZIP_CAP and len(value)==m.file_size
            out[m.filename]=value
    return out


def header_order(header,row):
    expected=row['vintages'].split();assert len(header)==len(expected)+1 and header[0].lower() in ('observation_date','date')
    ds=[]
    for label in header[1:]:
        m=re.fullmatch(re.escape(row['series'])+r'_(\d{8}|\d{4}-\d{2}-\d{2})',label);assert m
        d=m.group(1);d=d if len(d)==10 else d[:4]+'-'+d[4:6]+'-'+d[6:]
        date.fromisoformat(d);ds.append(d)
    assert len(set(ds))==len(expected) and set(ds)==set(expected)
    return ds


def attributes(text,row):
    assert re.search(r'^Output Format:[ \t]*Observations by Vintage Date, All Observations[ \t]*\r?$',text,re.M)
    unit=re.search(r'^Units[ \t]*\r?\n(.*?)^Frequency[ \t]*\r?$',text,re.M|re.S);assert unit
    current=re.findall(r'^([^\r\n]+?)[ \t]+(\d{4}-\d{2}-\d{2})[ \t]+Current[ \t]*\r?$',unit.group(1),re.M)
    assert len(current)==1 and current[0][0]=='Index'
    frequency=re.search(r'^Frequency[ \t]*\r?\nDaily, Close[ \t]+(\d{4}-\d{2}-\d{2})[ \t]+Current[ \t]*\r?$',text,re.M)
    assert frequency
    # Current attribute definitions must cover the entire requested window;
    # historic unit rows are metadata, not permission to rescale observations.
    unit_start=date.fromisoformat(current[0][1]);frequency_start=date.fromisoformat(frequency.group(1))
    assert str(unit_start)<=row['obs_start'] and str(frequency_start)<=row['obs_start']
    return dict(units='Index',units_since=str(unit_start),frequency='Daily, Close',
                frequency_since=str(frequency_start),output_format='Observations by Vintage Date, All Observations')


def metadata(body,row):
    values=members(body); readmes=[n for n in values if 'readme' in n.lower()]
    data=[n for n in values if n.endswith('.csv') and n not in readmes]
    assert len(readmes)==len(data)==1 and len(values)==2
    text=values[readmes[0]].decode('utf-8-sig')
    assert re.search(r'^Series ID:\s*'+re.escape(row['series'])+r'\s*$',text,re.M)
    checked_attributes=attributes(text,row)
    section=re.search(r'^Vintage Dates(?: Specified)?:\s*\n(.*)',text,re.I|re.M|re.S);assert section
    ds=re.findall(r'\b\d{4}-\d{2}-\d{2}\b',section.group(1));assert len(ds)==len(set(ds))==len(row['vintages'].split())
    assert set(ds)==set(row['vintages'].split())
    first=values[data[0]].partition(b'\n')[0];assert len(first)<=4096
    header=next(csv.reader([first.decode('utf-8-sig').rstrip('\r')]));order=header_order(header,row)
    return dict(series=row['series'],zip_sha256=sha256(body).hexdigest(),member_names=list(values),
        member_sha256={k:sha256(v).hexdigest() for k,v in values.items()},uncompressed_bytes=sum(map(len,values.values())),
        data_member=data[0],header=header,vintage_order=order,readme_vintages=ds,
        requested_window=[row['obs_start'],row['obs_end']],attributes=checked_attributes,
        actual_row_window_verified=False,numeric_values_parsed=False)
