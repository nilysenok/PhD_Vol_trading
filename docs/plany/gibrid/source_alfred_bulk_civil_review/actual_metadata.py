"""Literal carrier metadata only; CSV observation bytes remain opaque."""
from datetime import date
from hashlib import sha256
from pathlib import PurePosixPath
import csv,io,re,stat,zipfile


def inspect(blob,row):
    assert len(blob)<=512000 and blob.startswith(b'PK')
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        infos=archive.infolist();assert len(infos)==2 and sum(x.file_size for x in infos)<=5000000
        names=[];values={}
        for item in infos:
            name=item.filename;p=PurePosixPath(name)
            assert not p.is_absolute() and '..' not in p.parts and '\\' not in name
            assert '\x00' not in item.orig_filename and p.as_posix()==name
            assert len(name)<=128 and re.fullmatch('[A-Za-z0-9_./-]+',name)
            assert name not in names and not item.is_dir() and not stat.S_ISLNK(item.external_attr>>16)
            assert not(item.flag_bits&1) and item.compress_type in (0,8);names.append(name)
        for item in infos:
            with archive.open(item) as source:
                value=source.read(5000001);assert not source.read(1)
            assert len(value)==item.file_size;values[item.filename]=value
    readmes=[n for n in names if 'readme' in n.lower()]
    data=[n for n in names if n.endswith('.csv') and n not in readmes]
    assert len(readmes)==len(data)==1
    text=values[readmes[0]].decode('utf-8-sig')
    assert re.search(r'^Series ID:\s*'+re.escape(row['series'])+r'\s*$',text,re.M)
    assert re.search(r'^Output Format:[ \t]*Observations by Vintage Date, All Observations[ \t]*\r?$',text,re.M)
    unit=re.search(r'^Units[ \t]*\r?\n(.*?)^Frequency[ \t]*\r?$',text,re.M|re.S);assert unit
    current=re.findall(r'^([^\r\n]+?)[ \t]+(\d{4}-\d{2}-\d{2})[ \t]+Current[ \t]*\r?$',unit[1],re.M)
    assert len(current)==1 and current[0][0]=='Index'
    frequency=re.search(r'^Frequency[ \t]*\r?\nDaily, Close[ \t]+(\d{4}-\d{2}-\d{2})[ \t]+Current[ \t]*\r?$',text,re.M);assert frequency
    us,fs=date.fromisoformat(current[0][1]),date.fromisoformat(frequency[1])
    assert str(us)<=row['obs_start'] and str(fs)<=row['obs_start']
    section=re.search(r'^Vintage Dates(?: Specified)?:\s*\n(.*)',text,re.I|re.M|re.S);assert section
    ds=re.findall(r'\b\d{4}-\d{2}-\d{2}\b',section[1]);expected=row['vintages'].split()
    assert len(ds)==len(set(ds))==len(expected) and set(ds)==set(expected)
    # Only the first CSV line is decoded; all observation rows remain opaque.
    first=values[data[0]].partition(b'\n')[0];assert len(first)<=4096
    header=next(csv.reader([first.decode('utf-8-sig').rstrip('\r')]))
    assert header[0].lower() in ('observation_date','date') and len(header)==len(expected)+1
    order=[]
    for label in header[1:]:
        match=re.fullmatch(re.escape(row['series'])+r'_(\d{8}|\d{4}-\d{2}-\d{2})',label);assert match
        d=match[1];d=d if len(d)==10 else d[:4]+'-'+d[4:6]+'-'+d[6:]
        date.fromisoformat(d);order.append(d)
    assert len(set(order))==len(expected) and set(order)==set(expected)
    return dict(series=row['series'],zip_sha256=sha256(blob).hexdigest(),member_names=names,
        member_sha256={k:sha256(v).hexdigest() for k,v in values.items()},
        uncompressed_bytes=sum(map(len,values.values())),data_member=data[0],header=header,
        vintage_order=order,readme_vintages=ds,requested_window=[row['obs_start'],row['obs_end']],
        attributes=dict(units='Index',units_since=str(us),frequency='Daily, Close',frequency_since=str(fs),
            output_format='Observations by Vintage Date, All Observations'),
        actual_row_window_verified=False,numeric_values_parsed=False)
