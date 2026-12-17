"""Independent ZIP metadata reader; no downloader imports or numeric conversion."""
from dataclasses import dataclass
from pathlib import PurePosixPath
from hashlib import sha256
import io,zipfile,stat,csv,re

class ParityStop(RuntimeError):
    def __init__(self,message,details=None):
        super().__init__(message);self.details=details or {}

def need(ok,why):
    if not ok:raise ParityStop(why)

@dataclass(frozen=True)
class Schema:
    series:str
    vintages:tuple
    window_start:str
    window_end:str
    readme_member:str
    data_member:str
    delimiter:str=','
    date_header:str='observation_date'
    missing:tuple=('.', '')
    max_zip:int=512000
    max_uncompressed:int=5000000


def vintage_labels(labels,series,vintages):
    from datetime import date
    parsed=[]
    for value in labels:
        match=re.fullmatch(re.escape(series)+r'_(\d{8}|\d{4}-\d{2}-\d{2})',value)
        need(match is not None,'wrong/unsuffixed series header')
        d=match.group(1)
        if len(d)==8:d=d[:4]+'-'+d[4:6]+'-'+d[6:]
        try:date.fromisoformat(d)
        except ValueError as e:raise ParityStop('invalid header vintage') from e
        parsed.append(d)
    need(len(parsed)==len(vintages) and len(set(parsed))==len(parsed) and set(parsed)==set(vintages),'wrong/current/extra vintages')
    return tuple(parsed)

def inspect(blob,schema):
    need(isinstance(blob,bytes) and len(blob)<=schema.max_zip and blob.startswith(b'PK'),'ZIP type/size')
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            entries=archive.infolist();names=[e.filename for e in entries]
            need(len(names)==2 and len(set(names))==2,'exact two unique ZIP members')
            need(set(names)=={schema.readme_member,schema.data_member},'unexpected ZIP member set')
            declared=sum(e.file_size for e in entries);need(declared<=schema.max_uncompressed,'unzip declared size')
            payload={}
            for e in entries:
                p=PurePosixPath(e.filename)
                need(not p.is_absolute() and '..' not in p.parts and '\\' not in e.filename,'unsafe member path')
                need(not(e.flag_bits&1) and not stat.S_ISLNK(e.external_attr>>16) and not e.is_dir(),'encrypted/symlink/directory')
                need(e.filename==e.orig_filename and e.compress_type in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED),'ZIP name/compression')
                with archive.open(e) as stream:data=stream.read(schema.max_uncompressed+1)
                need(len(data)==e.file_size and len(data)<=schema.max_uncompressed,'member actual size')
                payload[e.filename]=data  # CRC checked by full bounded ZIP read, not numeric parse
            need(sum(map(len,payload.values()))<=schema.max_uncompressed,'unzip observed size')
    except (zipfile.BadZipFile,RuntimeError) as e:raise ParityStop('ZIP integrity') from e
    try:readme=payload[schema.readme_member].decode('utf-8-sig')
    except UnicodeError as e:raise ParityStop('README encoding') from e
    series_lines=re.findall(r'^Series ID:\s*(.*?)\s*$',readme,re.M)
    need(series_lines==[schema.series],'README exact unique series identity')
    modes=re.findall(r'^Output Format:\s*(.*?)\s*$',readme,re.M)
    need(modes==['Observations by Vintage Date, All Observations'],'README exact unique output mode')
    need(re.search(r'^Units\s*\nIndex\s+',readme,re.M) is not None,'README index units')
    need(re.search(r'^Frequency\s*\nDaily, Close\s+',readme,re.M) is not None,'README daily close frequency')
    lines=[x.strip() for x in readme.splitlines()]
    markers=[i for i,x in enumerate(lines) if re.fullmatch(r'Vintage Dates(?: Specified)?:?',x,re.I)]
    need(len(markers)==1,'README exact vintage footer absent/duplicate')
    dates=[];closed=False
    for line in lines[markers[0]+1:]:
        if not line:continue
        if re.fullmatch('-+',line):
            if dates:closed=True
            continue
        need(not closed and re.fullmatch(r'\d{4}-\d{2}-\d{2}',line) is not None,'README unexpected footer token')
        dates.append(line)
    need(len(dates)==len(schema.vintages) and set(dates)==set(schema.vintages),'README exact vintage set')
    first,separator,rest=payload[schema.data_member].partition(b'\n')
    need(len(first)<=4096,'bounded header line')
    try:header=next(csv.reader([first.decode('utf-8-sig').rstrip('\r')],delimiter=schema.delimiter),[])
    except (UnicodeError,csv.Error) as e:raise ParityStop('header encoding/schema') from e
    need(header and header[0]==schema.date_header,'date header')
    order=vintage_labels(header[1:],schema.series,schema.vintages)
    return dict(zip_sha256=sha256(blob).hexdigest(),member_names=names,header=header,vintage_order=order,
        readme_sha256=sha256(payload[schema.readme_member]).hexdigest(),declared_uncompressed=declared,
        data_remainder=rest if separator else b'',numeric_values_parsed=False)
