"""Byte-structural CSV projection; only columns0,1 are retained or decoded."""
import csv,io,re
from collections import Counter
HEADER=b'n,pravilo,family,imports,loader_path,entry,status,early_oos,ensemble,module,module_sha256,card,card_sha256,amendment,amendment_sha256,verdict_link,verdict_link_sha256\n'

class ProjectionError(Exception):
    def __init__(self,kind,record=0):self.kind,self.record=kind,record


def pairs(read_byte):
    header=bytearray()
    while True:
        b=read_byte()
        if b==b'':raise ProjectionError('HeaderMissingLF',0)
        if len(b)!=1:raise ProjectionError('NonByteReader',0)
        header.extend(b)
        if b==b'\n':break
    if bytes(header)!=HEADER:raise ProjectionError('HeaderMismatch',0)
    record=1;col=0;state='start';selected=[bytearray(),bytearray()];dirty=False
    def append(b):
        if col<2:selected[col].extend(b)
    def field():
        nonlocal col
        col+=1
        if col>17:raise ProjectionError('TooManyColumns',record)
    def finish():
        if col!=17:raise ProjectionError('ColumnCount',record)
        try:
            first=selected[0].decode('ascii',errors='strict')
            name=selected[1].decode('utf-8',errors='strict')
        except UnicodeError:raise ProjectionError('SelectedEncoding',record)from None
        if not re.fullmatch(r'[0-9]+',first):raise ProjectionError('InvalidInteger',record)
        number=int(first)
        if not 150<=number<=500:raise ProjectionError('NumberRange',record)
        if name=='':raise ProjectionError('EmptyName',record)
        return number,name
    while True:
        b=read_byte()
        if b==b'':
            if state=='quoted':raise ProjectionError('UnclosedQuote',record)
            if state=='cr':raise ProjectionError('CRWithoutLF',record)
            if dirty:
                field();yield finish()
            return
        if len(b)!=1:raise ProjectionError('NonByteReader',record)
        dirty=True
        if state=='cr':
            if b!=b'\n':raise ProjectionError('CRWithoutLF',record)
            yield finish();record+=1;col=0;state='start';selected=[bytearray(),bytearray()];dirty=False;continue
        if state=='quoted':
            if b==b'"':state='closed'
            else:append(b)
            continue
        if state=='closed'and b==b'"':append(b);state='quoted';continue
        if state=='closed'and b not in (b',',b'\n',b'\r'):raise ProjectionError('AfterQuote',record)
        if b==b',':field();state='start';continue
        if b in (b'\n',b'\r'):
            field()
            if b==b'\r':state='cr';continue
            yield finish();record+=1;col=0;state='start';selected=[bytearray(),bytearray()];dirty=False;continue
        if b==b'"':
            if state!='start':raise ProjectionError('BareQuote',record)
            state='quoted';continue
        append(b);state='bare'


def collect(iterator,require_full=True):
    unique=[];seen=set();duplicates=0;records=0
    for number,name in iterator:
        records+=1;key=number,name
        if key in seen:duplicates+=1;continue
        seen.add(key);unique.append(key)
    if require_full:
        counts=Counter(n for n,p in unique)
        if len(unique)!=1053 or set(counts)!=set(range(150,501))or any(v!=3 for v in counts.values()):raise ProjectionError('RosterCoverage',records)
    return unique,duplicates,records


def canonical(unique):
    stream=io.StringIO(newline='');w=csv.writer(stream,lineterminator='\n',quoting=csv.QUOTE_MINIMAL)
    w.writerow(['ordinal','n','pravilo'])
    for i,(number,name)in enumerate(unique):w.writerow([i,number,name])
    return stream.getvalue().encode('utf-8')
