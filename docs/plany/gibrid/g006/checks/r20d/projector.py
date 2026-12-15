"""Byte-structural CSV projection; only six explicitly permitted columns are retained or decoded."""
import csv,io,re
from collections import Counter
HEADER=b'n,pravilo,family,imports,loader_path,entry,status,early_oos,ensemble,module,module_sha256,card,card_sha256,amendment,amendment_sha256,verdict_link,verdict_link_sha256\n'

class ProjectionError(Exception):
    def __init__(self,kind,record=0):self.kind,self.record=kind,record


SELECTED=(0,1,11,12,13,14)

def pairs(read_byte):
    header=bytearray()
    while True:
        b=read_byte()
        if b==b'':raise ProjectionError('HeaderMissingLF',0)
        if len(b)!=1:raise ProjectionError('NonByteReader',0)
        header.extend(b)
        if b==b'\n':break
    if bytes(header)!=HEADER:raise ProjectionError('HeaderMismatch',0)
    record=1;col=0;state='start';selected=[bytearray() for _ in SELECTED];dirty=False
    def append(b):
        if col in SELECTED:selected[SELECTED.index(col)].extend(b)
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
        try:refs=tuple(v.decode('utf-8',errors='strict') for v in selected[2:])
        except UnicodeError:raise ProjectionError('SelectedEncoding',record)from None
        return (number,name)+refs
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
            yield finish();record+=1;col=0;state='start';selected=[bytearray() for _ in SELECTED];dirty=False;continue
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
            yield finish();record+=1;col=0;state='start';selected=[bytearray() for _ in SELECTED];dirty=False;continue
        if b==b'"':
            if state!='start':raise ProjectionError('BareQuote',record)
            state='quoted';continue
        append(b);state='bare'



def collect(iterator,require_full=True):
    unique=[];seen={};duplicates=0;records=0
    for row in iterator:
        records+=1;key=row[:2]
        if key in seen:
            if seen[key]!=row[2:]:raise ProjectionError('inconsistent_duplicate_reference',records)
            duplicates+=1;continue
        seen[key]=row[2:];unique.append(row)
    if require_full:
        counts=Counter(r[0] for r in unique)
        if len(unique)!=1053 or set(counts)!=set(range(150,501)) or any(v!=3 for v in counts.values()):raise ProjectionError('RosterCoverage',records)
    return unique,duplicates,records


def canonical(rows,roster=False):
    out=io.StringIO(newline='');w=csv.writer(out,lineterminator='\n')
    if roster:
        w.writerow(['ordinal','n','pravilo'])
        for i,r in enumerate(rows):w.writerow([i,*r[:2]])
    else:
        w.writerow(['n','pravilo','card','card_sha256','amendment','amendment_sha256']);w.writerows(rows)
    return out.getvalue().encode('utf-8')
