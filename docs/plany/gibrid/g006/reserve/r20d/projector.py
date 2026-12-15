"""Structural CSV projection. Only six explicitly selected fields are decoded."""
import sys

HEADER=(b'n,pravilo,family,imports,loader_path,entry,status,early_oos,ensemble,module,'
        b'module_sha256,card,card_sha256,amendment,amendment_sha256,verdict_link,'
        b'verdict_link_sha256\n')
FIELDS=('n','pravilo','card','card_sha256','amendment','amendment_sha256')
POSITIONS={0:0,1:1,11:2,12:3,13:4,14:5}


class Stop(Exception):
    def __init__(self,kind,record=0):
        self.kind,self.record=kind,record
        super().__init__(kind)


def fail(kind,record=0):raise Stop(kind,record)


def cell(value):
    value=str(value)
    return '"'+value.replace('"','""')+'"' if any(c in value for c in ',"\r\n') else value


def line(values):return (','.join(cell(v) for v in values)+'\n').encode('utf-8')


def project(source,sink):
    header=bytearray()
    while True:
        b=source.read(1)
        if not b:fail('HeaderEOF')
        header.extend(b)
        if b==b'\n':break
        if len(header)>65536:fail('HeaderLimit')
    if bytes(header)!=HEADER:fail('HeaderMismatch')
    sink.write(line(FIELDS))
    def octets():
        while True:
            chunk=source.read(8192)
            if not chunk:return
            yield from chunk
    stream=iter(octets());record=1;column=0;state=0;started=False
    captured=[bytearray() for _ in FIELDS]
    def save(byte):
        if column in POSITIONS:
            v=captured[POSITIONS[column]];v.append(byte)
            if len(v)>1048576:fail('SelectedFieldLimit',record)
    def finish():
        if column!=16:fail('ColumnCount',record)
        try:values=[bytes(v).decode('utf-8') for v in captured]
        except UnicodeDecodeError:fail('SelectedEncoding',record)
        sink.write(line(values))
    for byte in stream:
        started=True
        if state==2:
            if byte==34:state=3
            else:save(byte)
            continue
        if state==3 and byte==34:
            save(byte);state=2;continue
        if byte==44:
            column+=1
            if column>16:fail('ColumnCount',record)
            state=0;continue
        if byte in (10,13):
            if byte==13 and next(stream,None)!=10:fail('RecordEnding',record)
            finish();record+=1;column=0;state=0;started=False
            captured=[bytearray() for _ in FIELDS];continue
        if byte==34:
            if state!=0:fail('UnexpectedQuote',record)
            state=2;continue
        if state==3:fail('AfterQuote',record)
        save(byte);state=1
    if state==2:fail('UnclosedQuote',record)
    if started:finish()
    sink.flush()


if __name__=='__main__':
    try:project(sys.stdin.buffer,sys.stdout.buffer)
    except Stop as e:
        print(e.kind+' record='+str(e.record),file=sys.stderr);sys.exit(1)
    except Exception:
        print('ProjectionTechnicalError record=0',file=sys.stderr);sys.exit(1)
