"""Streaming structural CSV parser; only the two whitelisted fields survive."""
import sys

HEADER=(b'n,pravilo,family,imports,loader_path,entry,status,early_oos,ensemble,module,'
        b'module_sha256,card,card_sha256,amendment,amendment_sha256,verdict_link,'
        b'verdict_link_sha256\n')


class ProjectionError(Exception):
    def __init__(self,kind,record):
        self.kind,self.record=kind,record
        super().__init__(kind)


def fail(kind,record):raise ProjectionError(kind,record)


def cell(value):
    if any(c in value for c in ',"\r\n'):
        return '"'+value.replace('"','""')+'"'
    return value


def line(values):return (','.join(cell(str(x)) for x in values)+'\n').encode('utf-8')


def project(source,sink):
    header=bytearray()
    while True:
        b=source.read(1)
        if not b:fail('HeaderEOF',0)
        header.extend(b)
        if b==b'\n':break
        if len(header)>65536:fail('HeaderLimit',0)
    if bytes(header)!=HEADER:fail('HeaderMismatch',0)
    sink.write(b'n,pravilo\n')
    def octets():
        while True:
            chunk=source.read(8192)
            if not chunk:return
            yield from chunk
    stream=iter(octets())
    record=1;column=0;state=0;started=False;captured=[bytearray(),bytearray()]
    def save(byte):
        if column<2:
            captured[column].append(byte)
            if len(captured[column])>1048576:fail('IdentifierLimit',record)
    def finish():
        if column!=16:fail('ColumnCount',record)
        try:values=[bytes(v).decode('utf-8') for v in captured]
        except UnicodeDecodeError:fail('IdentifierEncoding',record)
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
            captured=[bytearray(),bytearray()];continue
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
    except ProjectionError as e:
        print(e.kind+' record='+str(e.record),file=sys.stderr)
        sys.exit(1)
    except Exception:
        print('ProjectionTechnicalError record=0',file=sys.stderr)
        sys.exit(1)
