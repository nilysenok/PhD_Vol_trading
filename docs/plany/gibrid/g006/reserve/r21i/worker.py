"""Isolated structural indexing; no source text ever leaves this process."""
import hashlib,json,re,sys

WORDS=('формул|механизм|признак|гипотез|опор|вес|лаг|горизонт|при |если|иначе|прогноз|'
       'параметр|окн|масштаб|оценив|коэффиц|контрол|поправ|сигнал|данны|выбор|состав|холодн|'
       'истори|время|услови|порог|самос|регуляр|правил|алгоритм|=|∑|Σ|β|θ|√|×|результат|'
       'проигр|выигр|потер|qlike|rmse|mae|итог|открыт|full|2019|2022|допуск|проверк').split('|')
WORDS=tuple(word.lower() for word in WORDS)
HEADING=re.compile(r'^ {0,3}(#{1,6})(?:[ \t]|$)')
POINT=re.compile(r'^ {0,3}([0-9]{1,9})[.)][ \t]+')


class Stop(Exception):pass


def index(raw,expected):
    actual=hashlib.sha256(raw).hexdigest()
    if actual!=expected:raise Stop('DocumentSHA')
    try:raw.decode('utf-8',errors='strict')
    except UnicodeDecodeError:raise Stop('StrictUTF8')
    lines=[];elements=[];start=0;mask_or=0
    pieces=raw.split(b'\n')
    if pieces[-1]==b'':pieces.pop()
    for number,piece in enumerate(pieces,1):
        end=start+len(piece)+(1 if start+len(piece)<len(raw) else 0)
        source=raw[start:end];text=source.decode('utf-8');lower=text.lower()
        mask=sum(1<<j for j,word in enumerate(WORDS) if word in lower)
        row=[number,start,end,hashlib.sha256(source).hexdigest(),mask]
        lines.append(row);mask_or|=mask
        lexical=text.rstrip('\r\n')
        heading=HEADING.match(lexical);point=POINT.match(lexical)
        if heading:elements.append(['heading',len(heading[1]),number,start,end,row[3]])
        elif point:elements.append(['point',int(point[1]),number,start,end,row[3]])
        start=end
    if start!=len(raw):raise Stop('ByteCoverage')
    return dict(sha256=actual,bytes=len(raw),lines=lines,elements=elements,mask_or=mask_or)


if __name__=='__main__':
    try:
        if len(sys.argv)!=2 or re.fullmatch('[0-9a-f]{64}',sys.argv[1]) is None:raise Stop('ExpectedSHA')
        print(json.dumps(index(sys.stdin.buffer.read(),sys.argv[1]),separators=(',',':')))
    except Exception as e:
        print(str(e) if isinstance(e,Stop) else 'StructuralTechnicalError',file=sys.stderr)
        sys.exit(1)
