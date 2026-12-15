"""Isolated positive projection of operation names; never exposes argument text."""
import gzip,hashlib,json,re,sys

WORDS=('формул|механизм|признак|гипотез|опор|вес|лаг|горизонт|при |если|иначе|прогноз|'
       'параметр|окн|масштаб|оценив|коэффиц|контрол|поправ|сигнал|данны|выбор|состав|холодн|'
       'истори|время|услови|порог|самос|регуляр|правил|алгоритм|=|∑|Σ|β|θ|√|×|результат|'
       'проигр|выигр|потер|qlike|rmse|mae|итог|открыт|full|2019|2022|допуск|проверк').split('|')
WORDS=tuple(w.lower() for w in WORDS)
DENIED=('метрик|факт|цель|эффект|значим|отклон|разниц|улучш|ухудш|прош|статист|превосх|ниже|'
        'выше|таблиц|итог|планк|запас|ошибк|отчёт|отчет|валидац|тест|выиг|loss|gain|score|'
        'bootstrap|p-value|holdout|оценоч|2017|2018|2020|2021|2023|2024|2025|2026|http|://').split('|')
PATTERN=r'(?<![\w.])(log1p|log|ln|exp|expm1|sqrt|abs|clip|min|max|mean|median|sum|quantile|sign|tanh|softmax|sigmoid|where|rank|std|var|cov|corr|prod|floor|ceil|round|I)[ \t]*\('
CALL=re.compile(PATTERN)
OPS=(
    'log1p','log','ln','exp','expm1','sqrt','abs','clip','min','max','mean','median','sum','quantile',
    'sign','tanh','softmax','sigmoid','where','rank','std','var','cov','corr','prod','floor','ceil','round','I')
GROUPS=(set('log1p log ln exp expm1 sqrt abs tanh sigmoid'.split()),
        set('clip min max floor ceil round'.split()),
        set('mean median sum quantile softmax where rank prod I'.split()))


class Stop(Exception):
    def __init__(self,kind,line=0):self.kind,self.line=kind,line;super().__init__(kind)


def sha(data):return hashlib.sha256(data).hexdigest()


def positive_calls(text,base):
    accepted=[]
    for match in CALL.finditer(text):
        opening=match.end()-1;depth=0;closing=None
        for i in range(opening,len(text)):
            if text[i]=='(':depth+=1
            elif text[i]==')':
                depth-=1
                if depth==0:closing=i;break
        if closing is None or not text[opening+1:closing].strip():continue
        accepted.append((match.start(1),match.end(1),opening,closing,match.group(1)))
    result=[]
    for start,end,opening,closing,op in accepted:
        nesting=sum(other_open<start<other_close for _,_,other_open,other_close,_ in accepted)
        result.append([base+len(text[:start].encode('utf-8')),base+len(text[:end].encode('utf-8')),op,nesting])
    return result


def extract(raw,config):
    if sha(raw)!=config['sha256'] or len(raw)!=config['bytes']:raise Stop('DocumentIdentity')
    offset=0
    for expected_number,(number,start,end,digest,mask) in enumerate(config['lines'],1):
        if number!=expected_number or start!=offset or not start<end<=len(raw):raise Stop('LineBounds',number)
        cut=raw.find(b'\n',start)
        actual_end=cut+1 if cut>=0 else len(raw)
        if end!=actual_end:raise Stop('LineBoundary',number)
        if sha(raw[start:end])!=digest:raise Stop('LineSHA',number)
        offset=end
    if offset!=len(raw):raise Stop('LineCoverage')
    try:raw.decode('utf-8',errors='strict')
    except UnicodeDecodeError:raise Stop('StrictUTF8')
    eligible=matched=0;calls=[]
    for number,start,end,digest,mask in config['lines']:
        text=raw[start:end].decode('utf-8');lower=text.lower()
        actual_mask=sum(1<<j for j,word in enumerate(WORDS) if word in lower)
        if mask!=actual_mask:raise Stop('LineMask',number)
        if mask>>39 or any(word in lower for word in DENIED):continue
        eligible+=1;found=positive_calls(text,start)
        if found:matched+=1
        calls.extend([[number,*row] for row in found])
    unique=sorted({r[3] for r in calls})
    return dict(sha256=config['sha256'],bytes=len(raw),calls=calls,
                summary=dict(eligible=eligible,matched=matched,calls=len(calls),
                             nested=sum(r[4]>0 for r in calls),ops='|'.join(unique)))


if __name__=='__main__':
    try:
        with gzip.open(sys.argv[1],'rt',encoding='utf-8') as f:config=json.load(f)[sys.argv[2]]
        print(json.dumps(extract(sys.stdin.buffer.read(),config),separators=(',',':')))
    except Exception as e:
        if isinstance(e,Stop):print(e.kind+' line='+str(e.line),file=sys.stderr)
        else:print('ExtractionTechnicalError line=0',file=sys.stderr)
        sys.exit(1)
