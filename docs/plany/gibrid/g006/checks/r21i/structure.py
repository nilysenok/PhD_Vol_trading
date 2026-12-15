"""Pure structural indexing. Never returns document text or arbitrary tokens."""
import hashlib,re
WORDS='формул|механизм|признак|гипотез|опор|вес|лаг|горизонт|при |если|иначе|прогноз|параметр|окн|масштаб|оценив|коэффиц|контрол|поправ|сигнал|данны|выбор|состав|холодн|истори|время|услови|порог|самос|регуляр|правил|алгоритм|=|∑|Σ|β|θ|√|×|результат|проигр|выигр|потер|qlike|rmse|mae|итог|открыт|full|2019|2022|допуск|проверк'.split('|')
WORDS=tuple(w.lower() for w in WORDS)
class IndexErrorSafe(Exception):
 def __init__(self,kind):self.kind=kind

def index(raw,path,expected):
 if hashlib.sha256(raw).hexdigest()!=expected:raise IndexErrorSafe('sha_mismatch')
 try:raw.decode('utf-8',errors='strict')
 except UnicodeError:raise IndexErrorSafe('invalid_utf8') from None
 rows=[];pos=0
 chunks=raw.split(b'\n')
 for i,chunk in enumerate(chunks):
  if i==len(chunks)-1 and chunk==b'':break
  line=chunk+(b'\n' if i<len(chunks)-1 else b'')
  text=line.decode('utf-8');lower=text.lower();mask=sum(1<<j for j,w in enumerate(WORDS) if w in lower)
  kind='plain';level=None;number=None
  heading=re.match(r'^ {0,3}(#{1,6})[ \t]+',text)
  item=re.match(r'^\s*(?:\*\*)?([0-9]+)[.)](?:[ \t]|\*\*)',text)
  if not text.strip():kind='blank'
  elif heading:kind='heading';level=len(heading.group(1))
  elif item:kind='numbered_item';number=int(item.group(1))
  elif re.match(r'^\s*[-+*][ \t]+',text):kind='bullet_item'
  elif re.match(r'^\s*(```|~~~)',text):kind='fence'
  rows.append(dict(path=path,line=i+1,start=pos,end=pos+len(line),sha256=hashlib.sha256(line).hexdigest(),mask=mask,
   element_type=kind,heading_level=level,item_number=number))
  pos+=len(line)
 assert pos==len(raw)
 return rows
