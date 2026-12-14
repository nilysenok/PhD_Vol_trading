"""Second HTML backend checks all first annual plan samples, no attachments."""
from pathlib import Path
import csv
import hashlib
import sys
from lxml import html
root=Path(__file__).parent
with (root/'TEXT_PLAN_AUDIT_FIRST.csv').open() as stream:first=list(csv.DictReader(stream))
with (root/'TEXT_PLAN_AUDIT_MANIFEST.csv').open() as stream:paths={(row['year'],row['id']):row for row in csv.DictReader(stream)}
for row in first:
 meta=paths[row['year'],row['id']];body=Path(meta['path']).read_bytes();assert hashlib.sha256(body).hexdigest()==meta['sha256']
 tree=html.fromstring(body);detail=tree.xpath('//*[contains(concat(" ",normalize-space(@class)," ")," detail-news ")]')[0]
 normalize=lambda cell:' '.join((cell.text_content() if '--text-content' in sys.argv else ' '.join(cell.itertext())).split())
 for label,col in [('Форма проведения собрания','meeting_form'),('Дата фиксации','record_date')]:
  vals=[]
  for tr in detail.xpath('.//tr'):
   cells=tr.xpath('./td|./th')
   if len(cells)==2 and normalize(cells[0])==label:vals.append(normalize(cells[1]))
  vals=set(filter(None,vals));assert len(vals)<=1
  value=next(iter(vals),'');assert value==row[col],(row['year'],row['id'],label,value,row[col])
 print('PASS independent lxml sample',row['year'],row['id'])
assert len(first)==11
print('PASS 2014 has no plan sample; all 11 available first annual samples, two exact fields, verified SHA')
