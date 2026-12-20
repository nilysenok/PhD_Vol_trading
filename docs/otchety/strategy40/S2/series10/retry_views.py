"""Preserve interrupted slots and distinguish the second numerical evaluation."""
import csv
from io import StringIO
from .study import rows as original,sheet as first
from .register import outcomes as original_outcomes


def label(n):
    return '423b' if n==423 else str(n)


def rows(n):
    base=original(n)
    if n!=423:
        return base
    pending={k:t for k,t in base.items() if t[0]=='screen'}
    repeated={k.replace('.v1.screen.','.v2.screen.'):t for k,t in pending.items()}
    active={k:t for k,t in base.items() if t[0]=='run'}
    result={**pending,**repeated,**active}
    assert (len(pending),len(repeated),len(active),len(result))==(88,88,715,891)
    return result


def sheet(n):
    if n!=423:
        return first(n)
    output=StringIO()
    w=csv.writer(output,lineterminator='\n')
    w.writerow(['id','role','environment','target','metric','family'])
    for key,value in rows(n).items():
        w.writerow([key,*value])
    return output.getvalue()


def extend(n,text):
    if n!=423:
        return text
    values=list(csv.reader(StringIO(text)))
    output=StringIO()
    w=csv.writer(output,lineterminator='\n')
    w.writerow(values[0])
    for key,row in original(n).items():
        if row[0]=='screen':
            w.writerow([key,'s423a','','','incomplete','',1.,row[-1]])
    for row in values[1:]:
        w.writerow([row[0].replace('.v1.screen.','.v2.screen.'),*row[1:]])
    result=output.getvalue()
    assert [r['id'] for r in csv.DictReader(StringIO(result))]==list(rows(n))
    return result


def outcomes(n,pre,summary,ids):
    return extend(n,original_outcomes(n,pre,summary,ids))


if __name__=='__main__':
    print(sheet(423),end='')
