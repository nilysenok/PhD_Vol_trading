"""Append one reviewed rejection. Other outcomes require their own positive evidence."""
import csv
import sys
import verify as v


def reject(n,attempt):
    v.publish(n,attempt)
    path = v.HERE/'RESULTS.csv'
    rows = list(csv.DictReader(path.open()))
    v.a.require(len(rows)==n-70,'sequence')
    row = [n-69,v.a.digest(v.HERE/'PLAN.csv'),'REJECT']
    for kind in ('REPORT','VERIFY'):
        out = v.HERE/f'{kind}{n}.md'
        if kind=='REPORT':
            v.a.require('## Разбор тройки' in out.read_text(),'review')
        row.extend([out.name,v.a.digest(out)])
    with path.open('a') as f:
        csv.writer(f,lineterminator='\n').writerow(row)


if __name__=='__main__':
    reject(int(sys.argv[1]),sys.argv[2])
