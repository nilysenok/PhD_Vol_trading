"""Bounds from the four published synthetic timing records. No strategy calls."""
from hashlib import sha256
from math import isfinite
from pathlib import Path

from perf56 import summarize

PINS = {
    'matrix.jsonl':'1e00bd0e69f1d60ce3d061f6b267a31620dde90493cc501c45a66b11c653e591',
    'stages.jsonl':'cd82c7bae8453ecdc6b8f60fd8c8a8b8d9dbdef843b80fda387af0670d3ebb38',
    'examples.jsonl':'d91923ea0beda91d5d911338649ab7bcdba69eb02d31dfb1412b63391ee9ef20',
    'summarize.py':'99fd11964d74261d01af688bcf7b1719a73cf3798b783891b2293e0b1f1596b6',
}


def bounds(setup, old_checks, checks, old_books, books):
    if not all(isfinite(x) and x>0 for x in (setup,old_checks,checks,old_books,books)):
        raise ValueError('incomplete timing')
    previous=setup+old_checks+old_books
    rest=setup+checks
    # Hold the optimized book time fixed when solving for the other stages.
    allowed=[previous/n-books for n in (3,5)]
    return [previous,rest+books,previous/(rest+books),previous/rest,books,setup,checks,
            *allowed,*[100*(1-t/rest) for t in allowed]]


def report():
    for name,pin in PINS.items():
        summarize.require(sha256((summarize.HERE/name).read_bytes()).hexdigest()==pin,name)
    records=summarize.verify()
    totals=[sum(row[k] for row in records.values()) for k in ('books','tables','rows')]
    summarize.require(totals==[84,1148,18221858],'comparison counts')
    speed,remaining=[],[]
    for strategy in ('S5','S6'):
        records2=[records[strategy,r] for r in summarize.ROLES]
        setup=sum(r['setup_s'] for r in records2)
        checks,books=([sum(r[k][v] for r in records2) for v in summarize.VERSIONS]
                      for k in ('review_s','median_s'))
        b=bounds(setup,*checks,*books)
        for table,values in ((speed,b[:4]),(remaining,b[4:])):
            table.append('| '+' | '.join([strategy]+[f'{n:.2f}'.replace('.',',') for n in values])+' |')
    return speed+remaining


if __name__=='__main__':
    rows=report()
    print(*rows,sep='\n')
    document=Path(__file__).with_name('PERF56_REVIEW.md')
    if document.exists():
        printed=[row for row in document.read_text().splitlines() if row.startswith('| S')]
        summarize.require(printed==rows,'timing report')
