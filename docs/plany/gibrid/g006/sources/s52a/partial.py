"""Section 09 only. No zero imputation for an unavailable response."""
from audit import valid, morning, useful, save, json, Path, sha256
from datetime import datetime
from audit import MSK

for line in Path('FROZEN.sha256').read_text().splitlines():
    d,p=line.split()
    assert d==sha256(Path(p).read_bytes()).hexdigest()
raw=valid('09',json.loads(Path('cdx09.json').read_bytes()))
new={}
days=set()
for stamp,original,mime,digest in sorted(raw):
    if useful((stamp,original,mime,digest)):
        days.add(stamp[:8])
        new.setdefault(digest,stamp[:8])
firstdays=set(new.values())
stats=[]
for year in range(2014,2020):
    a=[r for r in raw if r[0][:4]==str(year)]
    b=[r for r in a if useful(r)]
    stats.append(['09',year,len(a),len(set(map(tuple,a))),
        len({r[0] for r in a}),len({r[0][:8] for r in a}),len({r[0][:6] for r in a}),
        sum(r[2]!='application/pdf' for r in a),sum(r[3] in ('','-') for r in a),
        len(b),len({r[0] for r in b}),len({r[0][:8] for r in b}),len({r[0][:6] for r in b}),
        len({r[3] for r in b}),sum(t[:4]==str(year) for t in new.values()),
        sum(t[:4]==str(year) for t in firstdays)])
cuts=[]
for branch in (2016,2018):
    for year in range(2015,branch+1):
        for month in ((1,) if year==branch else (1,4,7,10)):
            cut=datetime(year,month,1,tzinfo=MSK)
            cuts.append([branch,cut.date().isoformat(),
                         sum(morning(d)<cut for d in days),
                         sum(morning(d)<cut for d in firstdays)])
save('partial_stats09','section year raw unique_rows times days months nonpdf missing pdf_digest_rows valid_times valid_days valid_months distinct_digest first_digest first_days',stats)
save('partial_days09','section utc_date assumed_msk first_digest_day',
     [['09',d,morning(d).isoformat(),int(d in firstdays)] for d in sorted(days)])
save('partial_cuts09','branch cut all09 new09',cuts)
