"""Static, documentary cross-reference. Never infer a missing publication date."""
import csv
from tables import write
with open('notices.csv') as f:
    notice={(r['period'],r['kind']):r for r in csv.DictReader(f)}
with open('inventory.csv') as f: docs=list(csv.DictReader(f))
assert len(docs)==48 and len(notice)==4
for r in docs:
    n=notice.get((r['period'],'release'),{})
    a=notice.get((r['period'],'plan'),{})
    r.update(plan_document=a.get('url',''),results_document=n.get('url',''),
             as_reported=n.get('notice_stamp','') if n.get('posted')=='True' else '',
             coverage='confirmed_posting_not_original_pdf' if n.get('posted')=='True' else 'no_bound_in_primary_scan',
             cancellation_history='not_established',admitted='no')
write('publication.csv',docs,'period kind plan_document results_document as_reported coverage cancellation_history admitted')
