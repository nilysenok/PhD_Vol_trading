"""Document-only audit: no model imports, panels, network or R22 access."""
from pathlib import Path
import collections
import csv
import hashlib
import json
import re
from urllib.parse import unquote

BASE = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
errors = []

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def document(rel):
    p = (BASE / rel).resolve()
    if not p.is_relative_to(BASE.resolve()):
        raise ValueError('outside document tree: ' + rel)
    if any(x.lower() in {'.claude', 'r22'} for x in p.parts):
        raise ValueError('excluded area: ' + rel)
    if p.suffix != '.md':
        raise ValueError('not a document: ' + rel)
    return p

def rows(name):
    with (BASE / name).open(newline='') as f:
        return list(csv.DictReader(f))

inv = rows('review_800/inventory.csv')
prior = rows('review_700/inventory.csv')
ver = rows('review_800/verification.csv')
if [int(a['round']) for a in inv] != list(range(1, 801)):
    errors.append('inventory round coverage/order')
if inv[:700] != prior:
    errors.append('first 700 differ from prior inventory')
checked = {}
for a in inv:
    for key, hk in [('document', 'sha256'), ('card', 'card_sha256')]:
        if not a[key]:
            if a[hk]: errors.append('SHA without path: ' + a['round'])
            continue
        p = document(a[key])
        if not p.is_file():
            errors.append('missing: ' + a[key]); continue
        actual = checked.setdefault(a[key], sha(p))
        if actual != a[hk]:
            errors.append('SHA mismatch: ' + a[key])
for a in ver:
    p = document(a['path'])
    if not p.is_file():
        errors.append('missing verification: ' + a['path']); continue
    actual = checked.setdefault(a['path'], sha(p))
    if actual != a['sha256']:
        errors.append('SHA verification: ' + a['path'])

roles = collections.Counter(a['role'] for a in ver)
coverage = collections.Counter(int(a['round']) for a in ver if a['role'] == 'verification')
if roles != {'verification': 101, 'amendment': 11}:
    errors.append('verification role counts')
if set(coverage) != set(range(701, 801)) or coverage[749] != 2 or any(v != 1 for k,v in coverage.items() if k != 749):
    errors.append('verification coverage and double 749')
if len({a['document'] for a in inv}) != 468:
    errors.append('distinct report count')
if any(a['card'] for a in inv[:500]):
    errors.append('unexpected card in first 500')

links = []
for rel in ['review_800/REVIZIYA.md', 'g006/knowledge/CRITIQUE800_POST.md']:
    p = document(rel)
    text = p.read_text()
    for u in re.findall(r'\]\(([^)]+)\)', text):
        if u.startswith(('https://', 'http://', '#')):
            links.append({'from': rel, 'link': u, 'kind': 'external_not_requested'}); continue
        target = (p.parent / unquote(u.split('#')[0])).resolve()
        if not target.is_relative_to(BASE.resolve()) or any(x.lower() in {'.claude','r22'} for x in target.parts):
            errors.append('link forbidden: ' + u); continue
        exists = target.is_file()
        links.append({'from':rel, 'link':u, 'kind':'local', 'exists':exists})
        if not exists: errors.append('broken local link: ' + u)

replay = (HERE / 'replay.txt').read_text()
for filename in ['inventory.csv', 'verification.csv']:
    h = sha(HERE / filename)
    if not re.search(re.escape(h) + r'\s+review_800/' + re.escape(filename), replay):
        errors.append('replay hash: ' + filename)
log = (HERE / 'JOINT_701_800.txt').read_text()
if not re.search(r'\b492 passed in 102\.86s',log):
    errors.append('test log summary')
tests_root = BASE.parents[2] / 'tests' / 'gl3v_gibrid'
test_paths = [tests_root / ('test_queue%d.py' % n) for n in range(701, 801)]
missing_tests = [str(p.relative_to(BASE.parents[2])) for p in test_paths if not p.is_file()]
if missing_tests: errors.append('missing synthetic test file(s)')
post = document('g006/knowledge/CRITIQUE800_POST.md').read_text()
if '0/9' in post:
    errors.append('ambiguous 793 count 0/9 remains')

result = {
 'scope':'documents only; no panels, model implementation, network, R22 or test execution',
 'status':'PASS' if not errors else 'FAIL',
 'errors': errors,
 'inventory_rows':len(inv), 'distinct_reports':len({a['document'] for a in inv}),
 'prior_rows_equal': inv[:700] == prior,
 'empty_cards_first_500':sum(not a['card'] for a in inv[:500]),
 'verification_rows':len(ver), 'roles':dict(roles),
 'verification_rounds':len(coverage), 'verification_749':coverage[749],
 'unique_hashed_documents':len(checked),
 'synthetic_log':'492 passed in 102.86s; execution itself not independently repeated',
 'synthetic_files_present':100-len(missing_tests),
 'missing_test_files':missing_tests,
 'links':links,
 'input_sha':{str(p.relative_to(BASE)):sha(p) for p in [HERE/'inventory.csv', HERE/'verification.csv',HERE/'replay.txt',HERE/'JOINT_701_800.txt',BASE/'review_700/inventory.csv',BASE/'review_800/REVIZIYA.md',BASE/'g006/knowledge/CRITIQUE800_POST.md']},
 'script_sha256':sha(Path(__file__)),
}
print(json.dumps(result,ensure_ascii=False,indent=2))
