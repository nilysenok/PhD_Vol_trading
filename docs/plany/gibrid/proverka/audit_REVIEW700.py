"""Document-only audit; no imports of executor modules or panel readers."""
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

BASE = Path(__file__).resolve().parent.parent
ROOT = BASE.parents[2]
REV = sys.argv[1] if len(sys.argv) > 1 else '2114ae871'
CACHE = {}
FAIL = []


def get(rel):
    p = PurePosixPath(rel)
    assert not p.is_absolute() and '..' not in p.parts
    assert p.suffix in ('.md', '.csv', '.txt') and '.claude' not in p.parts
    if rel not in CACHE:
        CACHE[rel] = subprocess.check_output(
            ['git', 'show', f'{REV}:docs/plany/gibrid/{rel}'], cwd=ROOT)
    return CACHE[rel]


def text(rel):
    return get(rel).decode('utf-8')


def rows(rel):
    return list(csv.DictReader(io.StringIO(text(rel))))


def check(ok, label):
    if not ok:
        FAIL.append(label)


def digest(rel, expected, label):
    try:
        check(hashlib.sha256(get(rel)).hexdigest() == expected, label)
    except (subprocess.CalledProcessError, AssertionError, UnicodeError):
        FAIL.append(label + ':unavailable_or_forbidden')


def main():
    branch = subprocess.check_output(
        ['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
    assert branch == 'gl3-v-gibrid' and ROOT.name == 'PhD_Vol_trading_gl3v_gibrid'
    full_rev = subprocess.check_output(
        ['git', 'rev-parse', REV], cwd=ROOT, text=True).strip()
    inv = rows('review_700/inventory.csv')
    old = rows('review_600/inventory.csv')
    ver = rows('review_700/verification.csv')
    check([int(r['round']) for r in inv] == list(range(1, 701)), 'inventory_axis')
    check([int(r['round']) for r in old] == list(range(1, 601)), 'old_axis')
    check(inv[:600] == old, 'inheritance600_exact')
    for r in inv:
        n = r['round']
        digest(r['document'], r['sha256'], f'document_sha:{n}')
        check(bool(r['card']) == bool(r['card_sha256']), f'card_pair:{n}')
        if r['card']:
            digest(r['card'], r['card_sha256'], f'card_sha:{n}')
        if int(n) > 600:
            check(r['document'] == f'deep_{n}/ANALIZ.md', f'new_document:{n}')
    check(Counter(r['role'] for r in ver) ==
          {'verification': 100, 'amendment': 7}, 'verification_roles')
    check(sorted(int(r['round']) for r in ver if r['role'] == 'verification') ==
          list(range(601, 701)), 'verification_axis')
    check(len({(r['round'], r['role'], r['path']) for r in ver}) == len(ver),
          'verification_duplicate')
    for r in ver:
        check(601 <= int(r['round']) <= 700, 'verification_range')
        digest(r['path'], r['sha256'], 'verification_sha:' + r['path'])
    report = text('review_700/REVIZIYA.md')
    refs = re.findall(r'\[[^\]]+\]\(([^)]+)\)', report)
    local = []
    for target in refs:
        if target.startswith(('https://', 'http://')):
            continue
        target = target.split('#', 1)[0]
        normalized = []
        for part in ('review_700/' + target).split('/'):
            if part == '..':
                assert normalized
                normalized.pop()
            elif part not in ('', '.'):
                normalized.append(part)
        path = '/'.join(normalized)
        assert '.claude' not in normalized
        ok = subprocess.run(['git', 'cat-file', '-e',
                             f'{REV}:docs/plany/gibrid/{path}'],
                            cwd=ROOT, capture_output=True).returncode == 0
        check(ok, 'report_link:' + target)
        local.append(path)
    check('77 passed' in text('review_700/tests.txt'), 'test_record77')
    replay_check = None
    if '(replay.txt)' in report:
        replay = text('review_700/replay.txt')
        signatures = re.findall(
            r'^([0-9a-f]{64})  (tests/gl3v_gibrid/test_queue(\d+)\.py)$',
            replay, re.MULTILINE)
        check([int(n) for _, _, n in signatures] == list(range(691, 701)),
              'replay_signature_roster')
        command = next((s for s in replay.splitlines()
                        if 'python3 -W error -m pytest -q ' in s), '')
        check(bool(command), 'replay_command')
        check(re.findall(r'test_queue(\d+)\.py', command) ==
              [str(n) for n in range(691, 701)], 'replay_command_roster')
        for token in ['Python 3.9.6', 'pytest 8.4.2', '2.0.2 2.3.3',
                      '77 passed in 23.08s',
                      'ba9b4e2f16c207ba927da640a51867dee8278144']:
            check(token in replay, 'replay_metadata:' + token)
        replay_check = 'documented_command_versions_10_signatures_77_passed'
    claims = {
        'H152_reference': ('OTCHET_krugi_696_698.md',
                           ['0,391451', '0,310', '0,11639', '0,19699']),
        'old_pool': ('review_600/REVIZIYA.md',
                     ['1013', '1053', '983', '14,91', '15,55%',
                      '0,177863', '114', '0,314129']),
        'R1': ('g006/reserve/R1_FINDINGS.md', ['983', '14,91', '15,55']),
        '699': ('deep_699/ANALIZ.md',
                 ['75%', '72%', '1404', '151 006', '0/18']),
        '700': ('deep_700/ANALIZ.md',
                 ['24', '20', '19', '72', '151 006', '0,015765', '0,108882']),
    }
    for name, (path, terms) in claims.items():
        body = text(path)
        for term in terms:
            check(term in body, f'published_binding:{name}:{term}')
    check(149602 + 1404 == 151006, 'attempts_arithmetic')
    check('149 602' in text('OTCHET_krugi_696_698.md'), 'attempts_start')
    check('+0 попыток' in text('deep_700/ANALIZ.md'), 'attempts700_zero')
    # Parse only the already printed 6-by-3 quadrant count table.
    block = text('deep_700/ANALIZ.md').split('```')[1]
    counts = []
    for line in block.splitlines():
        nums = list(map(int, re.findall(r'\d+', line)))
        if len(nums) in (10, 11):
            counts.append(nums[-9:])
    check(len(counts) == 6, 'external_count_rows')
    check([sum(r[j] for r in counts) for j in (3, 4, 5)] == [24, 20, 19],
          'printed_external_counts24_20_19')
    check('одной из 72' in text('deep_700/ANALIZ.md'), 'one_of72_binding')
    print(json.dumps({
        'revision': full_rev,
        'report_sha256': hashlib.sha256(get('review_700/REVIZIYA.md')).hexdigest(),
        'inventory_rows': len(inv),
        'unique_report_documents': len({r['document'] for r in inv}),
        'blank_cards': sum(not r['card'] for r in inv),
        'blank_cards601_700': sum(not r['card'] for r in inv[600:]),
        'verification_rows': len(ver),
        'amendments': [r['path'] for r in ver if r['role'] == 'amendment'],
        'local_links': len(local),
        'replay_check': replay_check,
        'document_payloads_read': len(CACHE),
        'failures': FAIL,
    }, ensure_ascii=False, indent=2))
    return bool(FAIL)


if __name__ == '__main__':
    raise SystemExit(main())
