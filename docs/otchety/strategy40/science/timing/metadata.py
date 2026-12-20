"""Only tree names and commit metadata. Leave Git objects with research data closed."""

import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[4]
ROOT = 'docs/otchety/strategy40'
BASE = '5132a599be18dfd0063867fb26bcccaa0f48211f'
SOURCES_SHA = 'd960b3b6ae3ae7906f8713ef5449f82d8efbd9239b0a561ffa6538820a1568ab'


def git(*args):
    return subprocess.check_output(['git', '--no-replace-objects', *args], cwd=PROJECT,
                                   env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'), timeout=45)


def log(path, added_only):
    opts = ['--diff-filter=A'] if added_only else []
    output = git('log', '--no-renames', '--format=@%H %ct', '--name-only', *opts, BASE,
                 '--', ROOT + '/' + path).decode()
    for line in output.splitlines():
        if line.startswith('@'):
            commit, stamp = line[1:].split()
            moment = datetime.fromtimestamp(int(stamp), timezone.utc).isoformat()
        elif line:
            yield Path(line).name, commit, moment


def by_round(prefix, tag):
    result = {}
    for filename, sha, at in log(f'{prefix}/{tag}*.md', True):
        m = re.fullmatch(tag + r'(\d+)\.md', filename)
        if not m or int(m[1]) in result:
            raise ValueError('ambiguous commit ' + filename)
        result[int(m[1])] = sha, at
    return result


def markers():
    cut = git('log', '-1', '--format=%ct', BASE)
    current = datetime.fromtimestamp(int(cut), timezone.utc).isoformat()
    for prefix, first in [('S2/series08', 338), ('S3/series05', 230), ('S5', 4), ('S6', 4)]:
        cards = by_round(prefix, 'CARD')
        changes = [(h, at) for name, h, at in log(prefix + '/RESULTS.csv', False)]
        if prefix.startswith(('S2', 'S3')):
            ends = by_round(prefix, 'REPORT')
            if set(cards) != set(range(first, first + 40)) or cards.keys() != ends.keys():
                raise ValueError('missing cards or reports')
            if not set(ends.values()) <= set(changes):
                raise ValueError('round without simultaneous registration')
        else:
            if len(changes) != 5 or set(cards) != set(range(1, 7)):
                raise ValueError('registration sequence changed')
            ends = dict(enumerate(reversed(changes), 1))
        for number in sorted(n for n in cards if n >= first):
            start_id, start_at = cards[number]
            end_id, end_at = ends.get(number, (BASE, current))
            if start_at >= end_at or (number + 1 in cards and end_at > cards[number + 1][1]):
                raise ValueError('ambiguous order')
            yield {'key': f'{prefix[:2]}-{number:02}', 'start_id': start_id,
                   'start_utc': start_at, 'end_id': end_id, 'end_utc': end_at,
                   'closed': number in ends}
