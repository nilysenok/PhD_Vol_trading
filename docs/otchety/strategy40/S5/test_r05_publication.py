"""Prefix publication, including earlier components of the range itself."""
import pytest

import author05
import peer05
import peer05_fixtures as independent


@pytest.mark.parametrize('slot', [1, 2, 3, 4])
@pytest.mark.parametrize('delta, expected', [(-1, 'EARLIER'), (0, 'SIMULTANEOUS'), (1, 'MISSING_MARKET')])
def test_first_crossing_requires_complete_market_prefix(slot, delta, expected):
    first = author05.inputs('F06')
    second = independent.c_inputs('F06')
    for row in first['bars']:
        if (row['date'], row['paper'], row['slot']) == (author05.D, 'X02', slot):
            row['close_available_ts'] = author05.stamp(6) + delta
    independent.bar(second, slot, paper='X02')['close_available_ts'] = independent.time_at(
        independent.DAY, 6) + delta
    a = author05.run_case(first)
    b = peer05.evaluate(second)
    status = next(r['status'] for r in a['events'] if r['paper'] == 'X01' and r['book'] == 'C')
    assert status == expected
    for book in ('C', 'E_C', 'CQ', 'E_CQ', 'CM', 'E_CM'):
        buy = expected == 'EARLIER' or (expected == 'SIMULTANEOUS' and book not in ('C', 'E_C'))
        assert (book in peer05.purchased(b)) == buy
        assert (book in author05._buying(a)) == buy


@pytest.mark.parametrize('delta, expected', [(-1, 'EARLIER'), (0, 'SIMULTANEOUS'), (1, 'MISSING_MARKET')])
def test_previous_close_is_part_of_the_publication_time(delta, expected):
    data = author05.inputs('F06')
    when = author05.stamp(6) + delta
    for row in data['bars']:
        if (row['date'], row['paper'], row['slot']) == ('2016-03-14', 'X02', 13):
            row['close_available_ts'] = when
    for row in data['previous_session']:
        if row['paper'] == 'X02':
            row['available_ts'] = when
    outcome = author05.run_case(data)
    event = next(r for r in outcome['events'] if r['paper'] == 'X01' and r['book'] == 'C')
    assert event['status'] == expected
    assert event['publication'] == (None if delta > 0 else when)
