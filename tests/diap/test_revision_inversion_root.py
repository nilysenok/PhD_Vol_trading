"""Synthetic reverse allocation of outstanding debt, no strategy or publication."""
from collections import OrderedDict, deque
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import revision_inversion_author as author
import revision_inversion_check as reviewer


def test_reverse_allocation():
    papers = author.PAPERS
    seed = random.Random(215)
    balance = dict.fromkeys(papers, 0)
    losses = {t: [] for t in papers}
    book = {t: OrderedDict() for t in papers}
    check = {t: deque() for t in papers}
    for day in range(250):
        for t in papers:
            flow = seed.choice([0, 0, 7, -4, 3, -6, -2, 1, 2**80, -(2**80)])
            if flow < 0:
                losses[t].append((day, -flow))
            balance[t] = max(0, balance[t]-flow)
            author.settle(book[t], day, flow)
            reviewer.settle(check[t], day, flow)
        # FIFO leaves the newest units of debt, in total exactly balance[t].
        for t in papers:
            left = balance[t]
            expected = []
            for d, size in reversed(losses[t]):
                if left == 0:
                    break
                expected.append((d, min(size, left)))
                left = max(0, left-size)
            assert left == 0
            assert expected[::-1] == list(book[t].items()) == list(check[t])
        witness = {t: (balance[t], sum(amount for d, amount in book[t].items()
                                       for j in papers if j != t and d in book[j]))
                   for t in papers}
        assert witness == author.snapshot(book) == reviewer.snapshot(check)
