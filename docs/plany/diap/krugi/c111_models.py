"""Pure C111 empirical joint law and same-ID RETURN; generated rows only."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction

from c111_values import (DataError, cell_key, counts, identifier, integer,
                         shrink_strength, strategy_name, ticker_names, timestamp)

CELLS = ((0, 0), (0, 1), (1, 0), (1, 1))
MINIMUM = 1000


@dataclass(frozen=True)
class Paper:
    sample_id: str
    ticker: str
    signal_time: datetime
    label_end: datetime
    cell: tuple
    W: int
    A: int
    Yticks: int


@dataclass(frozen=True)
class Bucket:
    n: int
    total_y: int
    counts: tuple


@dataclass(frozen=True)
class Snapshot:
    status: str
    strategy: str
    cutoff: datetime
    lam: int
    tickers: tuple
    selected: tuple
    exclusions: tuple
    global_bucket: Bucket
    cell_buckets: tuple
    ticker_cell_buckets: tuple

    @property
    def selected_ids(self):
        return tuple(p.sample_id for p in self.selected)

    @property
    def n(self):
        return self.global_bucket.n


@dataclass(frozen=True)
class Prediction:
    joint: tuple
    theta: Fraction


def _selected_paper(row, names, signal, end):
    sid = identifier(row.get("sample_id"), "sample_id")
    ticker = identifier(row.get("ticker"), "ticker")
    if ticker not in names or end <= signal:
        raise DataError("selected ticker or label chronology invalid")
    if end.time() != datetime.min.time():
        raise DataError("whole financial label_end must be midnight")
    w, a = counts(row.get("W"), row.get("A"))
    return Paper(sid, ticker, signal, end, cell_key(row.get("cell")),
                 w, a, integer(row.get("Yticks"), "Yticks"))


def select_rows(rows, strategy, cutoff, tickers):
    selected, exclusions, seen, identities = [], [], set(), set()
    for row in rows:
        if type(row) is not dict:
            raise DataError("paper row must be dict")
        if strategy_name(row.get("strategy")) != strategy:
            continue
        signal = timestamp(row.get("signal_time"))
        if signal < datetime(2014, 1, 1) or signal >= cutoff:
            continue
        if row.get("label_end") is None:
            continue
        end = timestamp(row["label_end"])
        if end >= cutoff:
            continue
        sid = identifier(row.get("sample_id"), "sample_id")
        identity = (identifier(row.get("ticker"), "ticker"), signal)
        if sid in seen or identity in identities:
            raise DataError("duplicate eligible sample_id or paper business identity")
        seen.add(sid)
        identities.add(identity)
        defined = row.get("defined", True)
        if type(defined) is not bool:
            raise DataError("defined must be bool")
        if not defined:
            reason = identifier(row.get("undefined_reason"), "undefined_reason")
            exclusions.append((sid, reason))
            continue
        selected.append(_selected_paper(row, tickers, signal, end))
    selected.sort(key=lambda p: (p.signal_time, p.ticker, p.sample_id))
    return tuple(selected), tuple(sorted(exclusions))


def make_bucket(papers):
    histogram = Counter((p.W, p.A) for p in papers)
    support = tuple((w, a, histogram[w, a]) for w, a in sorted(histogram))
    return Bucket(len(papers), sum(p.Yticks for p in papers), support)


def assemble(strategy, cutoff, lam, tickers, selected, exclusions):
    grouped = {c: [] for c in CELLS}
    by_ticker = {(t, c): [] for t in tickers for c in CELLS}
    for paper in selected:
        grouped[paper.cell].append(paper)
        by_ticker[paper.ticker, paper.cell].append(paper)
    global_bucket = make_bucket(selected)
    cell_buckets = tuple((c, make_bucket(grouped[c])) for c in CELLS)
    ticker_buckets = tuple((t, c, make_bucket(by_ticker[t, c]))
                           for t in tickers for c in CELLS)
    status = "VALID" if global_bucket.n >= MINIMUM else "COLD"
    return Snapshot(status, strategy, cutoff, lam, tickers, selected,
                    exclusions, global_bucket, cell_buckets, ticker_buckets)


def fit_bundle(rows, strategy, cutoff, tickers, lam=100):
    strategy = strategy_name(strategy)
    cutoff = timestamp(cutoff)
    names = ticker_names(tickers)
    strength = shrink_strength(lam)
    selected, exclusions = select_rows(rows, strategy, cutoff, names)
    return assemble(strategy, cutoff, strength, names, selected, exclusions)


def predict(snapshot, ticker, cell):
    if type(snapshot) is not Snapshot or snapshot.status != "VALID":
        raise DataError("prediction requires VALID snapshot")
    ticker = identifier(ticker, "ticker")
    cell = cell_key(cell)
    g = snapshot.global_bucket
    c = dict(snapshot.cell_buckets)[cell]
    t = next((b for name, key, b in snapshot.ticker_cell_buckets
              if name == ticker and key == cell), Bucket(0, 0, ()))
    lam = snapshot.lam
    cell_counts = {(w, a): n for w, a, n in c.counts}
    ticker_counts = {(w, a): n for w, a, n in t.counts}
    joint = []
    for w, a, n in g.counts:
        p0 = Fraction(n, g.n)
        pc = (cell_counts.get((w, a), 0) + lam * p0) / (c.n + lam)
        pic = (ticker_counts.get((w, a), 0) + lam * pc) / (t.n + lam)
        joint.append((w, a, pic))
    m0 = Fraction(g.total_y, g.n)
    mc = (c.total_y + lam * m0) / (c.n + lam)
    theta = (t.total_y + lam * mc) / (t.n + lam)
    return Prediction(tuple(joint), theta)


def encode_snapshot(snapshot):
    from c111_codec import encode_snapshot as encode
    return encode(snapshot)


def decode_snapshot(payload):
    from c111_codec import decode_snapshot as decode
    return decode(payload)
