"""Bounds from 30 archived DEV tables. No price data, fitting or predictions."""
import csv
import hashlib
import math
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[2]
BRANCHES = {"full": 2016, "T2019": 2018}
MASS = (1., .25, .1, .05)
EPS = 1.e-10
INPUTS = "9f0069e3c94007621ea4c78268045a8d405a0833393e3e9daeb05d21e669529e"


def inverse(q, sign):
    """Solve exp(s*u)-1-s*u=q in distance u by bisection."""
    assert 0. <= q < 100 and sign in (-1, 1)
    lo, hi = 0., 1. + q
    for _ in range(65):
        m = (lo + hi) / 2
        if math.expm1(sign * m) - sign * m < q:
            lo = m
        else:
            hi = m
    return lo


def ratio(q, sign):
    """Independent Newton iteration in Y/F starting on the outside."""
    x = 2 * (1 + q) if sign > 0 else math.exp(-1 - q)
    for _ in range(64):
        gap = (x - 1) - math.log(x) - q
        if abs(gap) <= 1.e-14 * (1 + q):
            return x
        x -= gap / (1 - 1 / x)
    raise ArithmeticError((q, sign))


def necessary(loss, best, p, sign):
    q, b = (loss - EPS) / p, (best + EPS) / p
    if q <= b:
        return 0.
    a = inverse(q, sign) - inverse(b, sign)
    alt = sign * math.log(ratio(q, sign) / ratio(b, sign))
    assert abs(a - alt) < 1.e-11 and a > 0
    return a


def archive():
    losses, annual, controls = {}, {}, {}
    stamp = hashlib.sha256()
    for folder, count in (("waves_884", 5), ("waves_1134", 10)):
        for wave in range(1, count + 1):
            for name in ("ledger", "decision"):
                file = ROOT / folder / f"results{wave}" / (name + ".csv")
                raw = file.read_bytes()
                stamp.update(hashlib.sha256(raw).digest())
                for rec in csv.DictReader(raw.decode().splitlines()):
                    if rec["h"] != "22":
                        continue
                    branch, i = rec["branch"], int(rec["round"])
                    end = BRANCHES[branch]
                    if name == "decision":
                        assert (branch, i) not in annual
                        annual[branch, i] = int(rec["outer"]) == 1 and int(rec["breadth"]) >= 9
                        continue
                    block = rec["block"]
                    if block == str(end):
                        continue
                    assert block in quarters(end)
                    q = float(rec["loss"])
                    b = q - float(rec["gap"])
                    assert 0 < b and abs(controls.setdefault((branch, block), b) - b) < 1.e-12
                    assert (branch, i, block) not in losses
                    losses[branch, i, block] = q, b, int(rec["win"])
    assert stamp.hexdigest() == INPUTS, "DEV table digest changed"
    assert len(annual) == 1500 and len(losses) == 12000
    pool = [i for i in range(884, 1634) if all(annual[j, i] for j in BRANCHES)]
    assert len(pool) == 44 and 1445 in pool
    return losses, pool, stamp.hexdigest()


def quarters(end):
    return [f"{yr}Q{k}" for yr in range(2015, end) for k in range(1, 5)]


def bounds(losses, pool):
    for branch, end in BRANCHES.items():
        dates = quarters(end)
        kth = len(dates) * 3 // 4 - 1
        assert sum(max(losses[branch, i, t][2] for i in pool) for t in dates) == (3 if end == 2016 else 5)
        for sign in (1, -1):
            for p in MASS:
                arr = {i: [necessary(*losses[branch, i, t][:2], p, sign) for t in dates] for i in pool}
                fixed = min(sorted(row)[kth] for row in arr.values())
                switch = sorted(min(col) for col in zip(*arr.values()))[kth]
                single = sorted(arr[1445])[kth]
                assert 0 <= switch <= fixed <= single
                if end == 2018 and sign == 1 and p in (1., .1):
                    for cap in (.04, math.log1p(.04), math.log1p(.05), math.log1p(.10)):
                        num = sum(v <= cap for v in arr[1445])
                        other = max(sum(v <= cap for v in row) for row in arr.values())
                        any_rule = sum(min(col) <= cap for col in zip(*arr.values()))
                        assert (num >= kth + 1) == (single <= cap)
                        assert (other >= kth + 1) == (fixed <= cap)
                        assert (any_rule >= kth + 1) == (switch <= cap)
                        print("ceilings", p, f"{cap:.9f}", num, other, any_rule)
                print(end, "both" if sign == 1 else "down", f"{p:.2f}", *(f"{a:.9f}" for a in (single, fixed, switch)))
                if end == 2018 and sign == 1:
                    print("1445 by quarter", *(f"{a:.7f}" for a in arr[1445]))


def critical_mass(losses, pool):
    """Minimum support needed for a factor between 1/1.04 and 1.04."""
    cap = math.log1p(.04)
    results = {}
    for i in pool:
        row = []
        for t in quarters(2018):
            q, b, _ = losses["T2019", i, t]
            lo, hi = .05, 1.
            if necessary(q, b, lo, 1) <= cap:
                row.append(lo)
            elif necessary(q, b, hi, 1) > cap:
                row.append(math.inf)
            else:
                for _ in range(40):
                    mid = (lo + hi) / 2
                    if necessary(q, b, mid, 1) <= cap:
                        hi = mid
                    else:
                        lo = mid
                row.append(lo)
        results[i] = row
    cuts = (sorted(results[1445])[8], min(sorted(row)[8] for row in results.values()),
            sorted(min(col) for col in zip(*results.values()))[8])
    assert all(.05 < val < 1 for val in cuts)
    print("minimum mass at factor 1.04", *(f"{v:.9f}" for v in cuts))


def check_order():
    # Synthetic paths, no trading inputs.
    rng = Random(22)
    for _ in range(500):
        r = [rng.randint(-100, 100) for _ in range(22)]
        control = r[:17][::-1] + r[17:]
        assert all(sum(r[-k:]) == sum(control[-k:]) for k in (1, 5, 22))
        levels = [sum(r[:k]) for k in range(23)]
        backwards = [sum(r[::-1][:k]) for k in range(23)]
        assert max(backwards) - backwards[-1] == -min(levels)
        assert max(levels) - levels[-1] == -min(backwards)
        assert max(levels) + min(levels) - levels[-1] == -(max(backwards) + min(backwards) - backwards[-1])


def test():
    rng = Random(1445)
    loss = lambda x: math.expm1(x) - x
    for sign in (1, -1):
        for p in MASS:
            for gap in (.01, .5, 2.):
                x = sign * gap
                assert abs(inverse(loss(x), sign) - gap) < 1.e-12
                assert abs(necessary(p * loss(x), p * loss(x * .5), p, sign) - gap * .5) < 1.e-5
        for _ in range(1000):
            x = [rng.uniform(-4, 2) for _ in range(25)]
            w = [rng.random() for _ in x]
            w = [v / sum(w) for v in w]
            k = rng.randint(4, 25)
            p = rng.uniform(sum(w[:k]), 1.)
            a = rng.uniform(0., 1.)
            l = sum(t * loss(r) for t, r in zip(w, x))
            hi = a if sign == 1 else 0.
            corrections = [min(hi, max(-a, r)) for r in x[:k]] + [0.] * (len(x) - k)
            new = sum(t * loss(r - c) for t, r, c in zip(w, x, corrections))
            if l > new:
                assert necessary(l, new, p, sign) <= a + 1.e-11


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    test()
    check_order()
    table, ids, digest = archive()
    print("DEV 30 tables", digest)
    print("end side mass 1445 fixed44 switch44 (log distance)")
    bounds(table, ids)
    critical_mass(table, ids)
