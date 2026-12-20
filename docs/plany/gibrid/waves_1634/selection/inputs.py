"""Read only existing DEV54 summaries. Never import or execute a forecasting module."""
from pathlib import Path
from hashlib import sha256
import json
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ROOT842 = BASE / "deep_842/data_polish2"
BLOCK = ["branch", "block", "h"]
KEY = ["round", "branch", "h"]
ID = KEY + ["rule"]
ENDS = {"full": 2016, "T2019": 2018}  # archival branch labels, both development only
H = (1, 5, 22)
EPS = 1e-12
INPUTS = {}


def need(ok, what):
    if not ok:
        raise ValueError(what)


def digest(path):
    code = sha256(path.read_bytes()).hexdigest()
    name = str(path.relative_to(BASE))
    need(INPUTS.setdefault(name, code) == code, name)
    return code


def read(path, usecols=None):
    digest(path)
    return pd.read_csv(path, float_precision="round_trip", usecols=usecols,
                       keep_default_na=False, dtype={"block": str, "rule": str})


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=1.1e-11, rtol=0)


def schedule():
    return {(branch, block, h) for branch, y in ENDS.items() for h in H
            for block in [str(y)] + [f"{i}Q{j}" for i in range(2015, y) for j in range(1, 5)]}


def calendar(t):
    need(set(t[BLOCK].itertuples(index=False, name=None)) == schedule(), "DEV schedule")
    need(t.sha256.str.fullmatch("[0-9a-f]{64}").all(), "prediction digest")
    need(not t.duplicated(ID + ["block"]).any(), "duplicate key")
    need((t.groupby(["round", "rule"]).size() == 54).all(), "incomplete grid")
    need(np.isfinite(t[["loss", "rmse", "mae"]]).all().all(), "finite")
    sizes = t.groupby(BLOCK)[["n", "zeros"]].nunique()
    need(sizes.eq(1).all().all(), "mask size")
    # Same issued arrays on the same calendar must have the same losses, up to float noise.
    g = t.groupby(BLOCK + ["sha256"])[["loss", "rmse", "mae"]]
    equal(g.max(), g.min())


def sources():
    register = read(BASE / "revision_883/rounds.csv", ["round", "scope", "ledger"])
    need(register["round"].tolist() == list(range(1, 884)), "registry")
    rows = []
    for k in range(1, 1634):
        if k <= 590:
            rows.append((k, "other_protocol", "revision_883/rounds.csv", 0))
            continue
        if k == 843 or k == 830:
            rows.append((k, "separate" if k == 843 else "invalid_horizon", "", 0))
            continue
        if k <= 842:
            root = f"deep_{k}" if k in (831, 835, 836, 837, 838, 839) else f"early_{k}"
            root = {749: "early_749b", 764: "early_764b", 840: "deep_840_A1/data",
                    841: "deep_841/data", 842: "deep_842/data_polish2"}.get(k, root)
            n = int(register.loc[k - 1, "ledger"] or 0) if k != 764 else 1404
            if not n:
                file = BASE / root / "ledger.csv"
                if file.exists():
                    digest(file)
                    with file.open() as stream:
                        need("loss" not in stream.readline().split(","), root)
                rows.append((k, "no_DEV54_QLIKE", "", 0))
            else:
                need(n % 54 == 0, root)
                rows.append((k, "legacy", root, n // 54))
            continue
        root = "series_844_883/results"
        if k >= 884:
            start = 884 if k < 1134 else 1134
            root = f"waves_{start}/results{1+(k-start)//50}"
        rows.append((k, "extension" if k < 884 else "main", root, 1))
    frame = pd.DataFrame(rows, columns=["round", "scope", "directory", "rules"])
    frame["registry_scope"] = register.scope.reindex(frame.index, fill_value="DEV54")
    return frame


def personal(path):
    t = read(path / "groups.csv")
    return t[t.axis == "ticker"].rename(columns={"key": "ticker"}).drop(columns="axis")


def legacy(rows):
    ledgers, groups = [], []
    for k, _, folder, n, _ in rows.itertuples(index=False, name=None):
        path = BASE / folder
        t = read(path / "ledger.csv")
        need(len(t) == 54*n, folder)
        ledgers.append(t.assign(round=k))
        groups.append(personal(path).assign(round=k))
    return pd.concat(ledgers, ignore_index=True), pd.concat(groups, ignore_index=True)


def controls(book, groups):
    l = book[book["round"] == 842]
    need(l.rule.nunique() == 26 and len(l) == 26*54, "controls")
    refs = l[l.rule != "B"].groupby(BLOCK).loss.min().to_frame("best")
    refs["base"] = l[l.rule == "B"].set_index(BLOCK).loss
    refs["lj"] = l[l.rule == "L_J"].set_index(BLOCK).loss
    refs[["r", "m"]] = l[l.rule.isin(["L_J", "XP"])].groupby(BLOCK)[["rmse", "mae"]].min()
    g = groups[groups["round"] == 842]
    ix = BLOCK + ["ticker"]
    p = g[g.rule != "B"].groupby(ix).dq.min().to_frame("limit")
    p["lj_name"] = g[g.rule == "L_J"].set_index(ix).dq
    p["size"] = g[g.rule == "B"].set_index(ix).n
    return refs, p


def prior_breadth(t, groups, names):
    g = groups.join(names, on=BLOCK + ["ticker"])
    need((g["size"] == g.n).all(), "personal mask size")
    need(not g.duplicated(ID + ["ticker"]).any(), "duplicate name")
    grp = g.assign(better=17*(g["limit"]-g.dq) > EPS).groupby(ID)
    annual = t[~t.block.str.contains("Q")].set_index(ID)
    need(grp.size().eq(17).all() and len(annual) == grp.ngroups, "personal coverage")
    equal(grp.dq.sum().sort_index(), (annual.loss-annual.base).sort_index())
    return grp.better.sum()


def series(index):
    books, tasks, decisions, labels = [], [], [], {}
    for folder, batch in index.groupby("directory", sort=False):
        root = BASE / folder
        path = root / "RECEIPT.json"
        digest(path)
        receipt = json.loads(path.read_text())
        lock = "FORECAST_LOCK.json" if batch["round"].min() == 844 else "LOCK.json"
        for name in (lock, "ledger.csv", "tasks.csv", "decision.csv"):
            need(digest(root/name) == receipt["outputs"][name], (folder, name))
        f = json.loads((root / lock).read_text())
        need(set(f) == {"_".join(map(str, k)) for k in schedule()}, folder)
        for key, entry in f.items():
            need(labels.setdefault(key, entry["labels"]) == entry["labels"], (folder, key))
            need(set(map(int, entry["forecasts"])) == set(batch["round"]), (folder, key))
        t = read(root / "ledger.csv")
        t["sha256"] = [f[f"{a}_{b}_{h}"]["forecasts"][str(k)]
                        for k, a, b, h in t[["round"]+BLOCK].itertuples(index=False, name=None)]
        books.append(t.assign(rule="candidate", wave=batch["round"].min()))
        tasks.append(read(root / "tasks.csv"))
        decisions.append(read(root / "decision.csv"))
    return [pd.concat(x, ignore_index=True) for x in (books, tasks, decisions)]


def validate(t, tasks, d, names):
    need(set(t["round"]) == set(range(844, 1634)), "rounds")
    equal(t.loss-t.best, t.gap)
    equal(t.loss-t.lj, t.delta)
    q, r, m = t.loss + EPS < t.best, t.rmse <= t.r, t.mae <= t.m
    win = q & r & m & (t.active >= 9)
    for check, key in [(q, "q_ok"), (r, "rmse_ok"), (m, "mae_ok"), (win, "win")]:
        need(t[key].eq(check).all(), key)
    annual = t[~t.block.str.contains("Q")].set_index(KEY).sort_index()
    p = tasks.join(names, on=BLOCK + ["ticker"])
    need(not p.duplicated(KEY + ["ticker"]).any() and p["size"].eq(p.n).all(), "ticker")
    equal(p.delta + 17*(p.lj_name-p["limit"]), p.gap)
    need((p.better == (p.gap < -EPS)).all(), "personal win")
    grp = p.groupby(KEY)
    need((grp.size() == 17).all(), "17 names")
    equal(grp.delta.mean(), annual.delta)
    wins = t[t.block.str.contains("Q")].groupby(KEY).win.agg(["sum", "size"])
    z = d.set_index(KEY).sort_index()
    need(z.index.equals(annual.index) and len(z) == 790*6, "decisions")
    need((z.quarters == wins["sum"]).all() and (z.total == wins["size"]).all(), "quarters")
    need((z.outer == annual.win).all() and (z.breadth == grp.better.sum()).all(), "outer")
    passed = (4*z.quarters >= 3*z.total) & (annual.win == 1) & (z.breadth >= 9)
    need((z.passed == passed).all(), "decision")
    return z


def gather():
    index = sources()
    old, groups = legacy(index[index.scope == "legacy"])
    for key in ("B", "XP", "L_J"):
        need(old[old.rule == key].groupby(BLOCK).sha256.nunique().eq(1).all(), key)
    refs, names = controls(old, groups)
    t, tasks, decisions = series(index[index["round"] >= 844])
    both = pd.concat([old, t[old.columns.difference(["days"])]], ignore_index=True)
    calendar(both)
    for book, n in ((old, 2312), (t, 790)):
        signatures = book.sort_values(BLOCK).groupby(["round", "rule"]).sha256.agg("".join)
        need(signatures.nunique() == n, "DEV54 signatures")
    before = old.join(refs, on=BLOCK)
    prior = prior_breadth(before, groups, names)
    now = t.join(refs, on=BLOCK)
    return index, before, prior, now, validate(now, tasks, decisions, names)
