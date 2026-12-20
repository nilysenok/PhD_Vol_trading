"""Audit signed DEV releases from repository summaries only. Does not import either issuer."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OLD = HERE.parent/"waves_1134"
ROOT = OLD/"results10/RECEIPT.json"
BASE = HERE.parent/"deep_842/data_polish2"
BLOCK = ["branch", "block", "h"]
KEY = ["round", "branch", "h"]
H = (1, 5, 22)
EPS = 1e-12
ANCHOR = "59ce147298ae434882681d932f1646301b2da3984759a69452cbfb1161f39b31"
ORDER = {f"{tag}_{b}_{h}": i for tag, year in (("full", 2016), ("T2019", 2018))
         for i, b in enumerate([f"{y}Q{j}" for y in range(2015, year) for j in range(1, 5)]+[str(year)])
         for h in H}
TABLES = dict(ledger=2700, tasks=5100, decision=300, diagnostics=300, stress=600, progress=15)


def check(ok, *msg):
    if not ok:
        raise ValueError(msg)


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=2e-12, equal_nan=False)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def pairs(items):
    obj = dict(items)
    check(len(obj) == len(items), "duplicate JSON key")
    return obj


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=pairs)


def csv(path):
    return pd.read_csv(path, float_precision="round_trip", dtype={"block":str})


def finite(t):
    check(np.isfinite(t.select_dtypes(include=np.number)).all().all(), "non-finite")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO)


def frozen(paths):
    # Compare the exact input versions in one Git operation. A new receipt may await the next commit.
    files = sorted({str(p.resolve().relative_to(REPO)) for p in paths})
    tracked = git("ls-tree", "-r", "--name-only", "HEAD", "--", *files).decode().splitlines()
    check(set(tracked) == set(files), "missing frozen files", set(files)-set(tracked))
    check(not git("diff", "--name-only", "HEAD", "--", *files), "frozen inputs changed")


def archive():
    check(sha(ROOT) == ANCHOR, "ROOT")
    rc = read(ROOT)
    check(rc["completed"] and rc["counter_after"] == 272801, "ROOT counter")
    files = [ROOT]
    for name, value in rc["outputs"].items():
        p = ROOT.parent/name
        check(sha(p) == value, p)
        files.append(p)
    seen, labels = set(), {}
    for folder, count, start in [(HERE.parent/"waves_884", 5, 884), (OLD, 10, 1134)]:
        for i in range(count):
            path = folder/f"results{i+1}"
            files += [path/"RECEIPT.json", path/"LOCK.json"]
            check(sha(files[-1]) == read(files[-2])["outputs"]["LOCK.json"], path)
            pack = read(path/"LOCK.json")
            check(pack.keys() == ORDER.keys(), path)
            for k, row in pack.items():
                check(labels.setdefault(k, row["labels"]) == row["labels"], path, k)
            for n in range(start+50*i, start+50*(i+1)):
                seen.add(tuple(pack[k]["forecasts"][str(n)] for k in ORDER))
    check(len(seen) == 750, "archive")
    ref = []
    for p, n in [(OLD/"results3", 1281), (OLD/"results7", 1445)]:
        files.append(p/"ledger.csv")
        check(sha(files[-1]) == read(p/"RECEIPT.json")["outputs"]["ledger.csv"], p)
        t = csv(files[-1])
        ref.append(t[(t["round"] == n) & ((t.h == 22) == (n == 1445))])
    files.append(BASE/"QUALITY_RECEIPT.json")
    record = read(files[-1])
    for name in ("groups.csv", "ledger.csv"):
        files.append(BASE/name)
        check(sha(files[-1]) == record["outputs_sha256"][name], name)
    frozen(files)
    return seen, labels, pd.concat(ref).set_index(BLOCK).loss.rename("parent")


def manifest(w, path, prev):
    start = 1634+50*(w-1)
    rc = read(path/"RECEIPT.json")
    expected = {"INTENT.json", "EXPOSURE.jsonl", "TRAIN.json", "LOCK.json"}
    expected.update(f"{p}{i}.json" for p in ("LOCK", "REVIEW") for i in range(1, 6))
    expected.update(f"{k}.csv" for k in TABLES)
    check(set(rc["outputs"]) == expected and not (path/"STOP.json").exists(), path)
    for name in expected:
        check(sha(path/name) == rc["outputs"][name], path, name)
    tracked = git("ls-tree", "-r", "--name-only", "HEAD", "--", str(path.relative_to(REPO)))
    if tracked:
        frozen([path/"RECEIPT.json", *(path/name for name in expected)])
    count = 272801+2700*(w-1)
    check(rc["counter_before"] == count == read(prev)["counter_after"] and rc["counter_after"] == count+2700,
          "counter", w)
    check(rc["completed"] and not rc["final_admission"] and rc["panels"] == rc["diagnostic"] == 0
          and rc["evaluated"] == 2700 and rc["distinct54"] == 50 and 0 <= rc["max_metric"] <= 1e-11, w)
    cards = csv(HERE/f"cards{w}.csv")
    check(cards.columns.tolist() == ["round", "group", "j", "f"] and
          cards["round"].tolist() == list(range(start, start+50)) and
          all(pd.api.types.is_integer_dtype(cards[c]) for c in cards), "cards", w)
    names = set("GATES.md METHOD.md SEAL.json bank.py mathq.py independent.py first.py second.py "
                "card.py screen.py run.py issue.py ../waves_1134/runner.py ../waves_884/experiment.py "
                "../waves_884/stress.py ../series_844_883/score.py ../series_844_883/verify.py".split())
    names.update((f"CARDS{w}.md", f"cards{w}.csv"))
    for g in cards.group.unique():
        names.update((f"BOUND{g}.md", f"bounds{g}.csv", f"ceiling{g}.csv"))
        if g != 1:
            names.update((f"wave{g}.py", f"verify{g}.py"))
    if w > 1:
        names.add(f"REVIEW{w-1}.md")
    frozen([prev, *(HERE/k for k in names)])
    check(read(path/"INTENT.json") == dict(before=count, wave=w, prior=sha(prev),
                                         code={k:sha(HERE/k) for k in names}), "intent", w)
    return cards, rc


def locks(path, cards, rc, seen, labels):
    lock, train = read(path/"LOCK.json"), read(path/"TRAIN.json")
    check(lock.keys() == train.keys() == ORDER.keys(), path)
    # Both branches share 2015. The first release is fixed even for later alternative anchors.
    for key in ORDER:
        if key.startswith("full_2015"):
            twin = key.replace("full", "T2019")
            check(train[key] == train[twin] and lock[key] == lock[twin], "shared prefix", key)
        if ORDER[key] == 0:
            folder, parent = (7, "1445") if key.endswith("_22") else (3, "1281")
            cold = read(OLD/f"results{folder}/LOCK.json")[key]["forecasts"][parent]
            check(set(lock[key]["forecasts"].values()) == {cold}, "cold", key)
    ids = list(map(str, cards["round"]))
    lines = (path/"EXPOSURE.jsonl").read_text().splitlines()
    check(len(lines) == 270, "exposure")
    pred = coef = 0.
    for i, line in enumerate(lines):
        j, m = divmod(i, 54)
        if m == 0:
            seal = read(path/f"LOCK{j+1}.json")
            check(seal.keys() == ORDER.keys(), path, j)
        key = list(ORDER)[m]
        row = lock[key]
        check(set(row) == {"labels", "forecasts"} and row["labels"] == labels[key], key)
        check(set(ids) == row["forecasts"].keys() == train[key].keys(), key)
        part = {n:row["forecasts"][n] for n in ids[10*j:10*j+10]}
        check(part == seal[key], key, i)
        check(json.loads(line, object_pairs_hook=pairs) == dict(key=key, count=rc["counter_before"]+10*(i+1),
                                                               labels=labels[key], forecasts=part), i)
        for n, value in part.items():
            check(re.fullmatch("[0-9a-f]{64}", value), n)
            t = train[key][n]
            check(set(t) == {"coef","history","error","delta","relative"} and t["history"] == ORDER[key], n, key)
            c = np.asarray(t["coef"])
            check(c.shape == (55,) and (abs(c) <= 1).all() and (ORDER[key] or not c.any()), "coef", n, key)
            check(0 <= t["error"] < 1e-9 and 0 <= t["delta"] < 1e-10 and 0 <= t["relative"] < 1e-10, n)
            pred, coef = max(pred,t["delta"],t["relative"]), max(coef,t["error"])
    check(pred == rc["max_pred"] and coef == rc["max_coef"], "TRAIN maxima")
    for n in ids:
        sign = tuple(lock[k]["forecasts"][n] for k in ORDER)
        check(sign not in seen, "duplicate", n)
        seen.add(sign)


def controls():
    t = csv(BASE/"ledger.csv")
    order = tuple(t[t.rule != "B"].rule.unique())
    check(len(order) == 25 and len(t) == 54*26, "controls")
    refs = t[t.rule == "B"].set_index(BLOCK)[["days","n","zeros"]].rename(columns={"n":"size","zeros":"zero"})
    refs["best"] = t[t.rule != "B"].groupby(BLOCK).loss.min()
    refs["winner"] = t.loc[t[t.rule != "B"].groupby(BLOCK).loss.idxmin()].set_index(BLOCK).rule
    refs[["r","a"]] = t[t.rule.isin(["L_J","XP"])].groupby(BLOCK)[["rmse","mae"]].min()
    for k in ("XP","L_J"):
        refs[k] = t[t.rule == k].set_index(BLOCK).loss
    g = csv(BASE/"groups.csv")
    g = g[g.axis == "ticker"].rename(columns={"key":"ticker"})
    ix = BLOCK+["ticker"]
    personal = g[g.rule == "B"].set_index(ix).n.to_frame("size")
    personal["limit"] = g[g.rule != "B"].groupby(ix).dq.min()
    for k in ("XP","L_J"):
        personal[k] = g[g.rule == k].set_index(ix).dq
    return order, refs, personal


@lru_cache(maxsize=None)
def bounds(g, names):
    t = csv(HERE/f"bounds{g}.csv")
    y = csv(HERE/f"ceiling{g}.csv")
    finite(t)
    finite(y)
    ix = ["id","branch","h"]
    check(len(t) == 6750 and set(t.id) == set(range(125)) and not t.duplicated(["id"]+BLOCK).any(), g)
    keys = t.branch+"_"+t.block+"_"+t.h.astype(str)
    check(set(keys) == ORDER.keys() and t.groupby("id").size().eq(54).all(), "bounds grid", g)
    check((t.family == t.id//25).all() and (t.source == (t.id%25).map(dict(enumerate(names)))).all(), g)
    check(t.error.between(0,1e-11,inclusive="left").all() and (t.bound <= t.upper+1e-12).all()
          and t.active.between(0,17).all() and t.breadth.between(0,17).all()
          and t.share.between(0,1+1e-12).all() and t.groups.between(1,51).all(), "bounds", g)
    possible = (t.bound <= 1e-10) & (t.mae <= 1e-13) & (t.rmse <= 1e-13) & (t.active >= 9)
    check(t.possible.eq(possible).all(), "possible", g)
    q = t.block.str.contains("Q")
    ext = t[~q].set_index(ix)
    past = t[q].assign(q=t.loc[q,"bound"] <= 1e-10).groupby(ix)[["possible","q"]].sum()
    c = ext[["source","family","possible","breadth","bound","mae","rmse"]].copy()
    c["max_wins"], c["max_q"] = past.possible, past.q
    threshold = np.where(c.index.get_level_values("branch") == "full", 3, 9)
    c["can"] = ((c.max_wins >= threshold) & (c.breadth >= 9) & c.possible.eq(1)).astype(int)
    pd.testing.assert_frame_equal(c.sort_index(axis=1).sort_index(), y.set_index(ix).sort_index(axis=1).sort_index(),
                                  check_exact=True)
    return t, c


def cards_check(w, cards, used, names):
    available, table, lines = [], [], []
    for group in cards.group.unique():
        t, c = bounds(group, names)
        table.append(t.assign(group=group))
        passed = c.groupby(level="id").can.min()
        for j in range(25):
            for f in range(5):
                if passed.loc[f*25+j] and (group,j,f) not in used:
                    available.append((group,j,f))
    actual = list(cards[["group","j","f"]].itertuples(index=False, name=None))
    check(actual == available[:50], "card order", w)
    used.update(actual)
    for n,g,j,f in cards.itertuples(index=False, name=None):
        sub = bounds(g, names)[1].loc[25*f+j]
        cols = []
        for h in H:
            wins = sub.loc[("T2019",h), "max_wins"]
            width = sub.xs(h, level="h").breadth.min()
            cols.append(f"{wins}/12 · {width}/17")
        lines.append(f"|{n}|[{g}.{f}](BOUND{g}.md)|{names[j]}|" + "|".join(cols) + "|")
    doc = (HERE/f"CARDS{w}.md").read_text().splitlines()
    check([x for x in doc if re.match(r"^\|\d+\|", x)] == lines, "card text", w)
    full = pd.concat(table)
    return cards.assign(id=cards.f*25+cards.j).merge(full,on=["group","id"],validate="one_to_many")


def ledger(t, refs, b):
    check(not t.duplicated(["round"]+BLOCK).any(), "duplicate ledger")
    x = t.join(refs,on=BLOCK)
    q = x.block.str.contains("Q")
    cols = ["false_mass","false_cost","change_mass"]
    check(x.loc[q,cols].isna().all().all() and x.prior.isna().all(), "future diagnostics")
    finite(x.drop(columns=cols+["prior"]))
    finite(x.loc[~q,cols])
    check(x.n.eq(x["size"]).all() and x.zeros.eq(x.zero).all() and x.issued.eq(17*x.days).all(), "samples")
    check(x.changed.between(0,x.issued).all() and x.active.between(0,17).all()
          and (x.changed >= 22*x.active).all(), "activity")
    check((x[["loss","mae","rmse"]] >= 0).all().all(), "negative losses")
    close(x.loss-x.best, x.gap)
    close(x.loss-x.XP, x.vs_xp)
    close(x.loss-x.L_J, x.delta)
    # Equal losses permit different control names in ties only if the original order also agrees.
    check(x.best_control.eq(x.winner).all(), "best control")
    a, r, m = x.loss+EPS < x.best, x.rmse <= x.r, x.mae <= x.a
    check(x.q_ok.eq(a).all() and x.rmse_ok.eq(r).all() and x.mae_ok.eq(m).all()
          and x.win.eq(a & r & m & (x.active >= 9)).all(), "flags")
    z = x.merge(b, on=["round"]+BLOCK, validate="one_to_one", suffixes=("", "_ceil"))
    check(len(z) == 2700 and (z.gap >= z.bound-1e-10).all() and (z.mae-z.a >= z.mae_ceil-1e-13).all()
          and (z.rmse-z.r >= z.rmse_ceil-1e-13).all() and (z.active <= z.active_ceil).all()
          and (z.win <= z.possible).all(), "bound against actual")
    yearly = z[~z.block.str.contains("Q")].set_index(KEY).sort_index()
    check(yearly.false_mass.between(0,yearly.change_mass+EPS).all() and (yearly.change_mass <= 1+EPS).all()
          and (yearly.false_cost >= 0).all(), "false alarms")
    return yearly


def outcome(t, personal, d, z, s):
    p = t.join(personal,on=BLOCK+["ticker"])
    check(not p.duplicated(KEY+["ticker"]).any() and p.n.eq(p["size"]).all(), "personal grid")
    equal_gap = p.delta+17*(p.L_J-p["limit"])
    close(p.gap, equal_gap)
    check(p.better.eq(p.gap < -EPS).all(), "personal flag")
    g = p.groupby(KEY)
    d = d.set_index(KEY).sort_index()
    check(g.size().eq(17).all() and g.size().index.equals(z.index) and d.index.equals(z.index), "names")
    check(d.block.eq(z.block).all() and d.breadth.eq(g.better.sum()).all()
          and (d.breadth <= z.breadth).all(), "breadth")
    close(g.delta.mean(), z.delta)
    close(d.delta, z.delta)
    close(d.delta, d.level+d.profile)
    close(d.delta, d.low+d.middle+d["tail"])
    check(d.better_days.between(0,d.days).all() and (d.over_cost >= -EPS).all(), "days")
    check((5*d.best_delta <= d.delta-d.rest5+EPS).all() and
          (d.delta-d.rest5 <= 5*d.worst_delta+EPS).all() and
          (d.days*d.best_delta <= d.delta+EPS).all() and
          (d.days*d.worst_delta >= d.delta-EPS).all(), "date extrema")
    check(d.better_lj.eq((p.delta < 0).groupby([p[k] for k in KEY]).sum()).all(), "better_lj")
    for base in ["L_J","XP"]:
        u = s[s.base == base].set_index(KEY).sort_index()
        check(u.index.equals(z.index) and u.block.eq(z.block).all(), "stress grid")
        close(u.delta, z.delta if base == "L_J" else z.vs_xp)
        per = p.delta if base == "L_J" else p.delta+17*(p.L_J-p.XP)
        mat = p.assign(loss=per).pivot(index=KEY,columns="ticker",values="loss").sort_index()
        check(mat.index.equals(z.index), "stress names")
        val = np.sort(mat.to_numpy(), axis=1)
        close(val[:,3:].sum(1)/17, u.rest3_names)
        close(val.mean(1),u.delta)
        check(u.n.eq(d.days).all() and u.days.between(0,u.n).all() and u.names.between(0,17).all()
              and ((u.rest5 >= u.delta-EPS) | (u.days < 5)).all(), "stress days")
        check(((val < -EPS).sum(1) <= u.names).all() and (u.names <= (val < EPS).sum(1)).all(), "sign")
        for field in ("best5","worst5"):
            dates = u[field].str.split()
            check(all(len(set(xx)) == len(xx) == 5 and all(x.startswith(y+"-") for x in xx)
                      for xx,y in zip(dates,u.block)), field)
        for field, where in [("best3",slice(0,3)), ("worst3",slice(-3,None))]:
            names = u[field].str.split()
            check(all(len(set(x)) == len(x) == 3 for x in names), field)
            ids = mat.columns.get_indexer(np.array(names.tolist()).ravel()).reshape(len(u),3)
            check(ids.min() >= 0, field)
            close(np.take_along_axis(mat.to_numpy(),ids,axis=1),val[:,where])
        if base == "L_J":
            close(u.rest5, d.rest5)
            close(u.rest3_names, d.rest3_names)
            check(u.days.eq(d.better_days).all() and u.names.eq(d.better_lj).all(), "diagnostics")
            for f, target, idx in [("best5","best_day",0),("worst5","worst_day",-1),
                                   ("best3","best_name",0),("worst3","worst_name",-1)]:
                check(u[f].str.split().str[idx].eq(d[target]).all(), target)
        for length in (5,22,44):
            se, point, m100, six = [u[f"{k}_{length}"] for k in ("se","point","max100","six")]
            check((se >= 0).all() and (point >= u.delta-EPS).all() and (m100 >= point-EPS).all()
                  and (six >= m100-EPS).all(), "bootstrap order")
    for length in (5,22,44):
        # The two simultaneous cutoffs are shared across 100 comparisons on the same calendar.
        for _, grp in s.groupby(BLOCK):
            se = grp[f"se_{length}"]
            for field in ("max100", "six"):
                diff = grp[f"{field}_{length}"]-grp.delta
                k = se.idxmax()
                if se.loc[k] > 0:
                    close(diff, se*(diff.loc[k]/se.loc[k]))
                else:
                    close(diff, 0)
    return d


def verdict(rc, x, z, d, decision):
    past = x[x.block.str.contains("Q")].groupby(KEY).win.agg(["sum","size"])
    v = decision.set_index(KEY).sort_index()
    check(v.index.equals(z.index) and v.quarters.eq(past["sum"]).all() and v.total.eq(past["size"]).all(),
          "quarter totals")
    check(v.breadth.eq(d.breadth).all() and v.outer.eq(z.win).all(), "annual outcomes")
    passed = (4*past["sum"] >= 3*past["size"]) & (d.breadth >= 9) & z.win.eq(1)
    ready = passed.groupby("round").sum()
    check(v.passed.eq(passed).all() and passed.sum() == rc["passed"]
          and ready[ready == 6].index.tolist() == rc["eligible"], "admission")


def reviews(path, start, x, verdicts, parent, progress):
    annual = x[~x.block.str.contains("Q")].join(parent,on=BLOCK)
    check(annual.parent.notna().all(), "parent")
    actual, published = [], []
    for batch in range(5):
        first = start+10*batch
        published += read(path/f"REVIEW{batch+1}.json")
        for h in H:
            def select(t):
                return t[(t.h == h) & t["round"].between(first, first+9)]
            past = select(x[x.block.str.contains("Q")])
            test, dev = select(annual), select(verdicts)
            count = (test.loss+EPS < test.parent).groupby(test["round"]).all().sum()
            check(len(past) == 160 and len(test) == len(dev) == 20, first, h)
            actual.append(dict(h=h, first=first, better_both=count, quarters=past.win.sum(),
                               possible=len(past), breadth_min=dev.groupby("round").breadth.min().max(),
                               mean_loss=past.loss.mean(), miss=past.gap.clip(lower=0).mean(),
                               worst=past.gap.max(), passed=dev.passed.sum(),
                               decision="retain_for_analysis" if count else "no_stable_gain"))
    pd.testing.assert_frame_equal(pd.DataFrame(published).sort_index(axis=1),
                                  progress.sort_index(axis=1), check_exact=True)
    pd.testing.assert_frame_equal(pd.DataFrame(actual), progress, atol=2e-14, rtol=0)


def main():
    seen, labels, parent = archive()
    names, refs, personal = controls()
    prev, used = ROOT, set()
    waves = sorted(int(p.parent.name[7:]) for p in HERE.glob("results*/RECEIPT.json")
                   if re.fullmatch("results[1-9][0-9]*", p.parent.name))
    check(waves and waves == list(range(1, len(waves)+1)), "series numbers", waves)
    for w in waves:
        path = HERE/f"results{w}"
        cards, rc = manifest(w, path, prev)
        locks(path, cards, rc, seen, labels)
        b = cards_check(w, cards, used, names)
        tables = {}
        for k, size in TABLES.items():
            t = csv(path/f"{k}.csv")
            check(len(t) == size, path, k)
            if k != "ledger":
                finite(t)
            tables[k] = t
        x = tables["ledger"]
        z = ledger(x, refs, b)
        d = outcome(tables["tasks"], personal, tables["diagnostics"], z, tables["stress"])
        verdict(rc, x, z, d, tables["decision"])
        reviews(path, int(cards["round"].min()), x, tables["decision"], parent, tables["progress"])
        print("DEV audit", w, "through", cards["round"].max(), "counter", rc["counter_after"],
              "partial", rc["passed"], "complete", rc["eligible"])
        prev = path/"RECEIPT.json"
    print("PASS", len(waves), "series,", len(seen), "unique DEV54 including 750 earlier")


if __name__ == "__main__":
    main()
