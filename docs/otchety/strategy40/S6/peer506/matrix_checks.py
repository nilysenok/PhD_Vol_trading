"""Independent checks for the released matrix. Input is fixed in matrix_source."""
from fractions import Fraction as Q
import json
import math
from matrix_source import index, require, INPUT, digest


def read():
    a, b = index()
    names = ("adjustment attrition barriers clock components composition dd delay differences "
             "dividends exclusions fronts funds funnel gap hours intersections loss_pairs maxT moves "
             "opportunity path reserve rights risk scores season shapes slices stage stages support "
             "tail ticker_year timing trades units windows").split()
    require(sorted(b["files"]) == names and b["event"] == "SUCCESS" and a["event"] == "START"
            and a["scope"]["trial"] == "02" and a["scope"]["mode"] == "matrix", "source")
    files = {}
    for name in names:
        path = INPUT / (name + ".jsonl")
        require(path.resolve() == path and path.is_file(), name)
        raw = path.read_bytes()
        meta = b["files"][name]
        require(digest(raw) == meta["sha"] and len(raw) == meta["bytes"], name)
        files[name] = raw.splitlines()
    d = {}
    for name, lines in files.items():
        header = json.loads(lines[0])
        cols = header["columns"]
        require(len(cols) == len(set(cols)) and header["rows"] == b["files"][name]["rows"], name)
        items = [row for ln in lines[1:] for row in json.loads(ln)]
        require(all(len(cols) == len(r) for r in items), name)
        d[name] = [dict(zip(cols, r)) for r in items]
        require(len(d[name]) == header["rows"], name)
    require(sum(map(len, d.values())) == 20257, "rows")
    require((b["charged"], b["graph"], b["edge_changes"], b["coordinates"]) ==
            (3829760, "AGREE", 0, 0), "release status")
    require(a["calls"] == b["calls"] == 0 and a["scope"]["N"] is None, "synthetic release")
    return d


def rows(table, **fields):
    return [r for r in table if all(r[k] == v for k, v in fields.items())]


def one(table, **fields):
    x, = rows(table, **fields)
    return x


def sign(x):
    return int(x > 0) - int(x < 0)


class Compare:
    def __init__(self):
        self.n = 0
        self.maximum = 0.

    def __call__(self, a, b):
        error = abs(float(a) - float(b))
        require(math.isfinite(error) and error <= 1e-10, (a, b))
        self.n += 1
        self.maximum = max(self.maximum, error)


def triples(r):
    m0, m1 = [[Q(z) for z in v] for v in json.loads(r["means"])]
    require(len(m0) == len(m1) == 3, "three means")
    for x, p, w in zip((m0, m1), json.loads(r["prefix"]), json.loads(r["within"])):
        require(x[0]-x[1] == Q(p) and x[1]-x[2] == Q(w), "prefix and within")
    delta = [y-x for x,y in zip(m0, m1)]
    rec, = json.loads(r["contrasts"])
    require(delta == [Q(int(x),int(y)) for x,y in rec["ratios"]], "contrast fractions")
    signs = [sign(x) for x in delta]
    require(rec["signs"] == signs == [r[k] for k in ("sign","fresh","exact")], "three signs")
    require(rec["agreement"] == r["agreement"] == (len(set(signs)) == 1), "agreement")
    require(r["contrast"] == float(delta[0]), "display contrast")
    require(delta[1:] == [0,0] and m0[1] == m0[2] == m1[1] == m1[2], "flat synthetic trade")
    return m0, m1


def support(d, compare):
    series = d["support"] + d["exclusions"]
    require(len(series) == 1720 and len(d["support"]) == 80, "screen counts")
    require(sum(r["required"] for r in d["support"]) == 44, "required")
    for r in series:
        require(r["status"] == "SUPPORTED" and r["weight"] > 0 and r["sides"] == 2, "mass")
        for i in ("0","1"):
            require(r["matched"+i+"_dates"] >= 20 and r["matched"+i+"_tickers"] >= 5, "coverage")
        m = triples(r)
        if "excluded" in r:
            continue
        keys = dict(book=r["book"], part=r["part"])
        tags = rows(d["stages"], **keys)
        sizes = rows(d["attrition"], **keys)
        require(one(tags, cause="SAMPLE")["n"] == r["raw0_n"] + r["raw1_n"], "both sides")
        counts = {}
        for v in sizes:
            require(v["total"] == v["common"] + v["excluded"], "loss")
            group = counts.setdefault((v["ticker"],v["early"]), [0,0])
            group[v["side"]] += v["common"]
        require(sum(min(v) for v in counts.values()) == r["weight"], "common weights")
        for i in (0,1):
            for weighted in (False,True):
                row = one(d["shapes"], side=i, weighted=weighted, **keys)
                n = r[("matched" if weighted else "raw")+str(i)+"_n"]
                require(row["n"] == n and row["mass"] == (r["weight"] if weighted else n), "shape")
                if weighted:
                    compare(row["net"],m[i][0])
                compare(row["to_six"], row["first"] + row["hour"])
                compare(row["to_twelve"],row["to_six"] + row["wait_break"] + row["confirm"])
                compare(row["before"],sum(row[k] for k in ("gap","pre_open","to_twelve","queue")))
                require(row["holding"] == 0 and row["abs_gap"] >= abs(row["signed_gap"])-1e-12,"gap")
        excluded = rows(d["exclusions"], **keys)
        omitted = {str(r["excluded"]) for r in excluded}
        years = range(2015,2019) if r["part"] == "R1" else range(2019,2022)
        require(len(excluded) == len(omitted) and omitted == (
            set(map(str,years)) | {i["ticker"] for i in d["units"]}), "omissions")
    return dict(original=[sum(r["sign"] == s for r in d["support"]) for s in (1,-1,0)],
                excluded=[sum(r["sign"] == s for r in d["exclusions"]) for s in (1,-1,0)],
                unstable=sum(not r["agreement"] for r in series),
                minimum=[min(r["matched"+i+"_"+k] for r in series for i in ("0","1"))
                         for k in ("dates","tickers")])


def calendar(d):
    result = []
    for part in ("R1","R2"):
        totals = rows(d["windows"], part=part)
        masks = rows(d["barriers"], part=part)
        n = sum(r["n"] for r in totals)
        require(n == sum(r["n"] for r in masks), "calendar")
        left = n
        for r in sorted(rows(d["funnel"],part=part),key=lambda r:r["step"]):
            bit = 1 << r["step"]
            failures = sum(t["n"] for t in masks if t["mask"] & bit)
            lost = sum(t["n"] for t in masks if (t["mask"] & (2*bit-1)) == bit)
            left -= lost
            require((r["total"],r["failures"],r["lost"],r["left"]) == (n,failures,lost,left), "funnel")
        abc = rows(d["gap"], key="abc", part=part)
        require(sum(r["n"] for r in abc) == left == one(masks,mask=0)["n"],"ready")
        for j,k in enumerate("ABC"):
            count = sum(r["n"] * json.loads(r["value"])[j] for r in abc)
            require(count == one(d["opportunity"], book=k,part=part)["permitted"],"opportunity")
        result.append((n,left))
    return result
