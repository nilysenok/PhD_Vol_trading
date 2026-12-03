"""Сверка чисел карточки KARTOCHKA.md с отчётными таблицами. Только чтение (open(..., "r")); расчётов моделей нет.
Запуск из корня копии: python3 -I docs/plany/ustojchivost_HJ22/scripts/sverka.py <ключ>
Ключи: dec, tseli, fix, loto, jyear, jtick, reestr, code, arith, all. Каждая строка вывода: имя=значение."""
import csv
import json
import re
import sys

G = "docs/otchety/gl3v/"


def dec():
    d = json.load(open(G + "UPR8/decisions_HJ22.json", encoding="utf-8"))
    f = d["full"]
    print("m17_cand=%r m17_ref=%r n_rows=%d" % (f["m17_cand"], f["m17_ref"], f["n_rows"]))
    print("loss_pct=%.3f dm_p1=%.3f" % (f["loss_pct"], f["dm_p1"]))
    print("add_cand=%.4f add_ref=%.4f add_loss=%.2f" % (f["add"]["m17_cand"], f["add"]["m17_ref"], f["add"]["loss_pct"]))
    print("crisis_full=%s" % {k: round(v, 4) for k, v in f["crisis"].items()})
    s = [x for x in d["steps"] if x["id"] == "UPR8.HJ22.N1"] if "id" in d["steps"][0] else [d["steps"][1]]
    print("step_N1_crisis=%s" % {k: (None if v is None else round(v, 4)) for k, v in s[0]["vs_base"]["crisis"].items()})
    print("step_N1_cfg_k=%s" % d["steps"][1]["cfg"]["k"])
    print("winner=%s cell=%s h=%d jt=%s k=%d" % (d["winner"], d["cell"], d["h"], d["base"]["jt"], d["base"]["k"]))


def tseli():
    for i, r in enumerate(csv.reader(open(G + "COVERAGE/TSELI_12.csv", encoding="utf-8")), 1):
        if r[0] == "HAR-J" and r[1] == "h=22":
            print("line=%d goal=%s fact=%s S=%s status=%s" % (i, r[2], r[3], r[6], r[9]))


def fix():
    d = json.load(open(G + "FIX/FIX_h22.json", encoding="utf-8"))
    for v in d["versions"]:
        if v.get("series_id") == "UPR8.HJ22.N1":
            print("release=%s m17_full_raw=%r n_inputs=%s" % (d["release"], v["m17_full_raw"], v["n_inputs"]))
            print("sha_full=%s" % v["series"]["data/regen/gl3v/UPR8/UPR8.HJ22.N1_full.parquet"])


def loto():
    for r in csv.DictReader(open(G + "M17/M17_ALL.csv", encoding="utf-8")):
        if r["h"] == "22" and r["window"] == "full" and r["model"] in ("har_pr", "t1_final"):
            print("%s M17=%s loto=%s..%s range=%s без2020=%s без2022=%s только2020=%s только2022=%s" % (
                r["model"], r["M17"], r["loto_min"], r["loto_max"], r["loto_range"], r["crisis_без 2020"],
                r["crisis_без 2022"], r["crisis_только 2020"], r["crisis_только 2022"]))
    for r in csv.DictReader(open(G + "M17/M17_YEAR.csv", encoding="utf-8")):
        if r["model"] == "har_pr" and r["h"] == "22" and r["year"] == "2022":
            print("har_pr_2022 M17=%s pooled_year=%s" % (r["M17"], r["pooled_year"]))


def jyear():
    for ln in open(G + "T1/C10/C10_FULL.md", encoding="utf-8"):
        if re.match(r"\| J1b \| 20\d\d \|", ln):
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            print("J1b year=%s M17_y=%s base_FINAL=%s" % (c[1], c[2], c[3]))


def jtick():
    rows = [r for r in csv.DictReader(open(G + "T1/C10/full_simp_tick.csv", encoding="utf-8")) if r["cand"] == "J1b"]
    q = {r["ticker"]: float(r["qlike"]) for r in rows}
    lo, hi = min(q, key=q.get), max(q, key=q.get)
    print("n=%d min=%s %.4f max=%s %.4f" % (len(q), lo, q[lo], hi, q[hi]))


def reestr():
    for i, ln in enumerate(open(G + "REESTR.csv", encoding="utf-8"), 1):
        if ln.startswith(("reg,UPR8.HJ22.N1,", "res,UPR8.HJ22.N1,")):
            print("line=%d %s" % (i, ln[:40]))
    print([ln.strip() for ln in open("models_v2/gl3v/common/reestr.py", encoding="utf-8") if ln.startswith("COUNTED_SCOPES")])


def code():
    for fn, pats in (("models_v2/gl3v/common/m17.py", ("def _loto", "len(q) - 1", "CRISES =")),
                     ("models_v2/gl3v/stat/boot.py", ("SEED =", "B_MAIN =", "B_NI =", "def mean_block", "return max(22, 2 * h)", "def stationary_indices", "def resample"))):
        for i, ln in enumerate(open(fn, encoding="utf-8"), 1):
            if any(p in ln for p in pats):
                print("%s:%d: %s" % (fn.split("/")[-1], i, ln.strip()[:100]))


def arith():
    m = 0.8953304076912313
    print("q_star=%.4f S_pct=%.3f gap=%.6f block=%d" % (17 * m - 16 * 0.9, (0.9 - m) / 0.9 * 100, 0.9 - m, max(22, 2 * 22)))
    print("buffer3_threshold=%.3f" % (0.97 * 0.9))


if __name__ == "__main__":
    k = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in (["dec", "tseli", "fix", "loto", "jyear", "jtick", "reestr", "code", "arith"] if k == "all" else [k]):
        print("##", name)
        globals()[name]()
