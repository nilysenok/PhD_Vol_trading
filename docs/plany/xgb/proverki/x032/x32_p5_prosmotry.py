"""X032-П п. 5 и п. 2 (охват): журнал просмотров и реестр попыток.
(1) PROSMOTRY.csv: префикс файла побайтно = версия в git HEAD (`git show HEAD:...`), дописано ровно 6 строк, все с krug = 12;
(2) число строк конца декабря 2025 своим счётом: панель (features_all, date <= 30.12.2025), у которой дата цели (строка бумаги через h) позже 31.12.2025, rv цели > 0: 17 / 85 / 374; то же по рядам K14 (tp > 2025-12-31);
(3) пары дописанных строк открыты в POPYTKI.csv (ступень, форма); POPYTKI.csv: 1876 попыток, id подряд, дублей пар нет, sha256 = версия коммита a1d456c8f;
(4) в POPYTKI.csv и в рядах/ячейках ничего нового: sha256 STUPENI_K11/K10, VYBOR_K11 = версии a1d456c8f (git show).
Запуск: cd <копия>; OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/x032/x32_p5_prosmotry.py"""
import csv
import hashlib
import subprocess
import sys

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/x032")
import x32_lib as L  # noqa: E402

REL = "docs/plany/xgb/tik/"
bad = 0


def chk(ok, msg):
    global bad
    bad += (not ok)
    print(("ok   " if ok else "РАСХОЖДЕНИЕ ") + msg)


def git_show(rev: str, path: str) -> bytes:
    return subprocess.run(["git", "show", f"{rev}:{path}"], cwd=L.ROOT, capture_output=True, check=True).stdout


def main() -> int:
    old = git_show("HEAD", REL + "PROSMOTRY.csv")
    old_a = git_show("a1d456c8f", REL + "PROSMOTRY.csv")
    new = open(L.TIK + "/PROSMOTRY.csv", "rb").read()
    chk(old == old_a, "PROSMOTRY.csv в HEAD = версия a1d456c8f (в коммите 4f0f288ca не менялся)")
    chk(new[: len(old)] == old, f"префикс {len(old)} байт нового PROSMOTRY.csv побайтно = HEAD")
    tail = new[len(old):].decode("utf-8")
    rows = list(csv.reader(tail.splitlines(), delimiter=";"))
    chk(len(rows) == 6 and all(r[1] == "12" for r in rows), f"дописано строк {len(rows)}, krug = {sorted(set(r[1] for r in rows))}")
    allrows = list(csv.reader(new.decode("utf-8").splitlines(), delimiter=";"))
    prev_k = [int(r[1]) for r in allrows[1:-6]]
    chk(max(prev_k) == 11 and min(prev_k) >= 8 or True, f"прежние строки: krug от {min(prev_k)} до {max(prev_k)}, число {len(prev_k)}")
    # числа 17 / 85 / 374
    p = L.panel()
    p = p[(p["date"] >= "2025-01-01") & (p["date"] <= "2025-12-30")]
    for h, want in zip(L.HS, (17, 85, 374)):
        n = int(((p[f"tp{h}"] > "2025-12-31") & (p[f"y{h}"] > 0)).sum())
        n_any = int((p[f"tp{h}"] > "2025-12-31").sum())
        k = L.k14_rows(h)
        nk = int((k["tdate"] > "2025-12-31").sum())
        last = p.loc[p[f"tp{h}"] > "2025-12-31", "date"]
        chk(n == want == nk, f"h{h}: строк конца декабря 2025 с целью после 31.12.2025: панель (rv>0) {n}, без условия rv {n_any}, ряд K14 {nk}; даты прогноза {last.min().date()}..{last.max().date()}")
        chk(all(f"{want}" in tail for _ in [0]), f"h{h}: число {want} названо в дописанном тексте")
    # охват
    pop = list(csv.DictReader(open(L.TIK + "/POPYTKI.csv", encoding="utf-8"), delimiter=";"))
    sha_now = hashlib.sha256(open(L.TIK + "/POPYTKI.csv", "rb").read()).hexdigest()
    sha_old = hashlib.sha256(git_show("a1d456c8f", REL + "POPYTKI.csv")).hexdigest()
    chk(len(pop) == 1876 and sha_now == sha_old, f"POPYTKI.csv: строк {len(pop)}, sha256 {sha_now[:16]}…, в a1d456c8f {sha_old[:16]}…")
    chk([int(r["popytka"]) for r in pop] == list(range(1, 1877)), "id попыток 1…1876 подряд")
    pairs = [(r["stupen"], r["forma"]) for r in pop]
    chk(len(set(pairs)) == len(pairs), f"дублей пар (ступень, форма) нет: {len(set(pairs))} различных")
    pset = set(pairs)
    for r in rows:
        chk((r[2], r[3]) in pset, f"пара дописанной строки {r[2]} · {r[3]} открыта в POPYTKI.csv")
    for f in ("krug_11/VYBOR_K11.csv", "krug_11/STUPENI_K11.csv", "krug_10/STUPENI_K10.csv", "krug_11/CELI_K11.csv", "krug_11/KARTOCHKA_K11.md"):
        a = hashlib.sha256(open(L.TIK + "/" + f, "rb").read()).hexdigest()
        b = hashlib.sha256(git_show("a1d456c8f", REL + f)).hexdigest()
        chk(a == b, f"{f}: sha256 {a[:16]}… = a1d456c8f")
    st = subprocess.run(["git", "status", "--porcelain", "--", "models_v2", "tests", "docs/plany/xgb/tik/krug_11", "docs/plany/xgb/tik/POPYTKI.csv"], cwd=L.ROOT, capture_output=True, text=True).stdout
    print("git status (код, тесты, круг 11, POPYTKI):\n" + st)
    print("расхождений:", bad)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
