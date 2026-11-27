"""Схлопывание побайтных дублей клонами APFS (docs/cikly_lishnie/k2_n3.md).

Для каждой строки (эталон E, копия P): размер равен, байты равны (filecmp, shallow=False) — иначе пропуск;
cp -c E → P.k2c, mtime/atime и права P, повторная сверка байтов, os.replace. Пути, байты, mtime и права не меняются.
Каталоги параллельной сессии и data/ — пропуск (data/ — только с третьим аргументом `data`, запуск владельцем).
Пути с годами 2022+ или «test» в имени — пропуск: данные теста не читаются (dannye.md п. 2–4). Журнал — TSV: статус, путь.
Запуск: python3 klon.py список.tsv журнал.tsv [data]
"""
import filecmp, os, re, subprocess, sys

ROOT = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading"
SKIP = ("docs/otchety/gl3v/", "docs/otchety/harj_", "docs/otchety/s1_all_tickers/", "data/regen/gl3v/")
TEST = re.compile(r"202[2-9]|test|strat_test|OPENED_", re.I)


def main(tsv, log, data=False):
    os.chdir(ROOT)
    skip = SKIP if data else SKIP + ("data/",)
    n = {"ok": 0, "skip": 0, "diff": 0, "err": 0}
    with open(tsv) as f, open(log, "a") as out:
        next(f)
        for line in f:
            sha, size, e, p = line.rstrip("\n").split("\t")
            if (p.startswith(skip) or e.startswith(skip) or TEST.search(p) or TEST.search(e)
                    or not (os.path.isfile(e) and os.path.isfile(p))):
                n["skip"] += 1; out.write(f"skip\t{p}\n"); continue
            se, sp = os.stat(e), os.stat(p)
            if se.st_size != int(size) or sp.st_size != int(size) or not filecmp.cmp(e, p, shallow=False):
                n["diff"] += 1; out.write(f"diff\t{p}\n"); continue
            tmp = p + ".k2c"
            try:
                subprocess.run(["cp", "-c", e, tmp], check=True)
                os.utime(tmp, ns=(sp.st_atime_ns, sp.st_mtime_ns))
                os.chmod(tmp, sp.st_mode & 0o7777)
                if not filecmp.cmp(tmp, p, shallow=False):
                    raise RuntimeError("клон не равен копии")
                os.replace(tmp, p)
                n["ok"] += 1; out.write(f"ok\t{p}\n")
            except Exception as ex:  # копия остаётся нетронутой; временный файл убирается
                if os.path.exists(tmp):
                    os.remove(tmp)
                n["err"] += 1; out.write(f"err\t{p}\t{ex}\n")
    print(n)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], data=sys.argv[3:4] == ["data"])
