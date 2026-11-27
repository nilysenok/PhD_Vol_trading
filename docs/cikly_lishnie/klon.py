"""Схлопывание побайтных дублей клонами APFS (docs/cikly_lishnie/k2_n3.md).

Для каждой строки (эталон E, копия P): размер равен, байты равны (filecmp, shallow=False) — иначе пропуск;
cp -c E → P.k2c, mtime/atime и права P, повторная сверка байтов, os.replace. Пути, байты, mtime и права не меняются.
Каталоги параллельной сессии и data/ — пропуск. Журнал — TSV: статус, путь.
"""
import filecmp, os, subprocess, sys

ROOT = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading"
SKIP = ("docs/otchety/gl3v/", "docs/otchety/harj_", "docs/otchety/s1_all_tickers/", "data/")


def main(tsv, log):
    os.chdir(ROOT)
    n = {"ok": 0, "skip": 0, "diff": 0, "err": 0}
    with open(tsv) as f, open(log, "a") as out:
        next(f)
        for line in f:
            sha, size, e, p = line.rstrip("\n").split("\t")
            if p.startswith(SKIP) or e.startswith(SKIP) or not (os.path.isfile(e) and os.path.isfile(p)):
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
    main(sys.argv[1], sys.argv[2])
