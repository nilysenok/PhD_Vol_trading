"""X032-П (в) и п. 7: манифест itog_x026/MANIFEST_X026.csv своим кодом.
(1) число строк = 21968; (2) все пути на диске, size и sha256 каждого файла совпали (пересчёт); (3) в git-версии a1d456c8f строк было 21919, добавлено ровно 49 (все пути ryady_x032/), прежние не менялись;
(4) файлы в каталогах манифеста на диске, не вошедшие в манифест; (5) MANIFEST_X026.md называет число файлов - какое.
Запуск: cd <копия>; OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/x032/x32_p7_manifest.py"""
import csv
import os
import re
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, "docs/plany/xgb/proverki/x032")
import x32_lib as L  # noqa: E402

BASE = L.ROOT + "/data/regen/gl3v/XGBTIK/"
bad = 0


def chk(ok, msg):
    global bad
    bad += (not ok)
    print(("ok   " if ok else "РАСХОЖДЕНИЕ ") + msg)


def main() -> int:
    rows = list(csv.DictReader(open(L.TIK + "/itog_x026/MANIFEST_X026.csv", encoding="utf-8"), delimiter=";"))
    chk(len(rows) == 21968, f"строк манифеста {len(rows)}")
    miss = wrong_size = wrong_sha = 0
    for r in rows:
        f = BASE + r["path"]
        if not os.path.isfile(f):
            miss += 1
            continue
        if os.path.getsize(f) != int(r["size"]):
            wrong_size += 1
            continue
        if L.sha(f) != r["sha256"]:
            wrong_sha += 1
    chk(miss == wrong_size == wrong_sha == 0, f"диск против манифеста: нет файла {miss}, размер {wrong_size}, sha256 {wrong_sha}")
    old = subprocess.run(["git", "show", "a1d456c8f:docs/plany/xgb/tik/itog_x026/MANIFEST_X026.csv"], cwd=L.ROOT, capture_output=True, text=True, check=True).stdout
    orows = list(csv.DictReader(old.splitlines(), delimiter=";"))
    chk(len(orows) == 21919, f"в a1d456c8f строк {len(orows)}")
    od = {r["path"]: (r["size"], r["sha256"]) for r in orows}
    nd = {r["path"]: (r["size"], r["sha256"]) for r in rows}
    added = sorted(set(nd) - set(od))
    removed = sorted(set(od) - set(nd))
    changed = [p for p in od if p in nd and od[p] != nd[p]]
    chk(len(added) == 49 and all(p.startswith("ryady_x032/") for p in added) and not removed and not changed, f"добавлено {len(added)} (все ryady_x032/: {all(p.startswith('ryady_x032/') for p in added)}), удалено {len(removed)}, изменено {len(changed)}")
    dirs = sorted({p.split("/")[0] for p in nd})
    print("   каталоги манифеста:", dirs)
    extra = []
    for d in dirs:
        for root, _, files in os.walk(BASE + d):
            for fn in files:
                rel = os.path.relpath(os.path.join(root, fn), BASE)
                if rel not in nd:
                    extra.append(rel)
    chk(not extra, f"файлов на диске в каталогах манифеста, но не в манифесте: {len(extra)} {extra[:5]}")
    md = open(L.TIK + "/itog_x026/MANIFEST_X026.md", encoding="utf-8").read()
    print("   MANIFEST_X026.md называет:", re.findall(r"(\d{5}) файл", md))
    print("расхождений:", bad)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
