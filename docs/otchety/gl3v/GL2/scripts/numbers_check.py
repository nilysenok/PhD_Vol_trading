"""G7: каждое число текста — строка CH2_BYLO_STALO.csv; источник существует, sha совпал, исходное значение найдено в файле."""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: E402


def check(doc=None, rows=None):
    doc = doc if doc is not None else open(lib.GL2 + "CH2_MODELI_R12.md", encoding="utf-8").read()
    if rows is None:
        with open(lib.GL2 + "CH2_BYLO_STALO.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    num = [r for r in rows if r["id"].startswith("N")]
    shown = {r["стало"].lstrip("-") for r in num} | {r["было"].lstrip("-") for r in num if r["было"]}
    nums = lib.numbers_in(doc)
    nosrc = sorted({x for x in nums if x not in shown})
    bad = []
    cache = {}
    for r in num:
        f = r["источник_файл"]
        full = lib.COPY + "/" + f
        if not os.path.exists(full):
            bad.append("%s: нет файла %s" % (r["id"], f))
            continue
        if f not in cache:
            cache[f] = (lib.sha(f)[:16], open(full, encoding="utf-8").read())
        s16, txt = cache[f]
        if s16 != r["sha256_16"]:
            bad.append("%s: sha источника расходится" % r["id"])
        if r["вывод"] == "нет":
            if r["значение_исходное"] not in txt:
                bad.append("%s: исходное значение %s не найдено в %s" % (r["id"], r["значение_исходное"], f))
            nd = len(r["стало"].split(",")[1]) if "," in r["стало"] else 0
            if abs(float(r["стало"].replace(",", ".")) - float(r["значение_исходное"].replace(",", "."))) > 0.5 * 10 ** (-nd) + 1e-12:
                bad.append("%s: показанное %s не равно исходному %s" % (r["id"], r["стало"], r["значение_исходное"]))
        if not r["источник_место"]:
            bad.append("%s: нет места в источнике" % r["id"])
    return len(nums), nosrc, bad


if __name__ == "__main__":
    nums, nosrc, bad = check()
    print("чисел в тексте %d, с источником %d, без источника %d%s; ошибок строк реестра %d%s" % (
        nums, nums - len(nosrc), len(nosrc), (" (" + ", ".join(nosrc) + ")") if nosrc else "", len(bad), (": " + "; ".join(bad[:5])) if bad else ""))
    sys.exit(1 if nosrc or bad else 0)
