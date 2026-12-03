"""Проверка списка мест MESTA_GL3.tsv и заполнение колонок «место в тексте» SPISOK.csv.
Запуск: python3 -I g3_mesta.py <par.tsv> <hits.tsv> <каталог gl3_tekst> <каталог TAB> [--fill]
par.tsv — выгрузка копии docx (dump.py), hits.tsv — попадания чисел (scan.py). Docx не читается и не меняется.
Без --fill ничего не пишет."""
import csv
import sys

par, hits, d, tab = sys.argv[1:5]
fill = "--fill" in sys.argv
text = {}
for line in open(par, encoding="utf-8"):
    pid, _st, t = line.rstrip("\n").split("\t", 2)
    if pid.startswith("P"):
        text[pid] = t

rows = list(csv.DictReader(open(d + "/SPISOK.csv", encoding="utf-8", newline="")))
fields = list(rows[0].keys())
keys = {}
for i, r in enumerate(rows, 1):
    keys.setdefault((r["таблица"], r["ключ_строки"], r["столбец_таблицы"]), []).append(i)
vne = set()
for t in ("3.1", "3.2", "3.3", "3.4", "3.5", "3.9"):
    for r in csv.DictReader(open("%s/TAB_ITOG_%s.csv" % (tab, t), encoding="utf-8")):
        if r["строка"].startswith("2026"):
            continue
        if r["оригинал"].strip() and (t, r["строка"], r["столбец"]) not in keys:
            vne.add((t, r["строка"], r["столбец"]))


def resolve(c):
    """ключ ячейки -> ('135', ключ SPISOK) | ('вне', ключ TAB); иначе None"""
    out = c.startswith("вне:")
    p = tuple(c[4:].split("|")) if out else tuple(c.split("|"))
    if len(p) != 3:
        return None
    if out:
        return ("вне", p) if p in vne else None
    if p in keys:
        return ("135", p)
    for k in keys:
        if k[:2] == p[:2] and k[2].startswith(p[2] + " (расширение"):
            return ("135", k)
    return None


mesta = list(csv.DictReader(open(d + "/MESTA_GL3.tsv", encoding="utf-8", newline=""), delimiter="\t"))
err = []
main_of, same_of, vne_used = {}, {}, {}
for m in mesta:
    t = text.get(m["абзац"])
    if t is None or m["цитата"] not in t:
        err.append("цитата не найдена в абзаце: %s %s" % (m["id"], m["абзац"]))
    if len(m["цитата"]) > 200:
        err.append("цитата длиннее 200: %s" % m["id"])
    n = int(m["абзац"][1:])
    if (m["зона"] == "гл3") != (574 <= n <= 649):
        err.append("зона не совпала с абзацем: %s" % m["id"])
    if m["меняется_вывод"] not in ("да", "нет", "не определено"):
        err.append("пометка вывода: %s" % m["id"])
    if not m["новое_R14_до_выпуска"].strip():
        err.append("нет нового значения: %s" % m["id"])
    for col, store in (("ячейки", main_of), ("тот_же_показатель", same_of)):
        for c in filter(None, (x.strip() for x in m[col].split(";"))):
            r = resolve(c)
            if r is None:
                err.append("ячейка не найдена: %s «%s»" % (m["id"], c))
            elif r[0] == "135":
                store.setdefault(r[1], []).append(m)
            else:
                vne_used.setdefault(r[1], []).append(m)

lozh = list(csv.DictReader(open(d + "/LOZHNYE.tsv", encoding="utf-8", newline=""), delimiter="\t"))
lz = {(x["абзац"], x["найдено"]) for x in lozh}
nepokr = []
for h in csv.DictReader(open(hits, encoding="utf-8", newline=""), delimiter="\t"):
    cov = any(m["абзац"] == h["абзац"] and h["найдено"] in m["цитата"] for m in mesta)
    if not cov and (h["абзац"], h["найдено"]) not in lz:
        nepokr.append((h["абзац"], h["найдено"]))
for x in lozh:
    if x["найдено"] not in text.get(x["абзац"], ""):
        err.append("ложное совпадение не найдено в абзаце: %s %s" % (x["абзац"], x["найдено"]))

gl3 = [m for m in mesta if m["зона"] == "гл3"]
out = [m for m in mesta if m["зона"] == "вне"]
cnt = lambda ms, v: sum(1 for m in ms if m["меняется_вывод"] == v)
bez = [i for k, ids in keys.items() if k not in main_of and k not in same_of for i in ids]
bez135 = [i for i in bez if rows[i - 1]["в_135"] == "1"]
bez12 = [i for i in bez if rows[i - 1]["в_135"] != "1"]
kl135 = {k for k, ids in keys.items() if any(rows[i - 1]["в_135"] == "1" for i in ids)}
print("мест всего", len(mesta), "| глава 3:", len(gl3), "| вне главы 3:", len(out))
print("меняется вывод: да", cnt(mesta, "да"), "(гл3 %d, вне %d)" % (cnt(gl3, "да"), cnt(out, "да")),
      "| нет", cnt(mesta, "нет"), "| не определено", cnt(mesta, "не определено"))
print("ключей ячеек в SPISOK", len(keys), "| из них в 135:", len(kl135),
      "| с местом (прямо)", sum(1 for k in keys if k in main_of),
      "| только тот же показатель", sum(1 for k in keys if k not in main_of and k in same_of),
      "| без упоминаний", sum(1 for k in keys if k not in main_of and k not in same_of))
print("строк SPISOK (ячейка × поле):", len(rows), "| с местом:", len(rows) - len(bez),
      "| без упоминаний:", len(bez), "| из них в 135:", len(bez135), "| сверх 135:", len(bez12))
print("id без упоминаний (в 135):", ",".join(map(str, sorted(bez135))))
print("id без упоминаний (сверх 135):", ",".join(map(str, sorted(bez12))))
print("ячеек вне 135 (напечатано, не в перечне) всего", len(vne), "| с местом", len(vne_used),
      "| без упоминаний", len(vne - set(vne_used)))
print("вне 135 без упоминаний:", "; ".join("|".join(k) for k in sorted(vne - set(vne_used))) or "нет")
print("ложных совпадений", len(lozh), "| попаданий поиска вне списков:", len(nepokr), nepokr)
print("ошибок", len(err))
for e in err:
    print("  ", e)

if fill and not err and not nepokr:
    C1, C2 = "место_в_тексте_главы_3", "меняется_формулировка_вывода"
    order = {"да": 0, "не определено": 1, "нет": 2}
    for i, r in enumerate(rows, 1):
        k = (r["таблица"], r["ключ_строки"], r["столбец_таблицы"])
        a, b = main_of.get(k, []), [m for m in same_of.get(k, []) if m not in main_of.get(k, [])]
        if not a and not b:
            r[C1] = "в прозе не упоминается (docx прочитан 03.12)"
            r[C2] = "нет мест"
            continue
        parts = []
        if a:
            parts.append("; ".join("%s %s (%s)" % (m["id"], m["абзац"], m["раздел"]) for m in a))
        if b:
            parts.append("тот же показатель: " + "; ".join("%s %s" % (m["id"], m["абзац"]) for m in b))
        r[C1] = " | ".join(parts)
        v = sorted({m["меняется_вывод"] for m in a + b}, key=order.get)
        da = [m["id"] for m in a + b if m["меняется_вывод"] == "да"]
        r[C2] = v[0] + (" (" + ", ".join(da) + ")" if da else "")
    with open(d + "/SPISOK.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("SPISOK.csv: заполнено строк", len(rows))
sys.exit(1 if err or nepokr else 0)
