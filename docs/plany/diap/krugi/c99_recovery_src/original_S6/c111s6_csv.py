"""CSV просмотров (заголовок = cel/prosmotry_c98_S6.csv, CRLF, 8 полей) из prosmotry.jsonl + шаг 0 + медианы спреда. Пишет только в c111s_S6."""
import csv, json, io
MY = "/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad/c111s_S6"
ROOT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_diap"
h = next(csv.reader(open(ROOT + "/docs/plany/diap/cel/prosmotry_c98_S6.csv", encoding="utf-8", newline="")))
rec = [json.loads(s) for s in open(MY + "/prosmotry.jsonl", encoding="utf-8")]
assert len(rec) == 21, len(rec)
PR, NP = "процедура (в поправку не идёт): ", "пересчёт известного (в поправку не идёт): "
rows = [{"opis": PR + "шаг 0 — поиск по списку разрешённых файлов krugi/ (ls krugi/*.md без c9_razbor, c10_razbor, c11_razbor, c46_, "
                 "c48_ocenka, c49_, c1[0-9]_ocenka, c65_daty, c99_; 211 файлов из 230; xargs grep < список): «все поправки» — 0; «разом» — c62_obzor "
                 "(обзор литературы), c69 S6 (условия набора А разом) — не о поправках; «вместе», «одновременно», «спред … выход» — по отдельности "
                 "(c90, c95, c96 S6: спред; c83: выход), сочетания С + В и Я2 + С + В — 0. Дирижёра подтверждаю"}]
for r in rec:
    o, v = r["opis"], r["vid"]
    if v == "процедура":
        o = PR + o.split(": ", 1)[1]
    elif v == "пересчёт" and o.startswith("пересчёт известного: "):
        o = NP + o.split(": ", 1)[1]
    elif v == "пересчёт":
        o = o.replace("пересчёт известного (", "пересчёт известного (в поправку не идёт; ", 1)
    elif v == "таблица":
        o = o.replace("таблица (", "таблица (в поправку не идёт — из строк выше; ", 1)
    elif v == "ошибка":
        o = o.replace("ошибочный прогон: ", "ошибочный прогон (в поправку не идёт): ", 1)
    rows.append(dict(r, opis=o))
    if "в поправку (п. 1, С + В)" in o:
        rows.append({"opis": PR + "медианы спреда по бумаго-годам 17 бумаг 2015–2021 (формула c90): вход 18:00–18:40 0,112 %, выход 10:00–10:30 "
                             "0,103 % (нулей 24,4 %), выход В 13:10–13:30 0,060 % (нулей 21,0 %), день 0,076 %"})
buf = io.StringIO(); w = csv.writer(buf, lineterminator="\r\n"); w.writerow(h)
KL = ["sh", "R1", "R2", "doh", "pr", "prib"]
for n, r in enumerate(rows, 1):
    w.writerow([n, r["opis"]] + [("%.4f" % r[k]) if r.get(k) is not None else "" for k in KL])
with open(MY + "/prosmotry_c99_S6.csv", "w", encoding="utf-8", newline="") as f:
    f.write(buf.getvalue())
print("строк", len(rows), "полей", len(h), "в поправку", sum(r["opis"].startswith("в поправку") for r in rows))
