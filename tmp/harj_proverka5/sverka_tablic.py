"""П5, G2: каждая таблица OKNO2.md против csv пакета (семь окон — без пересчёта). Запуск из корня копии: python3 tmp/harj_proverka5/sverka_tablic.py
Приложение (а, з), раздел 3 отчёта владельцу, подписи и выводы — sverka_pril.py (берёт отсюда разбор таблиц и csv)."""
import re

import pandas as pd

H = "docs/plany/harj"
D2 = f"{H}/OKNO2"
IDS = ["O2.W12", "O2.W18", "O2.W24", "O2.W36", "O2.W48", "O2.W62", "O2.RAS"]
LAB = {"1 год": "O2.W12", "1,5 года": "O2.W18", "2 года": "O2.W24", "3 года": "O2.W36", "4 года": "O2.W48", "62 мес.*": "O2.W62", "62 мес. (базовая)": "O2.W62", "расширяющееся": "O2.RAS", "расшир.": "O2.RAS"}
COL7 = {"12м": "O2.W12", "18м": "O2.W18", "24м": "O2.W24", "36м": "O2.W36", "48м": "O2.W48", "62м*": "O2.W62", "расш.": "O2.RAS"}
bad, n_cells = [], [0]


def csv(name):
    return pd.read_csv(f"{D2}/{name}", comment="#")


m17, t19, dm, goda, tik, ras, pz = (csv(f"OKNO2_{x}.csv") for x in ("M17", "T2019", "DM", "GODA", "TIKERY", "RAS", "PARY_ZAMENY"))
M = m17.set_index(["okno", "h", "period"])
T = t19.set_index(["okno", "h"])
DM = dm.set_index(["okno", "h", "period", "variant"])


def ru(x):
    return x.replace(".", ",").replace("-", "−")


def f(x, n):
    return ru(f"{x:.{n}f}")


def s(x, n):
    return ru(f"{x:+.{n}f}")


def tables(path):
    """Таблицы файла: заголовок (последняя непустая строка перед таблицей), номер раздела, шапка, строки с номерами строк файла."""
    out, head, sec, cur = [], "", "", None
    for i, line in enumerate(open(path, encoding="utf-8").read().split("\n"), 1):
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cur is None:
                cur = {"head": head, "sec": sec, "cols": cells, "rows": [], "line": i, "width": 0}
                out.append(cur)
            elif not set(line) <= set("|-: "):
                cur["rows"].append((i, cells))
            cur["width"] = max(cur["width"], len(line))
        else:
            cur = None
            if line.startswith("#"):
                sec = line.lstrip("# ").split(" ")[0].rstrip(".")
            if line.strip():
                head = line.strip()
    return out


def chk(path, line, got, exp, what):
    n_cells[0] += 1
    if got != exp:
        bad.append(f"{path}:{line}: {what}: написано «{got}», по источнику «{exp}»")


def hh(c):
    return int(c.split(" ")[0][1:])


def rule(hd, sec, per):
    """Функция (окно, h) -> ожидаемая ячейка для таблицы «окно × h» файла OKNO2.md; None — не распознана."""
    if sec == "2":
        if hd.startswith("Период"):
            return lambda w, h: f(M.loc[(w, h, per), "m17"], 6)
        if hd.startswith("К базовой"):
            return lambda w, h: s(M.loc[(w, h, per), "otkl_ot_bazy_pct"], 2)
        if hd.startswith("Среднее девяти годовых ("):
            return lambda w, h: f(M.loc[(w, h, "A"), "m17_sred_godovykh"], 6)
        if hd.startswith("Среднее девяти годовых к"):
            return lambda w, h: s(100 * (M.loc[(w, h, "A"), "m17_sred_godovykh"] / M.loc[("O2.W62", h, "A"), "m17_sred_godovykh"] - 1), 2)
    if sec == "3":
        return (lambda w, h: f(M.loc[(w, h, "2026"), "m17"], 6)) if hd.startswith("М17") else (lambda w, h: s(M.loc[(w, h, "2026"), "otkl_ot_bazy_pct"], 2))
    if sec == "4":
        if hd.startswith("М17"):
            return lambda w, h: f(T.loc[(w, h), "m17_test2019"], 6)
        if hd.startswith("К базовой"):
            return lambda w, h: s(T.loc[(w, h), "otkl_ot_bazy_pct"], 2)
        if hd.startswith("Пар на бумагу"):
            return lambda w, h: f"{int(T.loc[(w, h), 'n_par_min'])}/{int(T.loc[(w, h), 'n_par_med'])}"
    if sec == "5":
        mm = re.match(r"Вариант «(.+)», период до (\S+): (.+)", hd)
        if mm:
            var, what = mm.group(1), mm.group(3)
            col, fmt = next((c, g) for k, c, g in (("статистика", "dm_hln", lambda x: s(x, 2)), ("p (двуст", "p2", lambda x: f(x, 4)), ("p Холма", "p2_holm", lambda x: f(x, 4)), ("ACF", "acf1", lambda x: s(x, 2))) if what.startswith(k))
            return lambda w, h: "—" if w == "O2.W62" else fmt(DM.loc[(w, h, per, var), col])
        if hd.startswith("Период до"):
            return lambda w, h: "—" if w == "O2.W62" else f"{int(DM.loc[(w, h, per, 'карточка'), 'n_bumag_luchshe'])}/{int(DM.loc[(w, h, per, 'карточка'), 'n_bumag_huzhe'])}"
    if sec == "6":
        if hd.startswith("Доля замен"):
            return lambda w, h: f(M.loc[(w, h, per), "dolya_zamen_pct"], 2)
        if hd.startswith("Число замен"):
            return lambda w, h: str(int(M.loc[(w, h, "A"), "n_zamen"]))
        if hd.startswith("Пар на регрессию"):
            return lambda w, h: f"{int(M.loc[(w, h, 'A'), 'n_par_min'])}/{int(M.loc[(w, h, 'A'), 'n_par_med'])}"
        if hd.startswith("М17 без замен"):
            return lambda w, h: f(M.loc[(w, h, "A"), "m17_bez_zamen"], 6)
    return None


def okno2_md():
    P, n_tab = f"{D2}/OKNO2.md", 0
    for t in tables(P):
        hd, sec, cols = t["head"], t["sec"], t["cols"]
        per = "B" if "03.02.2026" in hd else "A"
        n_tab += 1
        if t["width"] > 60:
            bad.append(f"{P}:{t['line']}: таблица шире 60 знаков ({t['width']})")
        if cols[0] == "окно" and cols[1:4] == ["h1", "h5", "h22"]:
            fn = rule(hd, sec, per)
            if fn is None:
                bad.append(f"{P}:{t['line']}: таблица не распознана («{hd[:50]}»)")
                continue
            if [LAB[r[0]] for _, r in t["rows"]] != IDS:
                bad.append(f"{P}:{t['line']}: в таблице не семь окон")
            for line, r in t["rows"]:
                for c, cell in zip(cols[1:4], r[1:4]):
                    chk(P, line, cell, fn(LAB[r[0]], hh(c)), f"{hd} / {r[0]} / {c}")
        elif cols[:2] == ["окно", "от"]:
            for line, r in t["rows"]:
                x = T.loc[(LAB[r[0]], 1)]
                chk(P, line, r[1:4], [x["obuchenie_ot"], x["obuchenie_do"], x["cel_do"]], f"границы обучения {r[0]}")
        elif cols[0] == "год" and cols[-1] == "равны":
            for line, r in t["rows"]:
                y = 2026 if "2026" in r[0] else int(r[0])
                for c, cell in zip(cols[1:4], r[1:4]):
                    g = ras[(ras["god"] == y) & (ras["h"] == hh(c))].iloc[0]
                    chk(P, line, cell, f"{g['n_par_med_okno62']:.0f}/{g['n_par_med_rasshir']:.0f}", f"пары {y} {c}")
                chk(P, line, r[4], "да" if ras[ras["god"] == y]["ryady_ravny"].all() else "нет", f"равны {y}")
        elif cols[0] == "год" and hd.startswith("O2.W12 по годам"):
            for line, r in t["rows"]:
                for c, cell in zip(cols[1:4], r[1:4]):
                    g = pz[(pz["okno"] == "O2.W12") & (pz["h"] == hh(c)) & (pz["god"] == int(r[0])) & (pz["scope"] != "test2019")]
                    chk(P, line, cell, f"{int(g['n_par'].min())}/{f(100 * g['n_zamen'].sum() / g['n_strok'].sum(), 1)}", f"W12 по годам {r[0]} {c}")
        elif cols[0] in ("h1", "h5", "h22") and sec.startswith("7"):
            h = hh(cols[0])
            for line, r in t["rows"]:
                for c, cell in zip(cols[1:], r[1:]):
                    w = COL7[c]
                    if re.match(r"^\d{4}$|янв", r[0]):
                        y = 2026 if "2026" in r[0] else int(r[0])
                        exp = f(goda[(goda["okno"] == w) & (goda["h"] == h) & (goda["god"] == y)]["m17_goda"].iloc[0], 4)
                    elif r[0] == "М17":
                        exp = f(M.loc[(w, h, per), "m17"], 4)
                    else:
                        exp = f(tik[(tik["okno"] == w) & (tik["h"] == h) & (tik["ticker"] == r[0])][f"qlike_{per}"].iloc[0], 4)
                    chk(P, line, cell, exp, f"7: {r[0]} {c} h{h} {per}")
        else:
            bad.append(f"{P}:{t['line']}: таблица не распознана («{hd[:50]}»)")
    return n_tab


def finish(tag):
    if bad:
        print(f"РАСХОЖДЕНИЯ ({len(bad)}):")
        for x in bad:
            print("  ", x)
        raise SystemExit(1)
    print(tag)


if __name__ == "__main__":
    n = okno2_md()
    # первая строка «Вывод» и раздел 10 файла OKNO2.md — счётные утверждения
    txt = open(f"{D2}/OKNO2.md", encoding="utf-8").read()
    o = {(w, h): M.loc[(w, h, "A"), "otkl_ot_bazy_pct"] for w in IDS for h in (1, 5, 22)}
    exp = "окно 1 год " + " / ".join(s(o[("O2.W12", h)], 1) for h in (1, 5, 22)) + " %, окно 2 года " + " / ".join(s(o[("O2.W24", h)], 1) for h in (1, 5, 22)) + " %, расширяющееся " + " / ".join(s(o[("O2.RAS", h)], 1) for h in (1, 5, 22)) + " %"
    chk(f"{D2}/OKNO2.md", 1, exp in txt.split("\n")[0], True, f"первая строка «Вывод» содержит «{exp}»")
    short = IDS[:3]
    a = sum(M.loc[(w, h, "A"), "m17"] < M.loc[("O2.W62", h, "A"), "m17"] for w in short for h in (1, 5, 22))
    b = sum(T.loc[(w, h), "m17_test2019"] < T.loc[("O2.W62", h), "m17_test2019"] for w in short for h in (1, 5, 22))
    chk(f"{D2}/OKNO2.md", 878, f"точнее в {a} из 9 клеток «окно × горизонт» за 2017–2025 и в {b} из 9 клеток теста 2019" in txt, True, f"раздел 10: точнее в {a} из 9 и в {b} из 9")
    print(f"OKNO2.md: таблиц {n}, ячеек и утверждений сверено {n_cells[0]}, расхождений {len(bad)}")
    finish("G2 OK")
