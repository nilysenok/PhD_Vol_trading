"""Лист ИТ-Л1: таблицы сравнения версии с HAR-J K14 — чистые функции `res` (см. `st37_calc`) → тексты файлов; ничего не читает и не пишет.

Файлы (`render`): SRAVNENIE_K14.{md,csv}, VKLAD.{md,csv}, PO_GODAM.{md,csv}, TIKERY.{md,csv}. В md таблицы — в блоках ``` не шире 60 знаков, десятичная запятая; в csv — точка, `;`, шапка из строк `#`.
Знак разности: отрицательный — версия (или ряд слева) лучше базы; «разн,%» = (М17 версии / М17 базы − 1)·100. p_NW — Ньюи–Уэст, лаг max(5, h − 1), N(0,1); p_пр — тест проекта (лаг, HLN, t), двусторонние.
"""
from __future__ import annotations

import io

import pandas as pd

STATUS = "Статус: тест 2019–2025, потолок: выбор среди 1876 открытых пар (`POPYTKI.csv`, круги 1–11); отложенная выборка и данные после 27.02.2026 не читались; новых пар не открыто."
NAMES = {"k": "K14", "o": "опора", "ob": "опора*", "v": "версия", "b25": "о+0,25б", "old": "X-025", "st": "ст.опора"}
WIN_RU = {"full": "full А", "bez2022": "без 2022", "2019": "2019", "dev": "dev", "fullB": "full Б", "t19sep": "2019 отд."}
HS = (1, 5, 22)
WIDTH = 60


def fc(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def fp(p: float) -> str:
    return "<0,0001" if p < 1e-4 else fc(p, 4)


def csv_text(df: pd.DataFrame, head: list) -> str:
    buf = io.StringIO()
    buf.write("\n".join("# " + ln for ln in head) + "\n")
    df.to_csv(buf, sep=";", index=False, float_format="%.6f", lineterminator="\n")
    return buf.getvalue()


def head_lines(res: dict, title: str) -> list:
    v = "; ".join(f"h{h} `{res['version'][h]['stupen']} · {res['version'][h]['forma']}`" for h in HS)
    sha = [f"{k}: {s}" for k, s in res["shas"].items()]
    return [title, STATUS, "Версия по горизонтам (из `krug_11/VYBOR_K11.csv`): " + v, "База сравнения: HAR-J K14 (`…_gl3v_harj/docs/plany/harj/ITOG2/ryady/`, только чтение). Чтение А: год даты прогноза 2017–2025, rv > 0.", "Источники и sha256 входов:"] + sha


def _md_head(res: dict, title: str) -> str:
    h = head_lines(res, "")[1:]
    return f"# {title}\n\n" + "\n\n".join(h[:3]) + "\n\nИсточники и sha256 входов:\n" + "\n".join(f"- {s}" for s in h[4:]) + "\n\n"


def fence(lines: list) -> str:
    return "```\n" + "\n".join(lines) + "\n```\n"


def legend(res: dict, h: int) -> list:
    return [f"{NAMES[k]:9s}{st} · {fm}" if fm else f"{NAMES[k]:9s}{st}" for k, (st, fm, _) in res["per_h"][h]["info"].items()]


def sravn_md(res: dict) -> str:
    out = _md_head(res, "Версия XGBoost по тикерам против HAR-J K14: тест Дибольда — Мариано (ИТ-Л1)")
    out += ("d_t — по дням даты прогноза: сумма по строкам даты (потеря версии − потеря K14) / (17 · n бумаги); сумма ряда = разность М17 (версия − K14; в README HAR-J знак обратный — K14 − версия, "
            "двусторонние p от знака не зависят; отрицательная разность — версия лучше). Окна — по году ДАТЫ прогноза; «без 2022» — "
            "full без дат 2022 года; «2019» — даты 2019 года общего прогона K14, «2019 отд.» — справка: отдельный прогон HAR-J (обучение 2014–2017). «full Б» — чтение Б "
            "(цель не позже 31.12.2025).\n\n")
    for h in HS:
        sr = res["per_h"][h]["sravn"]
        v = res["version"][h]
        rows = [f"h{h}: {v['stupen']} · {v['forma']} против K14", f"{'окно':11s}{'версия':>8s}{'K14':>8s}{'разн,%':>8s}{'p_NW':>8s}{'p_пр':>8s}"]
        for w in ("full", "bez2022", "2019", "t19sep", "fullB"):
            e = sr[w]
            rows.append(f"{WIN_RU[w]:11s}{fc(e['m17_a']):>8s}{fc(e['m17_b']):>8s}{fc(e['razn_pct'], 1):>8s}{fp(e['p_nw']):>8s}{fp(e['p_proekt']):>8s}")
        out += fence(rows) + "\n"
    rows = [f"{'Холм по трём h':14s}{'':3s}{'p_NW':>8s}{'Холм':>8s}{'p_пр':>8s}{'Холм':>8s}"]
    for w in ("full", "bez2022", "2019"):
        for h in HS:
            p = res["holm"][w][h]
            rows.append(f"{WIN_RU[w]:11s}{'h' + str(h):>6s}{fp(p[0]):>8s}{fp(p[1]):>8s}{fp(p[2]):>8s}{fp(p[3]):>8s}")
    out += fence(rows) + "\n"
    rows = [f"{'h':3s}{'А: версия':>10s}{'K14':>8s}{'%':>7s}  {'Б: версия':>10s}{'K14':>8s}{'%':>7s}"]
    for h in HS:
        a, b = res["per_h"][h]["sravn"]["full"], res["per_h"][h]["sravn"]["fullB"]
        rows.append(f"{h:<3d}{fc(a['m17_a']):>10s}{fc(a['m17_b']):>8s}{fc(a['razn_pct'], 1):>7s}  {fc(b['m17_a']):>10s}{fc(b['m17_b']):>8s}{fc(b['razn_pct'], 1):>7s}")
    return out + "Чтение Б рядом (full):\n\n" + fence(rows)


def sravn_csv(res: dict) -> str:
    rows = []
    for h in HS:
        for w, e in res["per_h"][h]["sravn"].items():
            hp = res["holm"].get(w, {}).get(h, (None,) * 4)
            rows.append({"h": h, "okno": w, "n_rows": e["n_rows"], "n_dates": e["n_dates"], "m17_versiya": e["m17_a"], "m17_k14": e["m17_b"], "razn": e["razn"], "razn_pct": e["razn_pct"],
                         "dm": e["dm"], "lag": e["lag"], "p_nw": e["p_nw"], "p_nw_holm": hp[1], "p_proekt": e["p_proekt"], "p_proekt_holm": hp[3], "n_buzhag_luchshe": e["n_luchshe"]})
    return csv_text(pd.DataFrame(rows), head_lines(res, "SRAVNENIE_K14.csv: версия против HAR-J K14, окна full / bez2022 / 2019 / fullB / t19sep (2019 против отдельного прогона HAR-J)"))


def level_rows(res: dict, h: int) -> list:
    m, kp, info = res["per_h"][h]["m17"], res["per_h"][h]["k14pct"], res["per_h"][h]["info"]
    rows = [f"{'ряд':9s}{'full':>8s}{'без22':>8s}{'2019':>8s}{'dev':>8s}"]
    for k in info:
        rows.append(f"{NAMES[k]:9s}" + "".join(f"{fc(m[k][w]):>8s}" for w in ("full", "bez2022", "2019", "dev")))
    rows += ["", f"{'к K14, %':9s}{'full':>8s}{'без22':>8s}{'2019':>8s}{'dev':>8s}"]
    rows += [f"{NAMES[k]:9s}" + "".join(f"{fc(kp[k][w], 1):>8s}" for w in ("full", "bez2022", "2019", "dev")) for k in kp]
    return rows


def step_rows(res: dict, h: int) -> list:
    rows = [f"{'шаг':16s}{'окно':9s}{'разн,%':>7s}{'p_NW':>8s}{'p_пр':>8s}"]
    for e in res["per_h"][h]["shagi"]:
        a, b = NAMES[e["a"]], NAMES[e["b"]]
        rows.append(f"{b + '>' + a:16s}{WIN_RU[e['okno']]:9s}{fc(e['razn_pct'], 1):>7s}{fp(e['p_nw']):>8s}{fp(e['p_proekt']):>8s}")
    return rows


def phrase(res: dict, h: int) -> str:
    """Две фразы по числам: что даёт опора (шаг К14 > опора) и что деревья (шаг опора > версия), М17 в %, окна full / без 2022 / 2019."""
    st = {(e["shag"], e["okno"]): e["razn_pct"] for e in res["per_h"][h]["shagi"]}
    def s(shag):
        return ", ".join(f"{WIN_RU[w]} {fc(st[(shag, w)], 1)} %" for w in ("full", "bez2022", "2019"))
    return (f"h{h}: опора без деревьев относительно K14 меняет М17 так: {s('k>o')}. Деревья (версия относительно опоры в той же форме) меняют М17 так: {s('o>v')}.")


def vklad_md(res: dict) -> str:
    out = _md_head(res, "Вклад опоры и деревьев: K14 → опора без деревьев → версия (ИТ-Л1)")
    out += ("М17, чтение А (full 2017–2025; без 2022; тест 2019 — общий прогон; dev — цель не позже 31.12.2021). Опора — `T28lxc62g_0`; опора* — она же в лучшей по dev форме (если форма отличается от формы версии); "
            "о+0,25б — `T28lxc62gb25`; X-025 — прежняя версия (старая опора с деревьями); ст.опора — `T28st_0` («старая опора честно»). Лучшая по dev форма выбрана по `OCENKA_dev_L2.csv` — потолок.\n\n")
    for h in HS:
        out += f"## h{h}\n\n" + fence(legend(res, h)) + "\n" + fence(level_rows(res, h)) + "\nШаги (тест разности потерь на каждом шаге):\n\n" + fence(step_rows(res, h)) + "\n" + phrase(res, h) + "\n\n"
    return out


def vklad_csv(res: dict) -> str:
    rows = []
    for h in HS:
        P = res["per_h"][h]
        for k, (st, fm, _) in P["info"].items():
            for w, x in P["m17"][k].items():
                rows.append({"tip": "uroven", "h": h, "ryad": NAMES[k], "stupen": st, "forma": fm, "okno": w, "m17": x, "razn_pct": 0.0 if k == "k" else P["k14pct"][k][w], "p_nw": None, "p_proekt": None, "baza": "K14"})
        for e in P["shagi"]:
            st, fm, _ = P["info"][e["a"]]
            rows.append({"tip": "shag", "h": h, "ryad": NAMES[e["a"]], "stupen": st, "forma": fm, "okno": e["okno"], "m17": e["m17_a"], "razn_pct": e["razn_pct"], "p_nw": e["p_nw"], "p_proekt": e["p_proekt"], "baza": NAMES[e["b"]]})
    return csv_text(pd.DataFrame(rows), head_lines(res, "VKLAD.csv: tip=uroven — М17 ряда (razn_pct — к K14), tip=shag — шаг ряда к baza с тестом разности потерь"))


def godam_md(res: dict) -> str:
    out = _md_head(res, "QLIKE по годам 2017–2025: версия, опора без деревьев, K14 (ИТ-Л1)")
    out += "М17 года — среднее по 17 бумагам среднего дневной QLIKE бумаги за год даты прогноза. «в/K14» — версия к K14 в %; «о/K14» — опора (форма версии) к K14; «хуже» — версия хуже K14.\n\n"
    for h in HS:
        g = res["per_h"][h]["godam"]
        rows = [f"{'год':5s}{'версия':>8s}{'опора':>8s}{'K14':>8s}{'в/K14':>7s}{'о/K14':>7s}  хуже"]
        for _, r in g.iterrows():
            rows.append(f"{int(r['god']):<5d}{fc(r['v']):>8s}{fc(r['o']):>8s}{fc(r['k']):>8s}{fc(100 * (r['v'] / r['k'] - 1), 1):>7s}{fc(100 * (r['o'] / r['k'] - 1), 1):>7s}  {'да' if r['v'] > r['k'] else ''}")
        out += f"## h{h} — {res['version'][h]['stupen']} · {res['version'][h]['forma']}\n\n" + fence(rows) + "\n"
    return out


def godam_csv(res: dict) -> str:
    rows = []
    for h in HS:
        for _, r in res["per_h"][h]["godam"].iterrows():
            rows.append({"h": h, "god": int(r["god"]), "n_rows": int(r["n_rows"]), "versiya": r["v"], "opora": r["o"], "k14": r["k"], "versiya_k14_pct": 100 * (r["v"] / r["k"] - 1), "opora_k14_pct": 100 * (r["o"] / r["k"] - 1)})
    return csv_text(pd.DataFrame(rows), head_lines(res, "PO_GODAM.csv: М17 года версии, опоры без деревьев (форма версии) и K14"))


def tikery_md(res: dict) -> str:
    out = _md_head(res, "17 бумаг: версия против HAR-J K14, full А и тест 2019 (ИТ-Л1)")
    out += "Средний дневной QLIKE бумаги в окне; «%» — версия к K14 (отрицательный — версия лучше). 2019 — общий прогон K14.\n\n"
    for h in HS:
        t = res["per_h"][h]["tikery"]
        rows = [f"{'бумага':6s}{'full':>5s}{'K14':>7s}{'%':>7s} |{'2019':>6s}{'K14':>7s}{'%':>7s}"]
        for tk, r in t.iterrows():
            rows.append(f"{tk:5s}{fc(r['full_a']):>6s}{fc(r['full_b']):>7s}{fc(r['full_pct'], 1):>7s} |{fc(r['2019_a']):>6s}{fc(r['2019_b']):>7s}{fc(r['2019_pct'], 1):>7s}")
        rows.append(f"{'М17':5s}{fc(t['full_a'].mean()):>6s}{fc(t['full_b'].mean()):>7s}{'':>7s} |{fc(t['2019_a'].mean()):>6s}{fc(t['2019_b'].mean()):>7s}")
        rows.append(f"лучше K14: full {int((t['full_pct'] < 0).sum())} из 17; 2019 {int((t['2019_pct'] < 0).sum())} из 17")
        out += f"## h{h} — {res['version'][h]['stupen']} · {res['version'][h]['forma']}\n\n" + fence(rows) + "\n"
    return out


def tikery_csv(res: dict) -> str:
    rows = []
    for h in HS:
        for tk, r in res["per_h"][h]["tikery"].iterrows():
            rows.append({"h": h, "bumaga": tk, "full_versiya": r["full_a"], "full_k14": r["full_b"], "full_pct": r["full_pct"], "t2019_versiya": r["2019_a"], "t2019_k14": r["2019_b"], "t2019_pct": r["2019_pct"]})
    return csv_text(pd.DataFrame(rows), head_lines(res, "TIKERY.csv: QLIKE бумаги версии и K14, full А и 2019 (общий прогон)"))


def render(res: dict) -> dict:
    """{имя файла: текст} — десять файлов (md и csv: SRAVNENIE_K14, VKLAD, PO_GODAM, TIKERY)."""
    return {"SRAVNENIE_K14.md": sravn_md(res), "SRAVNENIE_K14.csv": sravn_csv(res), "VKLAD.md": vklad_md(res), "VKLAD.csv": vklad_csv(res), "PO_GODAM.md": godam_md(res),
            "PO_GODAM.csv": godam_csv(res), "TIKERY.md": tikery_md(res), "TIKERY.csv": tikery_csv(res)}


def too_wide(text: str) -> list:
    """Строки внутри блоков ``` шире WIDTH знаков."""
    bad, inside = [], False
    for ln in text.splitlines():
        if ln.startswith("```"):
            inside = not inside
        elif inside and len(ln) > WIDTH:
            bad.append(ln)
    return bad
