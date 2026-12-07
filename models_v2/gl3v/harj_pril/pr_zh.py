"""HARJ-PRIL, `P_zh_otbor.md`: порядок отбора — круги (клеток, просмотры full и акты теста 2019 нарастающим итогом), правило выбора (карточка круга 12 с уточнениями), запись до счёта (коммит карточки, регистрация, счёт; хэши), проверяющие, оговорка.
Источники — `CENTR/SCHET.json`, `CENTR/K12…K16/KARTA.json`, `CENTR/REESTR.csv`, карточки кругов, `git log --diff-filter=A` (время коммита карточки), отчёты `CENTR/PROVERKA_*.md`, `ITOG2/ITOG.md`."""
from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

from . import pr_fmt as F, pr_src as R

FILE = "P_zh_otbor.md"
KRUGI = (12, 13, 14, 15, 16)
TYPE = {12: "отбор", 13: "отбор", 14: "отбор", 15: "соседи", 16: "соседи"}
PROVERKA = ("CENTR/PROVERKA_K12_K13.md", "CENTR/PROVERKA_K14_K15.md", "CENTR/PROVERKA_K16.md")


def prior() -> tuple:
    """(кругов, просмотров) до центрирования: «было 11 кругов, 330 просмотров» в `ZHURNAL.md`; число просмотров сверено с `SCHET.json`."""
    m = re.search(r"было (\d+) кругов, (\d+) просмотров", R.text("ZHURNAL.md"))
    n, full = int(m.group(1)), int(m.group(2))
    if full != R.jsn("CENTR/SCHET.json")["nachalo"]["full"]:
        raise ValueError("ZHURNAL.md и SCHET.json расходятся в числе просмотров до круга 12")
    return n, full


def circles_rows() -> list:
    sch, n0 = R.jsn("CENTR/SCHET.json"), prior()[0]
    rows = [[f"1–{n0}", "—", str(sch["nachalo"]["full"]), str(sch["nachalo"]["full"]), str(sch["nachalo"]["t2019"]), str(sch["nachalo"]["t2019"])]]
    for n in KRUGI:
        k = sch["krugi"][str(n)]
        rows.append([f"{n} {TYPE[n]}", str(R.jsn(f"CENTR/K{n}/KARTA.json")["kletok"]), str(k["full_v_kruge"]), str(k["full_nakopl"]), str(k["t2019_v_kruge"]), str(k["t2019_nakopl"])])
    return rows


def stamps() -> dict:
    """{круг: {'commit', 'reg', 'first', 'last'}} — datetime без пояса (часы Мака); регистрация и счёт — `REESTR.csv` (kind = reg — первая запись круга; kind = res — первый и последний результат)."""
    r = pd.read_csv(R.HARJ / "CENTR/REESTR.csv", dtype=str)
    out = {}
    for n in KRUGI:
        res, reg = r[(r["krug"] == str(n)) & (r["kind"] == "res")]["time"], r[(r["krug"] == str(n)) & (r["kind"] == "reg")]["time"]
        out[n] = {"commit": datetime.fromisoformat(R.git_first_commit(f"CENTR/K{n}/KARTOCHKA.md")).replace(tzinfo=None), "reg": datetime.fromisoformat(reg.min()),
                  "first": datetime.fromisoformat(res.min()), "last": datetime.fromisoformat(res.max())}
    return out


def time_rows(st: dict) -> list:
    days = {x.date() for v in st.values() for x in v.values()}
    if len(days) != 1:
        raise ValueError(f"записи кругов 12–16 не в один день: {sorted(days)}")
    return [[str(n)] + [st[n][k].strftime("%H:%M:%S") for k in ("commit", "reg", "first", "last")] + ["да" if st[n]["commit"] <= st[n]["reg"] < st[n]["first"] else "нет"] for n in KRUGI]


def hash_rows() -> list:
    rows = []
    for n in KRUGI:
        k = R.jsn(f"CENTR/K{n}/KARTA.json")
        rows.append([str(n), k["card_sha"][:12], k["code_sha"][:12], str(k["par"])])
    return rows


def verdicts() -> list:
    out = []
    for f in PROVERKA:
        t = R.text(f).replace("**", "")
        v = re.search(r"Вердикт:\s*([^—.\n]+)", t).group(1).strip()
        g = re.search(r"[Зз]акрыто (\d+ из \d+)", t)
        out.append([f.split("/")[1].replace("PROVERKA_", "").replace(".md", ""), v, g.group(1) if g else "—"])
    return out


def rule_paras() -> list:
    rule = [x for x in R.section("CENTR/K12/KARTOCHKA.md", "Правило выбора") if re.match(r"\d\. ", x)]
    ref = [x for x in R.section("CENTR/K14/KARTOCHKA.md", "Уточнения правила") if x.startswith("- ")]
    k15, k16 = R.section("CENTR/K15/KARTOCHKA.md", "Правило")[0], R.section("CENTR/K16/KARTOCHKA.md", "Правило")[0]
    return ["Правило выбора, `CENTR/K12/KARTOCHKA.md`, раздел «Правило выбора» (дословно): " + " ".join(rule), "Уточнения, `CENTR/K14/KARTOCHKA.md` (записаны до счёта круга 14): " + " ".join(x[2:] for x in ref),
            "Круг 15, `CENTR/K15/KARTOCHKA.md`, раздел «Правило»: " + k15, "Круг 16, `CENTR/K16/KARTOCHKA.md`, раздел «Правило»: " + k16]


def build() -> str:
    d = F.Doc("ж", "Приложение (ж): порядок отбора", [R.STATUS, "Источники: `docs/plany/harj/CENTR/` (`SCHET.json`, `REESTR.csv`, `K12…K16/KARTA.json`, карточки, `PROVERKA_*.md`), `ITOG2/ITOG.md`; время коммита — `git log --diff-filter=A` (первый коммит карточки). «Просмотр full» — одно число full у клетки; «акт теста 2019» — одно число теста; «нак.» — нарастающим итогом; все записи кругов 12–16 — 06.12.2026, часы Мака.", R.BUILD])
    d.para("В цитатах карточек клетка K14.L6250.J5-6-8-10-12.W62.U125 названа «кандидатом по правилу» — так было в отборе; с 06.12.2026 (блок 11 владельца) она базовая, отбор закончен.")
    for t in rule_paras():
        d.para(t)
    n0, f0 = prior()
    sch = R.jsn("CENTR/SCHET.json")
    last = sch["krugi"][str(max(int(k) for k in sch["krugi"]))]
    d.table("Круги отбора и соседей: клетки и просмотры нарастающим итогом", ["круг", "клеток", "full", "нак.", "т2019", "нак."], circles_rows(),
            f"Кругов {n0 + len(KRUGI)} ({n0} прежних и пять центрирования): просмотров full {last['full_nakopl']} (было {f0}), актов теста 2019 — {last['t2019_nakopl']}, из них без новой информации по хэшам рядов — {last['t2019_bez_novoj_informacii_nakopl']}.")
    st = stamps()
    ok = sum(1 for v in st.values() if v["commit"] <= v["reg"] < v["first"])
    gaps = {n: (v["reg"] - v["commit"]).total_seconds() for n, v in st.items()}
    gmin = min(gaps.values())
    at_min = [n for n, g in gaps.items() if g == gmin]  # зазор называется у всех кругов, где он наименьший
    d.table("Запись до счёта, 06.12.2026: время коммита карточки, регистрации и счёта («верно» — коммит не позже регистрации, регистрация раньше первого счёта)", ["круг", "коммит", "регистр.", "1-й счёт", "последний", "верно"], time_rows(st),
            f"Порядок «карточка → регистрация → счёт» соблюдён в {ok} из {len(KRUGI)} кругов; наименьший зазор между коммитом карточки и регистрацией — {int(gmin)} с ({'круг' if len(at_min) == 1 else 'круги'} {', '.join(str(n) for n in at_min)}).")
    hr = hash_rows()
    codes = {}
    for n, _, c, _ in hr:
        codes.setdefault(c, []).append(int(n))
    d.table("Хэши при регистрации (12 знаков sha256): карточка и код; пар в регистрации", ["круг", "карточка", "код", "пар"], hr,
            "Код при регистрации: " + "; ".join(f"{c} — круги {min(v)}–{max(v)}" for c, v in codes.items()) + ".")
    vd = verdicts()
    d.table("Независимые проверяющие: вердикт и закрытые гейты", ["отчёт", "вердикт", "гейтов"], vd,
            f"Три отчёта проверяющих; вердикт — {', '.join(sorted({v[1] for v in vd}))}.")
    one = next(x for x in R.section("ITOG2/ITOG.md", "9. Оговорки") if x.startswith("1. "))
    d.para("Оговорка об отборе по тем же шести числам (`ITOG2/ITOG.md`, раздел 9, п. 1, дословно): " + one[3:])
    return d.text()
