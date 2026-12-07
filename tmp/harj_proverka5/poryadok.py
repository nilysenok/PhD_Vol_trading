"""П5, G6: порядок таблицы окон — карточка закоммичена до счёта (git и время файлов), порог 250→100 и ожидания записаны в карточке этого коммита,
«сбылось три из пяти» по правилам OKNO2/GATES.md, SCHET_OKNO.json. Запуск из корня копии: python3 tmp/harj_proverka5/poryadok.py"""
import datetime
import glob
import hashlib
import json
import os
import subprocess

import pandas as pd

D2 = "docs/plany/harj/OKNO2"
SER = "data/regen/gl3v/HARJ/OKNO2"
CARD = f"{D2}/KARTOCHKA.md"
bad = []


def git(*a):
    return subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout.strip()


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def mt(path):
    return datetime.datetime.fromtimestamp(os.path.getmtime(path))


def iso(x):
    return datetime.datetime.fromisoformat(x).replace(tzinfo=None)


def need(ok, what):
    print(("  ок   " if ok else "  НЕТ  ") + what)
    if not ok:
        bad.append(what)


# 1. git: первый коммит карточки и выходов
first = git("log", "--diff-filter=A", "--format=%h %cI", "--", CARD).split("\n")[-1].split(" ")
t_card = iso(first[1])
need(first[0] == "5b59f11b5", f"первый коммит карточки — {first[0]} ({t_card:%d.%m.%Y %H:%M:%S})")
need(git("log", "--format=%h", "--", CARD).split("\n") == ["5b59f11b5"], "карточка после первого коммита не менялась (один коммит в истории файла)")
need(git("status", "--short", "--", CARD) == "" and subprocess.run(["git", "diff", "--quiet", "5b59f11b5", "--", CARD]).returncode == 0, "файл карточки на диске равен версии коммита 5b59f11b5")
in_card_commit = git("show", "--name-only", "--format=", "5b59f11b5").split("\n")
need(not [x for x in in_card_commit if "OKNO2/" in x and not x.endswith("KARTOCHKA.md")] and not [x for x in in_card_commit if "harj_okno2" in x], "в коммите карточки нет ни выходов OKNO2, ни кода harj_okno2")
paths = [x for x in git("ls-files", D2, "models_v2/gl3v/harj_okno2").split("\n") if not x.endswith("KARTOCHKA.md")]
t_out = min(iso(git("log", "--diff-filter=A", "--format=%cI", "--", x).split("\n")[-1]) for x in paths)
need(t_out > t_card, f"первый коммит выходов и кода окон ({len(paths)} файлов) — {t_out:%H:%M:%S}, позже коммита карточки")
# 2. время файлов
ser = sorted(glob.glob(f"{SER}/*"))
t_ser = min(mt(x) for x in ser)
t_csv = min(mt(x) for x in glob.glob(f"{D2}/OKNO2*"))
t_code = min(mt(x) for x in glob.glob("models_v2/gl3v/harj_okno2/o2_*.py"))
print(f"  время: файл карточки {mt(CARD):%H:%M:%S}; коммит карточки {t_card:%H:%M:%S}; гейты автора {mt(f'{D2}/GATES.md'):%H:%M:%S}; самый ранний файл кода {t_code:%H:%M:%S}; ряды с {t_ser:%H:%M:%S}; таблицы {t_csv:%H:%M:%S}")
need(mt(CARD) < t_card < t_ser <= t_csv, "файл карточки < коммит карточки < ряды <= таблицы (время изменения файлов; показывает последнюю пересборку, не первый запуск)")
need(t_card < t_code, "все файлы кода окон изменены позже коммита карточки (кода не было, когда карточка коммитилась)")
# 3. содержание карточки в коммите
card = git("show", f"5b59f11b5:{CARD}")
need("порог допуска по числу пар снижается с 250 до 100" in card and "Отступление, записанное до счёта" in card, "в карточке коммита: порог пар 250 → 100, раздел «Отступление, записанное до счёта»")
need(all(f"\n{i}. " in card.split("## Ожидания до счёта")[1] for i in range(1, 6)), "в карточке коммита пять ожиданий")
need("версию по результату таблицы окон не менять" in card, "в карточке: версия по таблице не меняется")
# 4. «сбылось три из пяти» — правила OKNO2/GATES.md, числа csv (три окна из них пересчитаны главным скриптом и равны csv)
m = pd.read_csv(f"{D2}/OKNO2_M17.csv", comment="#").set_index(["okno", "h", "period"])
t = pd.read_csv(f"{D2}/OKNO2_T2019.csv", comment="#").set_index(["okno", "h"])
dm = pd.read_csv(f"{D2}/OKNO2_DM.csv", comment="#").set_index(["okno", "h", "period", "variant"])
ras = pd.read_csv(f"{D2}/OKNO2_RAS.csv", comment="#")
SH, HH = ("O2.W12", "O2.W18", "O2.W24"), (1, 5, 22)
o = {(w, h): float(m.loc[(w, h, "A"), "otkl_ot_bazy_pct"]) for w in SH + ("O2.RAS",) for h in HH}
out1 = [(w, h, round(o[(w, h)], 1)) for w in SH for h in HH if not 10 <= o[(w, h)] <= 40]
sig5 = all(dm.loc[(w, 5, "A", v), "p2"] < 0.05 and dm.loc[(w, 5, "A", v), "mean_d"] < 0 for w in SH for v in ("карточка", "проект"))
e1 = not out1 and sig5
out2 = [(w, h, round(float(t.loc[(w, h), "otkl_ot_bazy_pct"]), 1)) for w in SH for h in HH if not -9 <= t.loc[(w, h), "otkl_ot_bazy_pct"] <= -2]
e2 = not out2
verd = {h: tuple(bool(dm.loc[("O2.RAS", h, "A", v), "p2"] < 0.05) for v in ("карточка", "проект")) for h in HH}
e3 = all(-8 <= o[("O2.RAS", h)] <= -3 for h in (5, 22)) and any(verd[h][0] != verd[h][1] for h in (5, 22))
eq_years = [y for y in range(2017, 2026) if ras[ras["god"] == y]["ryady_ravny"].all()]
e4 = eq_years == [2017, 2018, 2019, 2020]
ratio = {h: float(m.loc[("O2.W12", h, "A"), "dolya_zamen_pct"] / m.loc[("O2.W62", h, "A"), "dolya_zamen_pct"]) for h in HH}
e5 = all(r >= 2 for r in ratio.values())
print(f"  О1 {'сбылось' if e1 else 'нет'}: вне 10–40 % — {out1}; на h5 значимо хуже в обоих вариантах — {sig5}")
print(f"  О2 {'сбылось' if e2 else 'нет'}: вне −9…−2 % — {out2}")
print(f"  О3 {'сбылось' if e3 else 'нет'}: расширяющееся к базовой {[round(o[('O2.RAS', h)], 2) for h in HH]} %; значимо (карточка, проект) по h: {verd}")
print(f"  О4 {'сбылось' if e4 else 'нет'}: годы совпадения {eq_years}; первый год различия 2021 (карточка ждала 2022, допускала 2021)")
print(f"  О5 {'сбылось' if e5 else 'нет'}: доля замен окна 1 год к базовой, раз: { {h: round(r, 1) for h, r in ratio.items()} }")
n_ok = sum([e1, e2, e3, e4, e5])
txt = open(f"{D2}/OKNO2.md", encoding="utf-8").read()
need(n_ok == 3 and "ожиданий карточки сбылось 3 из 5" in txt and [e1, e2, e3, e4, e5] == [False, False, True, True, True], f"сбылось {n_ok} из 5 (О3, О4, О5); в OKNO2.md — «сбылось 3 из 5»")
# 5. SCHET_OKNO.json
sc = json.load(open(f"{D2}/SCHET_OKNO.json", encoding="utf-8"))
need((sc["окон"], sc["горизонтов"], sc["просмотров_full"], sc["просмотров_тест2019"], sc["якорь_2026_прогонов"], sc["порог_пар"]) == (7, 3, 21, 21, 21, 100), "SCHET_OKNO.json: 7 окон × 3 горизонта = 21 full, 21 тест 2019, 21 якорь 2026; порог 100")
need((sc["из_них_повтор_базовой_K14"], sc["новых_просмотров_full"], sc["новых_просмотров_тест2019"]) == (3, 18, 18), "SCHET_OKNO.json: повтор базовой 3, новых 18 / 18")
uniq_t = len({sc["ряды_sha256"][f"{w}.T2019_h{h}.parquet"] for w in ("O2.W12", "O2.W18", "O2.W24", "O2.W36", "O2.W48", "O2.W62", "O2.RAS") for h in HH})
print(f"  справочно: разных рядов теста 2019 по sha — {uniq_t} из 21 (окна 4 года, 62 мес. и расширяющееся на тесте 2019 — один ряд); новых относительно базовой — {uniq_t - 3}, в json «новых_просмотров_тест2019» = {sc['новых_просмотров_тест2019']}")
files = {os.path.basename(x): sha(x) for x in ser}
need(files == sc["ряды_sha256"], f"sha256 рядов на диске равны SCHET_OKNO.json ({len(files)} файлов)")
hh = hashlib.sha256()
for p in sorted(glob.glob("models_v2/gl3v/harj_okno2/o2_*.py")):
    hh.update(os.path.basename(p).encode() + b":" + open(p, "rb").read())
need(hh.hexdigest() == sc["код_sha256"], "sha256 кода окон равен записанному в SCHET_OKNO.json")
cs = json.load(open("docs/plany/harj/CENTR/SCHET.json", encoding="utf-8"))
need(sha("docs/plany/harj/CENTR/SCHET.json") == sc["centr_schet_sha256_на_момент_счёта"] and (cs["itogo"]["full"], cs["itogo"]["t2019"]) == (4650, 4527), "CENTR/SCHET.json: sha прежний, счётчики отбора 4650 / 4527")
reg = pd.read_csv("docs/plany/harj/CENTR/REESTR.csv", dtype=str)
need(not reg["id"].str.contains("O2").any(), "в реестре отбора клеток O2.* нет")
print("G6 OK" if not bad else f"G6 НЕ OK: {bad}")
raise SystemExit(1 if bad else 0)
