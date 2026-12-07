"""П5, G9: P_zh_otbor.md против CENTR/SCHET.json, REESTR.csv, KARTA.json и карточек по git (число кругов и просмотров, правило выбора дословно, запись до счёта).
Запуск из корня копии: python3 tmp/harj_proverka5/otbor.py"""
import datetime
import hashlib
import json
import re
import subprocess
import sys

import pandas as pd

sys.path.insert(0, "tmp/harj_proverka5")
import sverka_tablic as S  # noqa: E402

C = "docs/plany/harj/CENTR"
PZH = "docs/plany/harj/PRILOZHENIE/P_zh_otbor.md"
bad = []


def git(*a):
    return subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout.strip()


def iso(x):
    return datetime.datetime.fromisoformat(x).replace(tzinfo=None)


def need(ok, what):
    print(("  ок   " if ok else "  НЕТ  ") + what)
    if not ok:
        bad.append(what)


def norm(x):
    return re.sub(r"\s+", " ", re.sub(r"(?m)^\s*[-*]\s+", "", x)).strip()


tabs = S.tables(PZH)
sch = json.load(open(f"{C}/SCHET.json", encoding="utf-8"))
reg = pd.read_csv(f"{C}/REESTR.csv", dtype=str)
txt = open(PZH, encoding="utf-8").read()
KR = ("12", "13", "14", "15", "16")

# П.ж.1
rows = [r for _, r in tabs[0]["rows"]]
need(rows[0] == ["1–11", "—", str(sch["nachalo"]["full"]), str(sch["nachalo"]["full"]), str(sch["nachalo"]["t2019"]), str(sch["nachalo"]["t2019"])], f"П.ж.1 круги 1–11: {rows[0][2:]} = SCHET.json nachalo")
kl_sum = 0
for r, k in zip(rows[1:], KR):
    s, karta = sch["krugi"][k], json.load(open(f"{C}/K{k}/KARTA.json", encoding="utf-8"))
    g = reg[reg["krug"] == k]
    n_cells = g[(g["kind"] == "reg") & ~g["id"].str.endswith(".T2019")]["id"].nunique()  # пара теста 2019 несёт id с окончанием .T2019
    n_full, n_test = int(((g["kind"] == "res") & (g["scope"] == "full")).sum()), int(((g["kind"] == "res") & (g["scope"] == "test2019")).sum())
    kl_sum += n_cells if k in ("12", "13", "14") else 0
    need(r[1:] == [str(n_cells), str(n_full), str(s["full_nakopl"]), str(n_test), str(s["t2019_nakopl"])] and (karta["kletok"], s["full_v_kruge"], s["t2019_v_kruge"]) == (n_cells, n_full, n_test),
         f"П.ж.1 круг {k}: клеток {n_cells}, full {n_full} (нак. {s['full_nakopl']}), тест 2019 {n_test} (нак. {s['t2019_nakopl']}) — реестр = SCHET.json = KARTA.json = таблица")
it = sch["itogo"]
need((it["full"], it["t2019"], it["t2019_bez_novoj_informacii"]) == (4650, 4527, 2916) and "просмотров full 4650 (было 330), актов теста 2019 — 4527, из них без новой информации по хэшам рядов — 2916" in txt, "вывод П.ж.1: 4650 / 4527 / 2916 = SCHET.json")
need(330 + sum(sch["krugi"][k]["full_v_kruge"] for k in sch["krugi"]) == 4650 and 207 + sum(sch["krugi"][k]["t2019_v_kruge"] for k in sch["krugi"]) == 4527, "сумма по кругам: 330 + 4320 = 4650; 207 + 4320 = 4527")
need(kl_sum == 1415 and "1415 клеток кругов отбора 12–14" in txt, f"клеток кругов отбора 12–14: {kl_sum}")
no_new = int(((reg["kind"] == "res") & (reg["scope"] == "test2019") & (reg["new_info"] == "0")).sum())
need(no_new == 2916, f"строк теста 2019 в реестре с new_info = 0: {no_new}")
need("Кругов 16 (11 прежних и пять центрирования)" in txt and len(rows) == 6, "вывод П.ж.1: кругов 16 (11 прежних и пять)")

# П.ж.2 и П.ж.3
r2, r3 = [r for _, r in tabs[1]["rows"]], [r for _, r in tabs[2]["rows"]]
gaps = {}
for a, b, k in zip(r2, r3, KR):
    card = f"{C}/K{k}/KARTOCHKA.md"
    h, tc = git("log", "--diff-filter=A", "--format=%h %cI", "--", card).split("\n")[-1].split(" ")
    tc = iso(tc)
    g = reg[reg["krug"] == k]
    t_reg = iso(g[g["kind"] == "reg"]["time"].min())
    res = g[g["kind"] == "res"]["time"]
    t0, t1 = iso(res.min()), iso(res.max())
    gaps[k] = (t_reg - tc).total_seconds()
    need(a == [k, f"{tc:%H:%M:%S}", f"{t_reg:%H:%M:%S}", f"{t0:%H:%M:%S}", f"{t1:%H:%M:%S}", "да"] and tc <= t_reg < t0 and tc.date() == datetime.date(2026, 12, 6),
         f"П.ж.2 круг {k}: коммит {h} {tc:%H:%M:%S} ≤ регистрация {t_reg:%H:%M:%S} < первый счёт {t0:%H:%M:%S}; последний {t1:%H:%M:%S}")
    # «sha карточки» движка (ct_spec.card_sha) — sha256 трёх файлов круга: KLETKI.csv, KARTOCHKA.md, SETKA.json; беру версии HEAD и проверяю, что последний коммит каждого не позже регистрации
    hh, last = hashlib.sha256(), []
    for name in ("KLETKI.csv", "KARTOCHKA.md", "SETKA.json"):
        hh.update(name.encode() + b":" + subprocess.run(["git", "show", f"HEAD:{C}/K{k}/{name}"], check=True, capture_output=True).stdout)
        last.append(iso(git("log", "-1", "--format=%cI", "--", f"{C}/K{k}/{name}")))
    sha_git = hh.hexdigest()
    need(max(last) <= t_reg, f"круг {k}: последний коммит карточки, сетки и клеток ({max(last):%H:%M:%S}) не позже регистрации ({t_reg:%H:%M:%S})")
    cs, code = set(g[g["kind"] == "reg"]["card_sha"]), set(g[g["kind"] == "reg"]["code_sha"])
    need(cs == {sha_git} and len(code) == 1 and b == [k, sha_git[:12], next(iter(code))[:12], str(int((g["kind"] == "reg").sum()))],
         f"П.ж.3 круг {k}: sha при регистрации = sha трёх файлов круга в git ({sha_git[:12]}); код {next(iter(code))[:12]}; пар {int((g['kind'] == 'reg').sum())}")
    need(set(g[g["kind"] == "res"]["card_sha"].dropna()) <= {sha_git}, f"круг {k}: все строки счёта несут sha той же карточки")
mn = min(gaps.values())
tie = [k for k, v in gaps.items() if v == mn]
need("наименьший зазор между коммитом карточки и регистрацией — 1 с (круг 14)" in txt and mn == 1.0 and "14" in tie, f"вывод П.ж.2 «наименьший зазор — 1 с (круг 14)»: наименьший зазор {mn:.0f} с; зазоры, с: {gaps}")
print(f"  ЗАМЕЧАНИЕ: зазор 1 с — у кругов {tie}; в выводе П.ж.2 назван один круг 14")
need("соблюдён в 5 из 5 кругов" in txt, "вывод П.ж.2: 5 из 5")
codes = {k: b[2] for b, k in zip(r3, KR)}
need("Код при регистрации: 6b2d0cfd33a1 — круги 12–13; 19569df8bd20 — круги 14–16." in txt and codes == {"12": "6b2d0cfd33a1", "13": "6b2d0cfd33a1", "14": "19569df8bd20", "15": "19569df8bd20", "16": "19569df8bd20"}, "вывод П.ж.3: код по кругам")

# правило выбора — дословно в карточке круга 12 версии первого коммита
h12 = git("log", "--diff-filter=A", "--format=%h", "--", f"{C}/K12/KARTOCHKA.md").split("\n")[-1]
card12 = norm(git("show", f"{h12}:{C}/K12/KARTOCHKA.md"))
quote = norm(next(x for x in txt.split("\n") if x.startswith("Правило выбора,")).split("(дословно): ", 1)[1])
items = re.split(r" (?=\d\. )", quote)
miss = [x[:50] for x in items if norm(x) not in card12 and norm(re.sub(r"^\d\. ", "", x)) not in card12]
need(len(items) == 7 and not miss, f"правило выбора ({len(items)} пунктов, {len(quote)} знаков) дословно есть в K12/KARTOCHKA.md первого коммита {h12}; не найдено: {miss}")
d12 = [x for x in git("diff", h12, "HEAD", "--", f"{C}/K12/KARTOCHKA.md").split("\n") if re.match(r"^[+-][^+-]", x)]
need(len(d12) == 2 and all("Записано 06.12.2026" in x for x in d12), f"карточка круга 12 после первого коммита менялась только строкой времени записи («16:50» → «16:36 (по date)», коммит bd4805238 16:36:43, до регистрации); изменённых строк {len(d12)}")
for k, key in (("14", "Уточнения,"), ("15", "Круг 15,"), ("16", "Круг 16,")):
    hk = git("log", "--diff-filter=A", "--format=%h", "--", f"{C}/K{k}/KARTOCHKA.md").split("\n")[-1]
    ck = norm(git("show", f"{hk}:{C}/K{k}/KARTOCHKA.md"))
    q = norm(next(x for x in txt.split("\n") if x.startswith(key)).split(": ", 1)[1])
    parts = [p for p in re.split(r"(?<=[.;]) ", q) if len(p) > 25]
    lost = [p[:50] for p in parts if p not in ck]
    need(not lost, f"цитата круга {k}: {len(parts)} фраз, все есть в карточке первого коммита {hk}; не найдено: {lost}")
    need(subprocess.run(["git", "diff", "--quiet", hk, "HEAD", "--", f"{C}/K{k}/KARTOCHKA.md"]).returncode == 0, f"карточка круга {k} после первого коммита не менялась")
need(subprocess.run(["git", "diff", "--quiet", git("log", "--diff-filter=A", "--format=%h", "--", f"{C}/K13/KARTOCHKA.md").split("\n")[-1], "HEAD", "--", f"{C}/K13/KARTOCHKA.md"]).returncode == 0, "карточка круга 13 после первого коммита не менялась")

# П.ж.4
for _, r in tabs[3]["rows"]:
    t = open(f"{C}/PROVERKA_{r[0]}.md", encoding="utf-8").read()
    v = re.search(r"Вердикт: ([^.—*]+)", t).group(1).strip()
    mg = re.search(r"закрыто (\d+) из (\d+)", t, re.I)
    need(r[1] == v and (r[2] == "—" or (mg and r[2] == f"{mg.group(1)} из {mg.group(2)}")), f"П.ж.4 {r[0]}: вердикт «{v}», гейтов в отчёте: {mg.group(0) if mg else 'не найдено'}; в таблице «{r[2]}»")
ito = open("docs/plany/harj/ITOG2/ITOG.md", encoding="utf-8").read()
need(norm(txt.split("дословно): ")[-1].strip()) in norm(ito), "оговорка об отборе по тем же шести числам дословно есть в ITOG2/ITOG.md")
print("G9 OK" if not bad else f"G9 НЕ OK ({len(bad)}):")
for x in bad:
    print("   ", x)
raise SystemExit(1 if bad else 0)
