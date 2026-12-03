"""Сверка чисел документа VOSSTANOVLENIE.md с первичными файлами. Только чтение (отчётные таблицы FIX/COVERAGE, служебные json метаданных LightGBM h5, params_h5.json).
Ряды прогнозов (parquet) не открываются. Выход: строки «ЧИСЛО | значение | источник»; код возврата 1, если любая проверка не прошла.
Запуск: python3 -I docs/plany/lg5_tochnaya/scripts/check_numbers.py"""
import csv, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
T3 = ROOT / "data/regen/gl3v/T3"
bad = []


def chk(name, got, want, src):
    ok = got == want
    print(f"{'OK ' if ok else 'ОШИБКА'} | {name} | {got!r}" + ("" if ok else f" (ожидалось {want!r})") + f" | {src}")
    if not ok:
        bad.append(name)


fix = json.load(open(ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json"))
ver = {v["series_id"]: v for v in fix["versions"]}
exact = [v["series_id"] for v in fix["versions"] if v["role"] == "exact" and v["model"] == "LightGBM"]
chk("роль exact (LightGBM)", exact, ["T3S2.R2"], "FIX/FIX_h5.json")
chk("М17 full КЛ1 R2", round(ver["T3S2.R2"]["m17_full_cal"], 4), 0.6357, "FIX/FIX_h5.json versions[T3S2.R2].m17_full_cal")
chk("R2 КЛ", ver["T3S2.R2"]["kl"], "KL1", "FIX/FIX_h5.json")
chk("R2 число входов", ver["T3S2.R2"]["n_inputs"], 23.0, "FIX/FIX_h5.json")

with open(ROOT / "docs/otchety/gl3v/COVERAGE/TSELI_12.csv", newline="") as f:
    r = [x for x in csv.reader(f) if x[0] == "LightGBM" and x[1] == "h=5"][0]
chk("цель LightGBM h5", r[2], "0,8000", "COVERAGE/TSELI_12.csv")
chk("точная М17 full", r[3], "0,6357", "COVERAGE/TSELI_12.csv")
chk("простая М17 full", r[4], "0,6257", "COVERAGE/TSELI_12.csv")

chk("sha params_h5.json", hashlib.sha256((ROOT / "moex_volatility/models/lightgbm/params_h5.json").read_bytes()).hexdigest()[:8], "7247b4f0", "moex_volatility/models/lightgbm/params_h5.json (в документе: 7247b4f0…72ab)")
card = ROOT / "docs/otchety/gl3v/T3/S2/S2_CARD.md"
chk("sha карточки S2 (с именем файла)", hashlib.sha256(card.name.encode() + card.read_bytes()).hexdigest()[:8], "1ff0a23f", "T3/S2/S2_CARD.md; REESTR.csv:2714")

# деревья по зёрнам: dev и full (метаданные рядов T3S2.R2)
for s in (42, 43, 44):
    dev = [(x["year"], x["n_trees"]) for x in json.load(open(T3 / f"T3S2.R2.h5.s{s}.json"))["steps"]]
    full = [(x["year"], x["n_trees"]) for x in json.load(open(T3 / f"T3S2.R2.full.h5.s{s}.json"))["steps"]]
    print(f"деревья зерно {s}: dev {dev}; full {full}")
want42 = [230, 230, 330, 330, 276], [276, 131, 131, 332]
got42 = ([x["n_trees"] for x in json.load(open(T3 / "T3S2.R2.h5.s42.json"))["steps"]], [x["n_trees"] for x in json.load(open(T3 / "T3S2.R2.full.h5.s42.json"))["steps"]])
chk("деревья зерно 42 (dev, full)", got42, want42, "T3S2.R2*.h5.s42.json")

# HP по годам: значения лежат в метаданных базы US.L4 (spec.hp_by_year), общие HP R2 = запись 2022
L4 = [json.load(open(ROOT / f"data/regen/gl3v/U/Us.L4.h5.s{s}.json")) for s in (42, 43, 44)]
chk("spec трёх зёрен US.L4 одинаков", L4[0]["spec"] == L4[1]["spec"] == L4[2]["spec"], True, "U/Us.L4.h5.s{42,43,44}.json")
hy = L4[0]["spec"]["hp_by_year"]
print("US.L4 hp_by_year: годы", sorted(hy), "; различаются по годам:", len({json.dumps(v, sort_keys=True) for v in hy.values()}) > 1)
chk("HP шага 2022 (lr, leaves, mcs)", (hy["2022"]["learning_rate"], hy["2022"]["num_leaves"], hy["2022"]["min_child_samples"]), (0.02769771973560242, 8, 43), "U/Us.L4.h5.s42.json spec.hp_by_year[2022]")
chk("в FIX hp_by_year", ver["T3S2.R2"]["hp"]["hp_by_year"], None, "FIX/FIX_h5.json: поле пусто, хотя значения есть выше")
# запасная ветка t3/eng.py:103–104 (fit короче 378 дат → ES-блок один год): вывод по арифметике n_fit, прямой подсчёт дат требует чтения данных (не делался)
st = json.load(open(T3 / "T3S2.R2.h5.s42.json"))["steps"]
nfit = {x["model_year"]: x["n_fit"] for x in st}
ntest = {x["year"]: x["n_test"] for x in st}
print("n_fit по моделям", nfit, "; n_test по годам", ntest)
per_year = (nfit[2021] - nfit[2019]) / 2  # строк пар за год по приращению fit 2019→2021 (годы 2017–2018 по t⁺)
fit_k2_2017 = nfit[2017] - per_year  # n_fit(2017) при k = 1 включает t⁺ 2015; при k = 2 было бы без него (оценка, панель ≈ постоянна)
print(f"оценка: при k=2 для 2017 строк обучения ≈ {fit_k2_2017:.0f} ≈ {fit_k2_2017 / per_year * 252:.0f} дат < 378 → ветка k=1 (ES-блок только 2016); для 2019: {nfit[2019]} строк ≈ {nfit[2019] / per_year * 252:.0f} дат ≥ 378 → k=2")
chk("приращение fit 2017→2019 ≈ строк одного года (n_test 2017)", nfit[2019] - nfit[2017], ntest[2017], "T3S2.R2.h5.s42.json steps")
sys.exit(1 if bad else 0)
