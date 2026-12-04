"""Дополнение 04.12 (круг 2), после счёта: факты об исходном ряде и об отборе, каждый — с источником «путь:строка» и флагом проверки; sha256 входов.
Номера строк не вписаны: их находит регулярное выражение при сборке (`spec_orig.find_line`); факт «проверен» (да), только если все шаблоны найдены, а шаблоны отсутствия — нет.
Числа в тексте фактов берутся из источника (документ, таблица C1_DEV.md), не из этого файла."""
from __future__ import annotations

import hashlib
import re

import pandas as pd

from models_v2.gl3v.common.data import ROOT
from . import spec_orig as O, spec_series as SS

PREP = O.M / "results/final/code/00_prepare_data.py"
LEST = ROOT / "docs/plany/lestnicy/XG5/LESTNICA.md"
UPRC = ROOT / "docs/otchety/gl3v/UPR8/UPR8_CARD.md"
CHAST = ROOT / "docs/plany/chasti/XGB/CHAST.md"
PRAV = ROOT / "docs/plany/xgb/PRAVILA.md"
PLAN9 = ROOT / "docs/plany/2026-12-03_plan_9_konfiguracij.md"
NEUTRAL = "QLIKE исходного ряда получен с этими особенностями; сравнение «исходная против текущей» на full их не устраняет."


def where(parts: list) -> tuple:
    """parts = [(путь, [шаблон, …]), …] -> («путь:строка, строка; путь:…», все ли шаблоны найдены)."""
    out, ok = [], True
    for path, rxs in parts:
        ns = [O.find_line(path, rx) for rx in rxs]
        ok &= all(n is not None for n in ns)
        out.append(f"{O.REL(path)}:" + (", ".join(str(n) for n in dict.fromkeys(n for n in ns if n)) or "не найдено"))
    return "; ".join(out), ok


def absent(path, rxs: list) -> bool:
    """Ни один из шаблонов не встречается в файле."""
    text = path.read_text(encoding="utf-8")
    return not any(re.search(rx, text) for rx in rxs)


def c1_row(prefix: str) -> list:
    """Строка таблицы D1_dev из `C1_DEV.md` (h1, h5, h22) по началу метки ступени."""
    for s in O.lines(O.X0DOC):
        if s.startswith(f"| {prefix}"):
            return [float(x.strip().replace(",", ".")) for x in s.strip("|").split("|")[1:4]]
    raise ValueError(f"нет строки {prefix} в {O.X0DOC}")


def pct_list(num: str, den: str) -> str:
    """Изменение D1_dev, % = 100·(ступень / база − 1) по h1, h5, h22; положительное — хуже."""
    return " / ".join(f"{100.0 * (a / b - 1.0):+.1f}".replace(".", ",") for a, b in zip(c1_row(num), c1_row(den))) + " %"


def utechki() -> pd.DataFrame:
    """Особенности исходного ряда, установленные проектом (дополнение 04.12, круг 2): факт, источник, проверка, направление влияния на исходный ряд."""
    m = re.search(r"утечки в (\d+) из (\d+) внешних признаков", O.lines(O.M0DOC)[0])
    n_leak = f"в {m.group(1)} из {m.group(2)} внешних признаков" if m else "число не найдено"
    wf, tr, pr = O.WFC, O.TRAIN, PREP
    rows = [
        ("U1", f"Внешние признаки с заглядыванием вперёд: по документу проекта утечка {n_leak} (закрытие США дня t, месячная макро с меткой начала периода, вечерняя сессия si_fut, CNYRUB_TOM, RVI).",
         where([(O.M0DOC, [r"утечки в \d+ из \d+ внешних", r"^\| 8 отраслевых индексов", r"^\| 10 рядов Yahoo", r"^\| cpi_ru, cpi_us, unemp_us \| 0 от метки", r"^\| si_fut \| 0 \(закрытие 23:50\)"])]), True,
         "возможное улучшение измеренного качества исходного ряда (во входах информация после момента прогноза); на full не измерялось"),
        ("U2", "Печатный ряд построен на этой матрице: прогон читает `data/prepared/{train,val,test}.parquet` и собирает `all_data` из них и walk-forward файлов.",
         where([(wf, [r"read_parquet\('data/prepared/train.parquet'\)", r"read_parquet\('data/prepared/val.parquet'\)", r"read_parquet\('data/prepared/test.parquet'\)", r"all_data = pd\.concat\(\[train, val, test\]"])]), True,
         "те же входы с заглядыванием, что в U1; ряд — копия выхода прогона (проверка C07)"),
        ("U3", "Ранняя остановка по блоку «последний год обучающей части» (год Y−1), 50 раундов; перекрытие целей блока с тестовым годом Y (последние h строк года Y−1) не очищается: в блоке нет отбора по t⁺.",
         where([(wf, [r"val_year = train_years_avail\[-1\]", r"val_inner = train_full\[val_mask_inner\]", r"params\['early_stopping_rounds'\] = 50"])]),
         absent(wf, [r"\bpurge\b", r"\bembargo\b", r"\bt_plus\b", r"\btp\d+\b"]),
         f"возможное улучшение измеренного качества исходного ряда; величина мала по построению (число деревьев); на dev шаг очистки X2a поверх X1a: D1_dev {pct_list('X2a', 'X1a')} (положительное — хуже)"),
        ("U4", "Гиперпараметры подобраны по 2018 году: обучение ≤ 31.12.2017, проверка — 2018, критерий QLIKE на проверке (Optuna).",
         where([(pr, [r"train_mask = df\['date'\] <= '2017-12-31'", r"val_mask = \(df\['date'\] >= '2018-01-01'"]), (tr, [r"best_params, best_val_qlike = optimize_xgboost\(", r"^if __name__ == '__main__':", r"^    train = pd\.read_parquet\('data/prepared/train\.parquet'\)", r"^    val = pd\.read_parquet\('data/prepared/val\.parquet'\)"])]), True,
         "подбор по периоду, входящему в окно оценки 2017–2025 (2017–2018): внутривыборочное улучшение на этих годах; величина не измерялась"),
        ("U5", "Пропуски заполнены медианой по датам ≤ 31.12.2017 (в том числе по тестовому году шага 2017), одной на все шаги walk-forward.",
         where([(pr, [r"train_mask = df\['date'\] <= '2017-12-31'", r"train_medians = \{\}", r"split_df\[col\] = split_df\[col\]\.fillna\(train_medians\[col\]\)"])]), True,
         "для шага 2017 медиана использует данные самого тестового года; влияние малое по построению, не измерялось"),
        ("U6", f"При устранении заглядывания (шаг X1a: внешние признаки as-of, родные NaN) против X0b на dev (D1_dev, 3 зерна): {pct_list('X1a', 'X0b')} (положительное — хуже), по h1 / h5 / h22; на full не измерялось.",
         where([(O.X0DOC, [r"^\| X0b", r"^\| X1a", r"^\| X1d", r"^\| X2a"])]), True,
         "на dev качество при устранении заглядывания ухудшилось: измеренное качество исходного ряда выше, чем без заглядывания; шаг X1a меняет внешние признаки и обработку NaN вместе"),
    ]
    return pd.DataFrame([{"id": i, "fact": f, "source": s[0], "verified": "да" if s[1] and ok else "нет", "direction": d} for i, f, s, ok, d in rows])


def otbor() -> pd.DataFrame:
    """Отбор и окна: факты с путями (текущие версии отбирались по dev, ворота — на full; гиперпараметры исходной — по 2018)."""
    rows = [
        ("O1", "h5: ворота цели текущей версии (лестница XG5) — М17 full ≤ 0,97 × цель; ворота стоят один раз на full.", [(LEST, [r"Ворота цели", r"Ворота и устойчивость — разные окна"])]),
        ("O2", "h1, h22 (UPR8): выбор — только dev (t⁺ ≤ 31.12.2021); full и 2022–2025 — просмотр принятых.", [(UPRC, [r"Выбор — только dev"])]),
        ("O3", "Правило проекта (Ж-341): простая версия — минимальная сложность, при которой цель на full проходит с буфером; full — только ворота цели.", [(CHAST, [r"Full — только ворота"]), (PLAN9, [r"full — 2017–2025, только ворота цели"])]),
        ("O4", "Окна: dev (t⁺ ≤ 31.12.2021) входит в окно full (даты прогноза 2017–2025); 2022–2025 — часть full.", [(PRAV, [r"\*\*full \(основное\)\*\*", r"\*\*dev\*\* — t⁺"])]),
        ("O5", "Гиперпараметры исходной спецификации подбирались по 2018 году (см. U4).", [(PREP, [r"train_mask = df\['date'\] <= '2017-12-31'"]), (O.TRAIN, [r"best_params, best_val_qlike = optimize_xgboost\("])]),
    ]
    out = []
    for i, f, parts in rows:
        s, ok = where(parts)
        out.append({"id": i, "fact": f, "source": s, "verified": "да" if ok else "нет"})
    return pd.DataFrame(out)


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def inputs() -> list:
    """Входы листа (группа, путь): файл целей, манифесты FIX, STUPENI, печатные ряды, params, источники фактов."""
    P = O.M / "models/xgboost"
    out = [("цели", O.ROOT / "docs/plany/Целевые_значения_глава3.md"), ("STUPENI", ROOT / "docs/plany/lestnicy/XG5/rezultat/STUPENI.csv")]
    out += [("манифест FIX", SS.S.FIX / f"FIX_h{h}.json") for h in SS.HS]
    out += [("печатный ряд", SS.ms.WF / f"{m}_h{h}_annual.parquet") for m in ("xgboost", "har") for h in SS.HS]
    out += [("печатный ряд (тест 2019)", SS.ms.T19 / f"xgboost_h{h}.parquet") for h in SS.HS]
    out += [("params", P / f"params_h{h}.json") for h in SS.HS] + [("best_params", P / f"h{h}/best_params.json") for h in SS.HS]
    out += [("источник факта", p) for p in (O.WFC, O.TRAIN, PREP, O.M0DOC, O.X0DOC, LEST, UPRC, CHAST, PRAV, PLAN9)]
    return out


def vhody() -> pd.DataFrame:
    """Таблица входов: группа, путь, sha256."""
    return pd.DataFrame([{"group": g, "path": O.REL(p), "sha256": sha_file(p)} for g, p in inputs()])


def sha_diff(disk: pd.DataFrame, live: pd.DataFrame) -> list:
    """Какие входы изменились: сообщения «вход изменился: путь (было …, стало …)»; лишние и пропавшие входы — отдельными сообщениями."""
    a, b = disk.set_index("path")["sha256"], live.set_index("path")["sha256"]
    out = [f"вход изменился: {p} (было {a[p][:12]}, стало {b[p][:12]})" for p in a.index if p in b.index and a[p] != b[p]]
    return out + [f"вход пропал: {p}" for p in a.index if p not in b.index] + [f"вход не записан в VHODY_SHA.csv: {p}" for p in b.index if p not in a.index]
