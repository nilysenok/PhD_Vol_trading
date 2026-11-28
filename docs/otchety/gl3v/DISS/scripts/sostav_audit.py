"""Р4-SOS: состав 17 бумаг по источникам. Только чтение; из parquet/csv берётся ТОЛЬКО столбец тикера.
Запуск из корня репозитория: python3 docs/otchety/gl3v/DISS/scripts/sostav_audit.py
Выход: docs/otchety/gl3v/DATA/SOSTAV_17.csv (источник x тикер), SOSTAV_SRC.csv (источник: путь, найдено, число)."""
import csv
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docx_dump  # noqa: E402

ROOT = Path(".").resolve()
OUT = ROOT / "docs/otchety/gl3v/DATA"
DOCX = Path.home() / "Downloads/Диссертация_Лысенок_правки_5.docx"
UNIVERSE_RE = re.compile(r"\b[A-Z]{4}\b")
TCOLS = ("ticker", "secid", "tic", "symbol", "TICKER", "SECID")
SKIP_PARTS = ("walkforward_2026",)  # файл целиком ≥ 2026 — не читаем даже столбец
READ_LOG = []
# 24 тикера: 17 архивных + GAZP, ROSN, GMKN (слайд 24) + CHMF, NLMK, PLZL, SNGS (docx 2.1); прочие слова (GREY, POOL, RGBI) — не тикеры акций
KNOWN = set("AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR "
            "GAZP ROSN GMKN CHMF NLMK PLZL SNGS".split())


def lines_tokens(path, line_nos):
    """Токены из 4 заглавных букв в заданных строках файла (1-based)."""
    txt = (ROOT / path).read_text(encoding="utf-8").splitlines()
    READ_LOG.append(str(path))
    toks = []
    for n in line_nos:
        toks += UNIVERSE_RE.findall(txt[n - 1].replace("\\n", " "))
    return [t for t in toks if t in KNOWN]


def block_list(path, marker, after=2):
    txt = (ROOT / path).read_text(encoding="utf-8").splitlines()
    READ_LOG.append(str(path))
    for i, ln in enumerate(txt):
        if ln.strip().startswith(marker):
            for ln2 in txt[i + 1:i + 1 + after + 1]:
                t = [x for x in UNIVERSE_RE.findall(ln2) if x in KNOWN]
                if len(t) >= 15:
                    return t
    return []


def parquet_tickers(path):
    import pyarrow.parquet as pq
    p = ROOT / path
    if any(s in str(p) for s in SKIP_PARTS):
        return None
    names = pq.ParquetFile(p).schema_arrow.names
    col = next((c for c in TCOLS if c in names), None)
    if col is None:
        return None
    READ_LOG.append(str(path) + " [столбец %s]" % col)
    return set(pq.read_table(p, columns=[col]).column(col).to_pylist())


def csv_tickers(path):
    p = ROOT / path
    with open(p, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        col = next((c for c in TCOLS if r.fieldnames and c in r.fieldnames), None)
        if col is None:
            return None
        READ_LOG.append(str(path) + " [столбец %s]" % col)
        return {row[col] for row in r}


def union_files(paths, fn):
    s, n = set(), 0
    for p in paths:
        t = fn(p)
        if t:
            s |= t
            n += 1
    return s, n


def fix_series_paths():
    out = []
    for h in (1, 5, 22):
        d = json.loads((ROOT / ("docs/otchety/gl3v/FIX/FIX_h%d.json" % h)).read_text(encoding="utf-8"))
        READ_LOG.append("docs/otchety/gl3v/FIX/FIX_h%d.json" % h)

        def walk(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k == "series" and isinstance(v, dict):
                        out.extend(v.keys())
                    else:
                        walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(d)
    return sorted(set(out))


def docx_table21():
    for b in docx_dump.blocks(DOCX):
        if b[0] == "t" and b[2][0][:3] == ["Тикер", "Компания", "Сектор"]:
            return [r[0] for r in b[2][1:]]
    return []


def main():
    S = {}  # id -> (описание, путь, множество|None)
    S["A01_docx_2.1"] = ("Таблица 2.1 в docx правки_5 (~/Downloads)", str(DOCX), set(docx_table21()))
    blk = "docs/zadaniya/2026-11-28_gl3_zavershenie_blok.md"
    S["A02_blok_2.1"] = ("Список «табл. 2.1» по блоку Ж-314 п. 6.1", blk, set(block_list(blk, "## 6.1")))
    S["A03_blok_sl24"] = ("Список «слайд 24» по блоку Ж-314 п. 6.2", blk, set(block_list(blk, "## 6.2")))
    S["A04_zh309"] = ("Список Ж-309 (стр. 96)", "docs/zadaniya/2026-11-26_gl3_vosproizvedenie_blok.md",
                      set(lines_tokens("docs/zadaniya/2026-11-26_gl3_vosproizvedenie_blok.md", [96])))
    pv = "moex_volatility/scripts/create_presentation_v%d.py"
    S["B05_pres_v5"] = ("Скрипт презентации v5, список инструментов", pv % 5, set(lines_tokens(pv % 5, [269])))
    S["B06_pres_v6"] = ("Скрипт презентации v6, список инструментов", pv % 6, set(lines_tokens(pv % 6, [362])))
    S["B07_pres_v8_sl6"] = ("Скрипт презентации v8, слайд 6 (17 тикеров)", pv % 8, set(lines_tokens(pv % 8, [304, 305])))
    S["B08_pres_v8_excl"] = ("Скрипт презентации v8, слайд 5 «исключены»", pv % 8, set(lines_tokens(pv % 8, [274])))
    S["C09_code_build"] = ("Код 01_build_features.py STOCK_TICKERS", "moex_volatility/results/final/code/01_build_features.py",
                           set(lines_tokens("moex_volatility/results/final/code/01_build_features.py", [26, 27, 28, 29])))
    for nm, rng in (("features.yaml", range(10, 31)), ("training_config.yaml", range(38, 58))):
        p = "moex_volatility/configs/" + nm
        txt = (ROOT / p).read_text(encoding="utf-8").splitlines()
        READ_LOG.append(p)
        toks = {m.group(1) for ln in txt for m in [re.match(r"\s*-\s+([A-Z]{4})\s*$", ln)] if m and m.group(1) in KNOWN}
        S["C10_cfg_" + nm] = ("Конфиг " + nm + " (список «- XXXX»)", p, toks)
    S["C11_gl3v_common"] = ("gl3v common/data.py TICKERS", "models_v2/gl3v/common/data.py",
                            set(lines_tokens("models_v2/gl3v/common/data.py", [20, 21])))
    S["C12_s4_prov4"] = ("Старая линия SBER: s4/prov4.py PAPERS (+SBER отдельно)", "models_v2/s4/prov4.py",
                         set(lines_tokens("models_v2/s4/prov4.py", [11, 12])) | {"SBER"})
    S["C13_s10_MAIN17"] = ("Старая линия: s10/hp_paths.py MAIN17", "models_v2/s10/hp_paths.py",
                           set(lines_tokens("models_v2/s10/hp_paths.py", [15])))
    S["C14_s19_POOL"] = ("Старая линия: s19/dre2_src.py POOL (16, без SBER)", "models_v2/s19/dre2_src.py",
                         set(lines_tokens("models_v2/s19/dre2_src.py", [23])) | {"SBER"})
    mv = "moex_volatility/"
    for sid, desc, p in (("D15_features_all", "Исходные данные: features_all.parquet", mv + "data/features/features_all.parquet"),
                         ("D16_stock_features", "Исходные данные: stock_features.parquet", mv + "data/features/stock_features.parquet"),
                         ("D17_prepared_train", "Подготовленные: train.parquet", mv + "data/prepared/train.parquet"),
                         ("D18_prepared_test", "Подготовленные: test.parquet", mv + "data/prepared/test.parquet")):
        S[sid] = (desc, p, parquet_tickers(p))
    wf = sorted((ROOT / mv).glob("data/prepared/walkforward_20*.parquet"))
    s, n = union_files([str(x.relative_to(ROOT)) for x in wf], parquet_tickers)
    S["D19_prepared_wf"] = ("Подготовленные: walkforward_2020–2025 (2026 пропущен: ≥ 2026)", "moex_volatility/data/prepared/", s)
    bars = sorted(p.name for p in (ROOT / "data/iss_hist/bars_10m").glob("*.parquet"))
    S["D20_bars10m"] = ("10-мин бары в проекте (имена файлов data/iss_hist/bars_10m)", "data/iss_hist/bars_10m/",
                        {b.split(".")[0].split("_")[0] for b in bars})
    wfp = sorted((ROOT / mv / "results/final/data/predictions_walkforward").glob("*.parquet"))
    s, n = union_files([str(x.relative_to(ROOT)) for x in wfp if "quarterly" not in x.name], parquet_tickers)
    S["E21_pred_wf"] = ("Прогнозные ряды: predictions_walkforward/*.parquet (%d файлов)" % n,
                        mv + "results/final/data/predictions_walkforward/", s)
    t19 = sorted((ROOT / mv / "data/predictions/test_2019").glob("*.parquet"))
    s, n = union_files([str(x.relative_to(ROOT)) for x in t19], parquet_tickers)
    S["E22_pred_2019"] = ("Прогнозные ряды: predictions/test_2019/*.parquet (%d файлов)" % n, mv + "data/predictions/test_2019/", s)
    d = ROOT / mv / "results/final/data/predictions_by_ticker"
    S["E23_pred_by_ticker"] = ("Каталоги predictions_by_ticker", mv + "results/final/data/predictions_by_ticker/",
                               {x.name for x in d.iterdir() if x.is_dir()})
    tabs = [mv + "results/final/tables/qlike_by_ticker_h%d.csv" % h for h in (1, 5, 22)]
    s, n = union_files(tabs, csv_tickers)
    S["F24_hist_qlike_by_ticker"] = ("Исторические таблицы: final/tables/qlike_by_ticker_h*.csv", tabs[0], s)
    tm = [mv + "results/metrics/ticker_metrics_h%d.csv" % h for h in (1, 5, 22)]
    s, n = union_files(tm, csv_tickers)
    S["F25_hist_ticker_metrics"] = ("Исторические таблицы: results/metrics/ticker_metrics_h*.csv", tm[0], s)
    st = [mv + "results/final/strategies/walkforward/wf_A_results.csv", mv + "results/final/strategies/tables/baseline_by_ticker.csv"]
    s, n = union_files(st, csv_tickers)
    S["F26_hist_strategies"] = ("Исторические таблицы стратегий (wf_A_results, baseline_by_ticker)", st[0], s)
    gp = [mv + "results/garch_10min_v2b/models/params.csv"]
    s, n = union_files(gp, csv_tickers)
    S["F27_hist_garch_v2b"] = ("Печатный ряд GJR: garch_10min_v2b/models/params.csv", gp[0], s)
    fx = fix_series_paths()
    s, n = union_files(fx, parquet_tickers)
    S["G28_FIX_series"] = ("Ряды из FIX_h1/h5/h22.json, поле series (%d файлов, найдено ticker-столбцов: %d)" % (len(fx), n),
                           "docs/otchety/gl3v/FIX/", s)
    S["G29_iss_lead"] = ("Опережающий ряд data/iss_lead/raw (имена файлов)", "data/iss_lead/raw/",
                         {x.name.split(".")[0] for x in (ROOT / "data/iss_lead/raw").glob("*.csv")})
    universe = sorted(set().union(*[v[2] for v in S.values() if v[2]]))
    os.makedirs(OUT, exist_ok=True)
    ids = sorted(S)
    with open(OUT / "SOSTAV_17.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker"] + ids)
        for t in universe:
            w.writerow([t] + [("нет данных" if S[i][2] is None else ("да" if t in S[i][2] else "нет")) for i in ids])
        w.writerow(["ВСЕГО"] + [("-" if S[i][2] is None else len(S[i][2])) for i in ids])
    with open(OUT / "SOSTAV_SRC.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "описание", "путь", "число_тикеров", "состав"])
        for i in ids:
            v = S[i]
            w.writerow([i, v[0], v[1], "-" if v[2] is None else len(v[2]), " ".join(sorted(v[2])) if v[2] else ""])
    with open(OUT / "SOSTAV_READLOG.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(READ_LOG) + "\n")
    print("тикеров в объединении:", len(universe), universe)
    for i in ids:
        v = S[i][2]
        print(i, "-" if v is None else len(v), "" if v is None else " ".join(sorted(v)))


if __name__ == "__main__":
    main()
