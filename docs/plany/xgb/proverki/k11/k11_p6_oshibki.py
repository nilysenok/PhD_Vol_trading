"""К11-П п. 6: подложенные ошибки. Копия пакета и тестов - во временном каталоге ($TMPDIR/k11m/base, чистая копия; $TMPDIR/k11m/work - рабочая): в копии файла правится одна строка, запускаются тесты листов
(st26, st34, st35, st36 и для правил - st30_pravilo/st30_mutanty), результат - сколько тестов упало и какие первыми. Файл восстанавливается из base после каждой подмены. Пакет в репозитории не трогается.
Запуск: OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 docs/plany/xgb/proverki/k11/k11_p6_oshibki.py [номера через запятую]"""
import os
import re
import shutil
import subprocess
import sys
import time

TMP = os.environ["TMPDIR"].rstrip("/") + "/k11m"
BASE, WORK = TMP + "/base", TMP + "/work"
PK = "models_v2/gl3v/xgbtik/"
FAM = ["tests/test_gl3v_xgbtik_st26_cel.py", "tests/test_gl3v_xgbtik_st26_metrika.py"]
FAM += [f"tests/test_gl3v_xgbtik_st{n}_{k}.py" for n, ks in (
    (34, ("api", "budushchee", "obshchie", "znanie")), (35, ("dolya", "formy", "kljuch", "ocenka", "yachejki")),
    (36, ("kandidaty", "mutanty", "otchet", "pravilo", "registraciya"))) for k in ks]
RULE = FAM + ["tests/test_gl3v_xgbtik_st30_pravilo.py", "tests/test_gl3v_xgbtik_st30_mutanty.py"]

# (номер, описание, [(файл, было, стало)], набор тестов)
M = [
    (1, "общая константа вместо своей у бумаги (st34_reg.fit_common)", [
        (PK + "st34_reg.py", "    Z = const_block([parts[t].n for t in ts])", "    Z = np.ones((sum(parts[t].n for t in ts), 1))"),
        (PK + "st34_reg.py", "np.concatenate([[b[k]], b[len(ts):]])", "np.concatenate([[b[0]], b[1:]])")], FAM),
    (2, "максимум скачка по всем данным панели (st34_reg.jump_max)", [(PK + "st34_reg.py", "    return J[tr].max(axis=0)", "    return np.nanmax(J, axis=0)")], FAM),
    (3, "доля 0,25 -> 0,5 (st35_derive.assemble)", [(PK + "st35_derive.py", "    c, w = P.c, u / 100.0", "    c, w = P.c, (0.5 if u == 25 else u / 100.0)")], FAM),
    (4, "запрет на выходных снят (st35_derive.weekend_mask)", [(PK + "st35_derive.py", "weekday >= 5)", "weekday >= 7)")], FAM),
    (5, "окно 62 -> 66 месяцев (st31_reg.WIN_MONTHS, используется st34)", [(PK + "st31_reg.py", "K.K_UP, K.WIN_MONTHS", "K.K_UP, 66")], FAM),
    (6, "допуск по чтению Б вместо А (st30_pravilo.full_of)", [(PK + "st30_pravilo.py", '    return r["full_a"]', '    return r["full_b"]')], RULE),
    (7, "выбор по full вместо dev (st30_pravilo.dev_of)", [(PK + "st30_pravilo.py", '    return r["dev"]', '    return r["full_a"]')], RULE),
    (8, "форма T2v без дисперсии (st6_forms)", [(PK + "st6_forms.py", 'np.exp(rows["yhat"] + rows["s2_v"] / 2)', 'np.exp(rows["yhat"])')], FAM),
    (9, "форма T2a без дисперсии (ocenka)", [(PK + "ocenka.py", '("T2a", rows["s2_tr"] / 2)', '("T2a", 0.0)')], FAM),
    (10, "цель после границы в обучении опоры: tp < D + 1 год (st31_reg.train_mask)", [(PK + "st31_reg.py", "m = base & (tp < np.datetime64(d)) & (date < np.datetime64(b))",
                                                                                    "m = base & (tp < np.datetime64(d + pd.DateOffset(years=1))) & (date < np.datetime64(b))")], FAM),
    (11, "цель после границы в обучении деревьев: final_train t < 01.01.(Y+1), проверки окон сняты (windows.split)", [
        (PK + "windows.py", "    final_train = t < jy\n", "    final_train = t < jn\n"), (PK + "windows.py", "    check(m, d, t, jy, jv, window, year)\n    return m", "    return m")], FAM),
    (12, "год по дате цели вместо даты прогноза (st26_metrika.year_of)", [(PK + "st26_metrika.py", '    return fr["date"].dt.year', '    return fr["tdate"].dt.year')], FAM),
    (13, "строки rv = 0 входят (st26_metrika.select)", [(PK + "st26_metrika.py", '(fr["rv"] > 0)', '(fr["rv"] >= 0)')], FAM),
    (14, "доля перепутана: w*опора + (1-w)*деревья (st35_derive.shrink_ban)", [(PK + "st35_derive.py", "(1.0 - w) * base + w * tree", "w * base + (1.0 - w) * tree")], FAM),
    (15, "верхняя граница прогноза без множителя 1,25 (st34_reg.predict)", [(PK + "st34_reg.py", "np.log(f.stats[1]) + np.log(G.K_UP) / G.LAM", "np.log(f.stats[1])")], FAM),
    (16, "v0 без границ обучающих пар при прогнозе (st34_reg.predict)", [(PK + "st34_reg.py", "    if f.v0b is not None:", "    if False:")], FAM),
    (17, "ограничение скачка не применяется (st34_reg.predict)", [(PK + "st34_reg.py", "    X[:, JC] = np.minimum(X[:, JC], f.jmax)", "    pass")], FAM),
    (18, "допуск 0,1 % для общих деревьев на h1 снят (st36_pravilo.TIE)", [(PK + "st36_pravilo.py", "TIE = 0.001", "TIE = 0.0")], RULE),
    (19, "запрет на выходных по дате цели (st35_derive.assemble)", [(PK + "st35_derive.py", 'weekend_mask(c.df["date"].to_numpy()[mask])', 'weekend_mask(c.df[f"tp{P.h}"].to_numpy()[mask])')], FAM),
    (20, "пол 1 % -> 5 % (st31_reg.floor_value)", [(PK + "st31_reg.py", "np.percentile(x, 1.0)", "np.percentile(x, 5.0)")], FAM),
    (21, "границы прогноза и среднее для замены по всем данным (st31_reg.target_stats)", [(PK + "st31_reg.py", "return float(raw[tr].min()), float(raw[tr].max()), float(yln[tr].mean())",
                                                                                          "return float(np.nanmin(raw)), float(np.nanmax(raw)), float(np.nanmean(yln))")], FAM),
    (22, "s2 формы T2v по остаткам всех якорей, не до Y (st6_pick.s2_pooled)", [(PK + "st6_pick.py", "    for a in range(first, year + 1):", "    for a in range(first, 2026):")], FAM),
]

# непойманные листами К11 мутации 8, 9, 22 - повторно на тестах прежних кругов, где живут формы (номера 108, 109, 122)
OLD = [f"tests/test_gl3v_xgbtik_{k}.py" for k in ("ocenka", "st3_t2p", "st6_cell", "st6_pick", "st6_otchet_fix", "st6_stages", "st9_forms", "st9_otchet", "st11_forms", "st14_otchet", "st14_cell",
                                                  "st14_mutanty", "st14_real", "st11_real", "st11_cell", "st22_otchet")]
OLD = [t for t in OLD if os.path.exists(f"{BASE}/{t}")]
M += [(100 + i, M[i - 1][1] + " [тесты прежних кругов]", M[i - 1][2], OLD) for i in (8, 9, 22)]


def run(idx: int, desc: str, subs: list, tests: list) -> dict:
    files = sorted({f for f, _, _ in subs})
    for f in files:
        shutil.copy(f"{BASE}/{f}", f"{WORK}/{f}")
    try:
        for f, old, new in subs:
            s = open(f"{WORK}/{f}").read()
            assert s.count(old) == 1, f"мутация {idx}: {f}: фрагмент найден {s.count(old)} раз"
            open(f"{WORK}/{f}", "w").write(s.replace(old, new))
        t0 = time.time()
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:warnings", "-rf", "--tb=no", *tests], cwd=WORK, capture_output=True, text=True,
                           env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"})
        out = p.stdout
        failed = re.findall(r"^FAILED (\S+)", out, re.M)
        errs = re.findall(r"^ERROR (\S+)", out, re.M)
        tail = out.strip().splitlines()[-1] if out.strip() else p.stderr[-200:]
        return {"id": idx, "desc": desc, "caught": bool(failed or errs), "n_failed": len(failed) + len(errs), "first": [x.split("::", 1)[-1] for x in (failed + errs)[:3]],
                "tail": tail, "sec": round(time.time() - t0)}
    finally:
        for f in files:
            shutil.copy(f"{BASE}/{f}", f"{WORK}/{f}")


if __name__ == "__main__":
    if not os.path.exists(WORK):
        subprocess.run(["cp", "-Rc", BASE, WORK], check=True)
    want = {int(x) for x in sys.argv[1].split(",")} if len(sys.argv) > 1 else {m[0] for m in M}
    for idx, desc, subs, tests in M:
        if idx in want:
            r = run(idx, desc, subs, tests)
            print(f"M{r['id']:02d} {'ПОЙМАНА' if r['caught'] else 'НЕ ПОЙМАНА'} (упало {r['n_failed']}; {r['sec']} с) {r['desc']} | первые: {r['first']} | {r['tail']}", flush=True)
