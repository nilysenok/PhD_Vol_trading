"""Ссылки приложения к описанию модели: «файл:строка» ищется В ФАЙЛЕ по фрагменту при каждой сборке, а не вписывается числом.

Запись REFS: ключ -> (файл от корня репозитория, фрагмент строки, что подтверждает). Фрагмент обязан встретиться в файле ровно в одной строке (иначе ValueError: ссылка неоднозначна или
код изменился). `Refs` нумерует ссылки по порядку первого использования в тексте — в тексте стоит «[n]», в приложении — таблица «n · что подтверждает · файл:строка».
Чего по коду установить нельзя — в разделе «Оговорки» описания, ссылки на это нет.
"""
from __future__ import annotations

from pathlib import Path

from .consts import ROOT

P = "models_v2/gl3v/xgbtik/"
K7 = "docs/plany/xgb/tik/krug_7/"
REFS = {
    "target": (P + "st12_cell.py", "y = np.log(rv + EPS)", "цель обучения — ln(RV_{t+h} + ε) (ячейки с деревьями своей бумаги)"),
    "target_group": (P + "st20_cell.py", "y = np.log(rv + EPS)", "цель обучения у деревьев, общих для бумаг, — та же"),
    "eps": (P + "consts.py", "EPS = ", "значение ε"),
    "windows_days": (P + "st10_har.py", "W_DAYS, M_DAYS = ", "окна средних RV: короткое и длинное"),
    "d0_w0": (P + "st12_har.py", '"d0": rv, "w0": g["rv"].transform', "RV дня t и среднее RV за короткое окно (по строкам своей бумаги)"),
    "m0": (P + "st12_har.py", '"m0": g["rv"].transform', "среднее RV за длинное окно"),
    "sn0": (P + "st12_har.py", "sn = np.where(ok, neg / np.where(ok, rv, 1.0), SN_FALLBACK)", "доля отрицательной полудисперсии; замена, если определить нельзя"),
    "v0": (P + "st12_har.py", "v0 = np.where(okv, np.log(np.where(okv, vol, 1.0)) - np.log(np.where(okv, vm, 1.0)), 0.0)", "относительный объём; ноль, если объём не определён"),
    "design": (P + "st12_har.py", 'if var == "o":', "состав регрессоров опоры: константа, ln d0, ln w0, ln m0, sn0, v0"),
    "floor_pct": (P + "st12_har.py", "return float(np.percentile(x, FLOOR_PCT)) if len(x) else 0.0", "пол — процентиль RV обучающих строк модели"),
    "floor_apply": (P + "st12_har.py", "return x if floor is None else np.where(np.isfinite(x), np.maximum(x, floor), x)", "пол ограничивает регрессоры снизу"),
    "floor_target": (P + "st14_har.py", "yt = np.maximum(yt, np.log(floor + EPS) if floor + EPS > 0 else -np.inf)", "пол ограничивает цель оценки опоры (цель деревьев не меняется)"),
    "ols": (P + "st14_har.py", 'coef, *_ = np.linalg.lstsq(design(d, "o", floor)[ok], yt[ok], rcond=None)', "опора — МНК по пригодным обучающим строкам"),
    "minrows": (P + "st14_har.py", "if int(ok.sum()) < MIN_ROWS:", "мало пригодных строк — регрессии нет"),
    "minrows_def": (P + "st7_har.py", "MIN_ROWS = ", "наименьшее число пригодных строк"),
    "fallback": (P + "st14_cell.py", "fitted, fb = fit(df, y, fit_mask, var), float(np.mean(y[fit_mask]))", "замена опоры — среднее ln RV обучающих строк"),
    "fallback_use": (P + "st14_har.py", "out = np.full(len(df), float(fallback))", "строка с непригодными регрессорами получает замену"),
    "bounds": (P + "st14_har.py", "return (float(v.min()), float(v.max())) if len(v) else (-np.inf, np.inf)", "границы объёма — min и max v0 обучающих строк"),
    "clip": (P + "st14_har.py", 'return df.assign(v0=df["v0"].clip(lower=lo, upper=hi))', "v0 строк валидации и прогноза ограничен границами"),
    "base_fit": (P + "st14_cell.py", 'btr=_base(df, y, tr, sp["var"], bd_tr), bfin=_base(df, y, fin, sp["var"], bd_fin))', "опора оценивается на обучающих строках той же модели (настройки и итоговой)"),
    "booster": (P + "st7_cell.py", '"base_score": 0.0', "бустинг с base_score = 0: опору задаёт base_margin"),
    "base_margin": (P + "st7_cell.py", "base_margin=bm", "начальное приближение каждой строки — опора"),
    "fixed": (P + "consts.py", "FIXED = {", "параметры, которые не настраиваются (потеря, gamma, max_bin, tree_method, зерно)"),
    "ranges": (P + "consts.py", "RANGES = {", "диапазоны таблицы 2.6"),
    "ns": (P + "consts.py", "# точки кривой валидации по числу деревьев","значения числа деревьев на кривой валидации"),
    "tree_cols": (P + "st14_stages.py", "own = select_features(gains, own, K_SEL)", "отбор собственных признаков деревьев по total_gain прошлого якоря"),
    "k_sel": (P + "st14_stages.py", "# собственных признаков у g12 / gp12","сколько признаков отбирается"),
    "tree_extra": (P + "st14_stages.py", "TREE_EXTRA = (", "к отобранным добавляются w0 и m0"),
    "first_anchor_all": (P + "st14_stages.py", 'if ST14[stage]["sel"] and year > FIRST:', "на первом якоре отбора нет — все признаки"),
    "select": (P + "st6_pick.py", "top = sorted(range(len(cols)), key=lambda i: (-mean[cols[i]], i))[:k]", "правило отбора: наибольшее среднее по бумагам, ничья — раньше в списке"),
    "anchors": (P + "consts.py", "ANCHORS = tuple(", "якоря — годы прогноза"),
    "split_final": (P + "windows.py", "final_train = t < jy", "итоговая модель: обучение — цель раньше первого дня прогнозного года"),
    "split_tune": (P + "windows.py", "tune_train = t < jv", "модель настройки: обучение — цель раньше первого дня валидационного года"),
    "split_val": (P + "windows.py", '"tune_val": (d >= jv) & (d < jy) & (t < jy),', "валидация — год перед прогнозным"),
    "window_none": (P + "st12_cell.py", 'm = windows.split(df["date"], df[f"tp{h}"], year, None)', "окно не ограничено снизу: расширяющееся"),
    "curve": (P + "st14_cell.py", "val_hat[(i, n)] = bst.predict(dva, iteration_range=(0, n))", "кривая валидации: каждая точка сетки × каждое число деревьев"),
    "qlike": (P + "cell.py", "def _qlike(", "критерий выбора — QLIKE на валидационном году"),
    "pick_mean": (P + "st6_pick.py", "means.append([float(np.mean([m[k] for m in maps.values()])) for k in ks])", "среднее QLIKE по бумагам"),
    "pick_years": (P + "st6_pick.py", "w = np.ones(len(years))  # равные веса годов", "равные веса валидационных лет якорей до текущего"),
    "pick_tie": (P + "st6_pick.py", "j = min(range(len(keys)), key=lambda i: (score[i], keys[i][0], keys[i][1]))", "минимум; ничья — меньшая точка, затем меньшее число деревьев"),
    "pick_common": (P + "st6_pick.py", "if any(sorted(m) != ks for m in maps.values()) or (keys is not None and ks != keys):", "одна сетка (точка, n) у всех бумаг и лет"),
    "load_per_year": (P + "st7_cell.py", "def load_per_year(", "кривые якорей до текущего читаются из ячеек источника (будущих якорей нет)"),
    "grid_t5": (P + "st2_stages.py", "pts = grid.lhs_points(T5_LHS, T5_SEED) + [dict(p) for p in EXPLICIT]", "сетка из латинского гиперкуба и явных точек"),
    "check_params": (P + "grid.py", "def check_params(", "каждое значение проверяется на диапазон таблицы 2.6"),
    "final_model": (P + "st14_cell.py", "yhat, s2_tr = _final(c.df, c.cols, c.rv, c.y, c.fin, c.te, c.bfin[0], grid[pt], n, n_jobs)", "итоговая модель в выбранной точке на обучающих строках года"),
    "final_fit": (P + "st7_cell.py", "bst = _train(p, _mk(df, fin, cols, bfin, y), n, n_jobs)", "обучение итоговой модели: ŷ = опора + деревья"),
    "s2": (P + "cell.py", 'return float(np.var((y - yhat)[ok], ddof=1)) if ok.sum() > 1 else float("nan")', "s² — дисперсия остатков ln RV − ŷ, ddof = 1, строки RV ≤ 0 исключены"),
    "s2_tr_final": (P + "st7_cell.py", "s2_tr = cell._var(rv[fin], y[fin], bst.predict(_mk(df, fin, cols, bfin), iteration_range=(0, n)))", "s² считается на обучающих строках итоговой модели"),
    "val_model": (P + "st14_cell.py", "bv = _train(grid[pt], _mk(c.df, c.tr, c.cols, c.btr[0], c.y), n, n_jobs)  # модель без валидационного года", "модель без валидационного года — для s²-вал. и остатков валидации"),
    "form_shifted": (P + "st9_forms.py", 'f = np.clip(np.exp(rows["yhat"] + c * rows["s2_tr"]), EPS, None)', "форма: exp(ŷ + c·s²), снизу ограничена ε"),
    "form_c30": (P + "st9_forms.py", 'C = {"T2c30"', "доля c у формы T2c30"),
    "form_t2a": (P + "ocenka.py", '("T2a", rows["s2_tr"] / 2)', "форма с c = 0,5: ŷ + s²/2"),
    "vecher": (P + "tabl_cfg.py", "VECHER = ", "фраза о вечерней сессии (слова блока владельца; в коде расчёта признаков не проверялась)"),
    "g_point": (P + "st20_stages.py", "POINT = ", "точка сетки задана заранее одна"),
    "g_stage": (P + "st20_stages.py", '"T12_20v100": {"kind": "multi", "omega": 1.0', "ступень: общий выбор числа деревьев, вес чужих строк равен 1"),
    "g_pool": (P + "st20_cell.py", 'mask, base = (c.tr, c.btr[0]) if which == "tr" else (c.fin, c.bfin[0])', "в обучение идут строки каждой бумаги по её окнам: цель раньше первого дня года модели"),
    "g_margin": (P + "st20_cell.py", "bs.append(np.asarray(base(mask), dtype=float))", "начальное приближение строки — опора её бумаги"),
    "g_weight": (P + "st20_cell.py", "return np.where(P.owner == own, 1.0, omega)", "вес строки: 1 у своей бумаги, ω у остальных (при ω = 1 все равны)"),
    "g_one": (P + "st20_cell.py", "k = (r,) if omega == 1.0 else (t, r)", "при ω = 1 одна модель на каждое число деревьев — общая для бумаг"),
    "g_curve": (P + "st20_cell.py", "curve[t] = [(0, n, cell._qlike(c.rv[c.va], hat[t][n])) for n in ns]", "кривая валидации каждой бумаги — QLIKE её строк валидационного года"),
    "g_pick": (P + "st20_cell.py", "pt, n, q = pick_multi(per_year)", "общее число деревьев — по кривым якорей до текущего, всех бумаг"),
    "g_final": (P + "st20_cell.py", "def final_group(", "итоговая модель и модель без валидационного года с одним n; s² и остатки — по строкам своей бумаги"),
    "g_val": (P + "st20_cell.py", "yv = mv[t].predict(_mk(c.df, c.va, c.cols, c.btr[0]))", "s²-вал. — по модели без валидационного года, строки своей бумаги"),
    "u_stage": (P + "st15_stages.py", "ST15 = {", "ступени усадки: доля w задана в названии ступени"),
    "u_source": (P + "st15_stages.py", "SOURCE = ", "источник гиперпараметров, опоры и входов — ступень общего выбора круга 6"),
    "u_shrink": (P + "st15_cell.py", "return base + w * (tree - base)", "прогноз = опора + w·(деревья − опора)"),
    "u_apply": (P + "st15_cell.py", "yf, yte, yva = shrink(P.b_fin, P.t_fin, w), shrink(P.b_te, P.t_te, w), shrink(P.b_va, P.t_va, w)", "усадка применена к обучающим строкам, строкам года и валидации"),
    "u_s2": (P + "st15_cell.py", "s2_tr, s2_val = cell._var(c.rv[c.fin], c.y[c.fin], yf), cell._var(c.rv[c.va], c.y[c.va], yva)", "s² — от усаженного прогноза"),
    "u_retrain": (P + "st15_cell.py", "fin_t = _train(p, _mk(c.df, c.fin, c.cols, bfin, c.y), n, 1)", "деревья переобучаются в точке источника (ячейки источника деревья не хранят)"),
    "u_repro": (K7 + "ZHURNAL_L1.md", "Деревья источника переобучены", "проверка: при w = 1 и w = 0 ячейки совпадают с источником и справкой (журнал листа Л1, не код)"),
}


FORM_REF = {"T2c30": "form_c30", "T2a": "form_t2a"}  # форма -> ключ ссылки на место, где задана её доля c


class Refs:
    """Нумерованные ссылки текста; `at` — ссылка на строку данных (файл, фрагмент ищется в файле)."""

    def __init__(self, root: Path = ROOT, table: dict | None = None):
        self.root, self.table, self.items, self.index = Path(root), REFS if table is None else table, [], {}

    def locate(self, path: str, needle: str) -> int:
        lines = (self.root / path).read_text(encoding="utf-8").splitlines()
        hit = [i + 1 for i, s in enumerate(lines) if needle in s]
        if len(hit) != 1:
            raise ValueError(f"ссылка {path}: фрагмент {needle!r} найден в {len(hit)} строках (нужна одна)")
        return hit[0]

    def at(self, path: str, needle: str, what: str) -> str:
        key = (path, needle)
        if key not in self.index:
            self.items.append((what, f"{path}:{self.locate(path, needle)}"))
            self.index[key] = len(self.items)
        return f"[{self.index[key]}]"

    def __call__(self, key: str) -> str:
        path, needle, what = self.table[key]
        return self.at(path, needle, what)

    def appendix(self) -> str:
        rows = "\n".join(f"| {i} | {what} | `{ref}` |" for i, (what, ref) in enumerate(self.items, 1))
        return "| № | что подтверждает | файл:строка |\n|---|---|---|\n" + rows
