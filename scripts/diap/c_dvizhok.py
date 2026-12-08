"""Ц2б: `poschitat` — единственная точка входа движка этапа «Ц» для Ц3 (C_KONTRAKT.md: 2.3, стык 17, раздел 3 п. 6, 9, 10).

Порядок сборки: `vybor` → `dopusk_bumagi` (бумажный ряд — после `vybor`, без `top_n`) → `top_n`.
`vtoroe` (Ц5б) и поля «после ядра» (Ц11в, ДОП3 раздел 2) — модуль `c_posle`: два обычных прогона (база без `vtoroe`, `razmer`=1;
второе правило с умолчаниями) и итог `razmer · max(ves_pervogo · poz1, poz2)` по уже сдвинутым позициям; плечо Σ|poz|/17 ≤ 1
проверяется по итогу (`_plecho`).
Модули Ц2а (`c_variant`, `c_signaly`, `c_ispolnenie`) берутся через `importlib` в момент вызова (см. `_mod`):
стык описан в `docs/plany/diap/zadaniya/C1_C2_C3_dvizhok.md`.

`vybor`: каждый кандидат считается отдельным прогоном `pozicii` с границами периодов (позиция закрывается на закрытии
последнего бара периода, исполнение — по открытию первого бара нового); позиции склеиваются по выбранному на период номеру.
Склейка точна: на границе периода все кандидаты стоят в нуле, а внутри периода работает только выбранный.
"""
from __future__ import annotations

import importlib
import time

import numpy as np
import pandas as pd

import c_otbor as O

OSOBYE = ("top_n", "ves", "dopusk_bumagi", "vybor")
# Поля кандидата, меняющие только событие входа: при `vybor.po="bumaga"` вместе с `top_n` выходы общие (см. `_sklejka_sobytij`)
TOLKO_VHOD = frozenset({"okno_vhoda", "storony", "filtr_obem", "filtr_rynok", "filtr_trend", "filtr_shirina",
                        "rynok_sma", "trend_sma", "urovni", "podtverzhdenie", "otkl_atr"})
KOLONKI_SDELOK = ["ticker", "vhod", "vyhod", "storona", "ves", "cena_vhoda", "cena_vyhoda", "barov", "rezultat", "prichina"]
KOLONKI_DNEJ = ["ticker", "den", "net", "eksp", "vhody", "oborot", "komissiya"]


def _mod(imya: str):
    return importlib.import_module(imya)


def _op(op: dict, zamena: dict | None = None, top: bool = False) -> dict:
    """Описание для одного прогона: без `vybor` и `dopusk_bumagi`; без `top_n` и `ves`, если `top=False`; с заменой кандидата."""
    d = dict(op)
    d["vybor"] = None
    d["dopusk_bumagi"] = None
    d.pop("vtoroe", None)
    for pole in ("otbor_bumag", "ves_atr", "chast_vyhod", "vyhod_rost", "vyhod_plyus"):  # Ц17е: поля круга 12 считает не ядро (ДОП5 разделы 2, 3, 5)
        d.pop(pole, None)
    if not top:
        d["top_n"] = None
        d["ves"] = "1/17"
    if zamena:
        d.update(zamena)
    if d.get("top_n") is None:
        d["ves"] = "1/17"  # «1/N» без top_n бывает только при predel_nochi: размер масштабирует `c_posle`, ядро считает размер 1
    return _mod("c_variant").normalizovat(d)


class _Raschet:
    def __init__(self, rynok: dict, op: dict, zapret_dop=None):
        """`zapret_dop` — таблица «день K × бумага» (True — вход снят; ДОП5 раздел 2, `otbor_bumag`): по дню бара сигнала."""
        self.r, self.op, self.zapret_dop = rynok, op, zapret_dop
        self.bumagi = list(rynok["bumagi"])
        self.bary = rynok["bary"]
        self.dni = pd.DatetimeIndex(rynok["dni"])
        self.nomer = {t: self.bary[t]["i_dnya"].to_numpy() for t in self.bumagi}
        self.vybor = op["vybor"]
        self._sob, self._prob, self._vyb = {}, [], None

    def sobytiya_baza(self) -> dict:
        """События правила (без `vybor`) по бумагам: для силы отрезков `predel_nochi` (`c_posle`)."""
        return self._sob[None]

    # --- общие куски ---
    def _sobytiya(self, k, op_k: dict) -> dict:
        if k not in self._sob:
            sig = _mod("c_signaly")
            if op_k.get("ryad_signala") is not None:  # Ц43а, ДОП8: ряд — по всем бумагам рынка (индекс остальных)
                ryady = _mod("c_ryad_signala").ryady(self.r, op_k["ryad_signala"]["sdvig"])
                sob = {t: sig.sobytiya_ryada(self.bary[t], op_k, ryady[t]) for t in self.bumagi}
            else:
                sob = {t: sig.sobytiya(self.bary[t], op_k) for t in self.bumagi}
            if op_k["filtr_shirina"] is not None:  # счёт по сетке времени между бумагами (раздел 8 контракта)
                sob = sig.primenit_shirinu(self.r, sob, op_k["filtr_shirina"])
            self._sob[k] = sob
        return self._sob[k]

    def _zapusk(self, op_k, sob, zapret=None, granicy=None):
        return _mod("c_ispolnenie").pozicii(self.r, op_k, sob, zapret=zapret, granicy=granicy)

    def _po_baram(self, tablica: pd.DataFrame) -> dict:
        """Таблица «день × бумага» → по каждой бумаге массив длины её баров (значение её дня)."""
        v = tablica.reindex(columns=self.bumagi).to_numpy()
        return {t: v[self.nomer[t], j] for j, t in enumerate(self.bumagi)}

    def _net(self, poz: dict) -> pd.DataFrame:
        """Дневной net всех бумаг на календаре rynok (нет строки — 0)."""
        isp = _mod("c_ispolnenie")
        kol = {t: isp.v_dni(self.bary[t], poz[t]).set_index("den")["net"] for t in self.bumagi}
        return pd.DataFrame(kol).reindex(index=self.dni, columns=self.bumagi).fillna(0.0)

    # --- без vybor ---
    def _bez_vybora(self, ban, top: bool):
        op_k = _op(self.op, top=top)
        zap = None if ban is None else self._po_baram(ban)
        return self._zapusk(op_k, self._sobytiya(None, op_k), zap)

    # --- с vybor ---
    def _granicy(self) -> dict:
        """На закрытии последнего бара периода (у этой бумаги) позицию закрыть — причина `period`."""
        pid = O.nomer_perioda(self.dni, self.vybor["shag"])
        res = {}
        for t in self.bumagi:
            p = pid[self.nomer[t]]
            g = np.zeros(len(p), dtype=bool)
            g[:-1] = p[:-1] != p[1:]
            res[t] = g
        return res

    def _kandidat(self, k: int, top: bool = False) -> dict:
        return _op(self.op, self.vybor["kandidaty"][k], top)

    def _vybor_tablica(self) -> pd.DataFrame:
        """Выбор по оценке кандидатов на дневном net их собственных прогонов (без `top_n` и `dopusk_bumagi`)."""
        if self._vyb is None:
            gran, nets = self._granicy(), []
            for k in range(len(self.vybor["kandidaty"])):
                op_k = self._kandidat(k)
                poz, sd = self._zapusk(op_k, self._sobytiya(k, op_k), None, gran)
                self._prob.append((poz, sd))
                nets.append(self._net(poz))
            self._vyb = O.vybor_kandidatov(nets, self.dni, self.vybor)
        return self._vyb

    def _s_vyborom(self, ban, top: bool):
        ch = self._vybor_tablica()
        vyb, gran = self._po_baram(ch), self._granicy()
        if top and self.op["top_n"] is not None and self.vybor["po"] == "bumaga":
            return self._sklejka_sobytij(ban, vyb, gran)
        banb = None if ban is None else self._po_baram(ban)
        res = []
        for k in range(len(self.vybor["kandidaty"])):
            if ban is None and not top:
                res.append(self._prob[k])
                continue
            op_k = self._kandidat(k, top)
            zap = {t: (vyb[t] != k) | (False if banb is None else banb[t]) for t in self.bumagi}
            res.append(self._zapusk(op_k, self._sobytiya(k, self._kandidat(k)), zap, gran))
        return self._sklejka_pozicij(res, vyb, ch)

    def _sklejka_pozicij(self, res: list, vyb: dict, ch: pd.DataFrame):
        poz = {}
        for t in self.bumagi:
            p = np.zeros(len(vyb[t]))
            for k, (pk, _) in enumerate(res):
                m = vyb[t] == k
                p[m] = pk[t][m]
            poz[t] = p
        chast = [c for c in (self._svoi_sdelki(sd, k, ch) for k, (_, sd) in enumerate(res)) if len(c)]
        return poz, pd.concat(chast, ignore_index=True) if chast else _pustye_sdelki()

    def _svoi_sdelki(self, sd: pd.DataFrame, k: int, ch: pd.DataFrame) -> pd.DataFrame:
        """Сделки кандидата k, открытые в днях, где для этой бумаги выбран k."""
        if len(sd) == 0:
            return sd
        di = self.dni.get_indexer(pd.to_datetime(sd["vhod"]).dt.normalize())
        ci = pd.Index(self.bumagi).get_indexer(sd["ticker"])
        return sd[ch.to_numpy()[di, ci] == k]

    def _sklejka_sobytij(self, ban, vyb: dict, gran: dict):
        """`vybor.po="bumaga"` с `top_n`: места делятся между бумагами в одном прогоне, поэтому склеиваются события входа.
        Выходы общие: кандидат может отличаться от базы только полями `TOLKO_VHOD` (иначе `OtkazVarianta`)."""
        baza = _op(self.op, top=True)
        for k in range(len(self.vybor["kandidaty"])):
            ok = self._kandidat(k, True)
            chuzhie = sorted(f for f in ok if ok[f] != baza.get(f) and f not in TOLKO_VHOD)
            if chuzhie:
                raise _mod("c_variant").OtkazVarianta(
                    f"vybor po='bumaga' вместе с top_n: кандидат {k} меняет выходные поля {chuzhie}")
        sob = {}
        for t in self.bumagi:
            sob[t] = {f: a.copy() for f, a in self._sobytiya(0, self._kandidat(0))[t].items()}
            for k in range(len(self.vybor["kandidaty"])):
                m = vyb[t] == k
                for f, a in self._sobytiya(k, self._kandidat(k))[t].items():
                    sob[t][f][m] = a[m]
            sob[t]["napr"][vyb[t] < 0] = 0
        zap = None if ban is None else self._po_baram(ban)
        return self._zapusk(baza, sob, zap, gran)

    # --- порядок сборки ---
    def schitat(self):
        """vybor → dopusk_bumagi (бумажный ряд после vybor, без top_n) → top_n."""
        run = self._s_vyborom if self.vybor else self._bez_vybora
        dop, ban = self.op["dopusk_bumagi"], self.zapret_dop  # `otbor_bumag` с `dopusk_bumagi` — отказ в `c_variant`
        if dop is not None:
            poz_b, _ = run(None, False)
            maska = O.maska_dopuska(self._net(poz_b), self.dni, dop["okno_dnej"], dop["porog"])
            ban = ~maska
        if ban is not None or self.op["top_n"] is not None:
            return run(ban, True)
        return run(None, False)


def _pustye_sdelki() -> pd.DataFrame:
    """Пустой журнал сделок с типами столбцов (раздел 2.3)."""
    tipy = {"ticker": "object", "vhod": "datetime64[ns]", "vyhod": "datetime64[ns]", "storona": "object", "ves": "float64",
            "cena_vhoda": "float64", "cena_vyhoda": "float64", "barov": "int64", "rezultat": "float64", "prichina": "object"}
    return pd.DataFrame({c: pd.Series([], dtype=tipy[c]) for c in KOLONKI_SDELOK})


def _vynuzhdennye(sdelki: pd.DataFrame, vremya_vyhoda: str | None = None) -> int:
    """Сделки без переноса, закрытые не в день входа по причине `vremya` (у дня не было бара с началом ≥ vremya_vyhoda).
    При `derzhat_dnej` (передать `vremya_vyhoda`) — выходы по времени на баре с началом раньше `vremya_vyhoda`."""
    if len(sdelki) == 0:
        return 0
    vhod = pd.to_datetime(sdelki["vhod"]).dt.normalize()
    vyhod = pd.to_datetime(sdelki["vyhod"])
    vynuzhden = (sdelki["prichina"] == "vremya") & (vyhod.dt.normalize() > vhod)
    if vremya_vyhoda is not None:
        vynuzhden &= (vyhod.dt.hour * 60 + vyhod.dt.minute) < _mod("c_variant").minuty(vremya_vyhoda)
    return int(vynuzhden.sum())


def _plecho(rynok: dict, poz: dict) -> None:
    """Σ|poz|/17 ≤ 1 в каждый момент сетки (как в ядре); сумма меняется только на барах, поэтому — накопленные разности."""
    isp = _mod("c_ispolnenie")
    izmenenie = np.zeros(len(rynok["setka"]))
    for t in rynok["bumagi"]:
        izmenenie += np.bincount(rynok["bary"][t]["i_setki"].to_numpy(), weights=np.diff(np.abs(poz[t]), prepend=0.0),
                                 minlength=len(izmenenie))
    if len(izmenenie) and np.cumsum(izmenenie).max() > isp.N_BUMAG * (1.0 + 1e-9):
        raise isp.OshibkaYadra(f"плечо: Σ|poz|/{isp.N_BUMAG} > 1 в сочетании vtoroe или после ядра")


def _otbor_bumag(rynok: dict, op: dict):
    """ДОП5 раздел 2: бумажный прогон B(op) тем же путём (в памяти, без кэша; на `rynok` целиком) → допуск периодов.
    Возврат: (запрет — «день K × бумага», True = вход снят; таблица `period_s, ticker, summa, dopushchena`)."""
    ob, posle = _mod("c_otbor_bumag"), _mod("c_posle")
    opb = _mod("c_variant").normalizovat(ob.bumazhnoe(op))  # ДОП5 раздел 2: `vyhod_rost` остаётся (бумаги не связывает), ДОП7 раздел 4
    poz, _ = posle.schitat(rynok, opb) if posle.nuzhen(opb) else _Raschet(rynok, opb).schitat()
    maska, tablica = ob.dopusk(_Raschet(rynok, opb)._net(poz), rynok["dni"], op["otbor_bumag"])
    return ~maska, tablica


def _odin(rynok: dict, op: dict):
    """Один путь без портфеля: отбор бумаг → `c_posle` либо `_Raschet` → `(poz, sdelki, таблица отбора | None)`."""
    posle = _mod("c_posle")  # `vtoroe` и поля «после ядра» (ДОП3, раздел 2): порядок шагов — в `c_posle`
    zapret, tablica = _otbor_bumag(rynok, op) if op.get("otbor_bumag") is not None else (None, None)  # Ц17е, ДОП5 раздел 2
    poz, sdelki = posle.schitat(rynok, op, zapret) if posle.nuzhen(op) else _Raschet(rynok, op, zapret).schitat()
    return poz, sdelki, tablica


def poschitat(rynok: dict, opisanie: dict, s_poziciyami: bool = False) -> dict:
    """Счёт одного варианта на `rynok` (раздел 2.1) → `rezultat` раздела 2.3. `rynok["tf"] ≠ opisanie["tf"]` — `OtkazVarianta`."""
    t0 = time.perf_counter()
    var = _mod("c_variant")
    op = var.normalizovat(opisanie)
    if rynok["tf"] != op["tf"]:
        raise var.OtkazVarianta(f"tf рынка {rynok['tf']!r} ≠ tf описания {op['tf']!r}")
    dop = {}
    if op.get("portfel") is not None:  # Ц18д: портфель описаний (ДОП6, раздел 2); плечо — по сумме
        poz, sdelki, dop = _mod("c_portfel").schitat(rynok, op, _odin)
        _plecho(rynok, poz)
        tablica = None
    else:
        poz, sdelki, tablica = _odin(rynok, op)
    isp = _mod("c_ispolnenie")
    chasti = []
    for t in rynok["bumagi"]:
        d = isp.v_dni(rynok["bary"][t], poz[t]).copy()
        d.insert(0, "ticker", t)
        chasti.append(d)
    dni = pd.concat(chasti, ignore_index=True)[KOLONKI_DNEJ].sort_values(["ticker", "den"], kind="stable").reset_index(drop=True)
    if len(sdelki):
        sdelki = sdelki.sort_values(["vhod", "ticker"], kind="stable").reset_index(drop=True)
    else:
        sdelki = _pustye_sdelki()
    pozicii = None
    if s_poziciyami:
        pozicii = pd.concat([pd.DataFrame({"ticker": t, "vremya": rynok["bary"][t]["vremya"].to_numpy(), "poz": poz[t]})
                             for t in rynok["bumagi"]], ignore_index=True)
    if "vynuzhdennyh_perenosov" not in dop:  # у портфеля — сумма по участникам (каждый по своему `vremya_vyhoda`)
        dop["vynuzhdennyh_perenosov"] = _vynuzhdennye(sdelki, op["vremya_vyhoda"] if op["derzhat_dnej"] else None)
    sluzhebnoe = {"vynuzhdennyh_perenosov": dop.pop("vynuzhdennyh_perenosov"), "sekund": time.perf_counter() - t0, **dop}
    if tablica is not None:
        sluzhebnoe["otbor_bumag"] = tablica  # для проверяющего; в файлы открытия не пишется
    return {
        "hash": var.hash_opisaniya(opisanie), "strategiya": op["strategiya"], "klyuch_rynka": rynok["klyuch"],
        "sluzhebnoe": sluzhebnoe, "dni": dni, "sdelki": sdelki, "pozicii": pozicii,
    }
