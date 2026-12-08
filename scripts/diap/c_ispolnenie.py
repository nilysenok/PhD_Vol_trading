"""Ц2а: ядро позиций и исполнение (контракт C_KONTRAKT.md, раздел 3; стыки 17-19, задание C1_C2_C3_dvizhok.md).

pozicii(rynok, op, sobytiya_po_bumagam, zapret=None, granicy=None) -> (poz_po_bumagam, sdelki)
v_dni(bary, poz, komissiya=0.0005) -> DataFrame den, net, eksp, vhody, oborot, komissiya
chislo_vynuzhdennyh(sdelki) -> int (sluzhebnoe.vynuzhdennyh_perenosov)

Исполнение строго по открытию следующего бара бумаги: poz[t] = plan[t-1], poz первого бара = 0.
Ядро — один njit-проход по общей сетке времени (`setka`), без циклов Python по барам.
Решения на закрытии бара: сначала выходы, затем входы (по убыванию sila, при равенстве — алфавит), top_n.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

import c_propuski as PR
from c_variant import UROVNI, minuty, normalizovat

KOMISSIYA = 0.0005
NALOG_K = 0.87  # дивиденд длинной — после налога 13 %; короткая платит полный
N_BUMAG = 17
PRICHINY = np.array(["", "vremya", "stop", "cel", "uroven", "maks_barov", "protiv", "period", "predel_dnya"])  # Ц13в: девятая, код 8 (ДОП4 раздел 4; ставит c_predel_dnya)
PRICHINY_VSE = np.append(PRICHINY, ["rost", "plyus"])  # Ц32а: десятая, код 9 (ДОП7; ставит c_vyhod_rost); Ц65а: одиннадцатая, код 10 (ДОП9; ставит c_vyhod_plyus); PRICHINY (9) не меняется — его длину проверяют прежние тесты
REZHIM_KOD = {("S5", "otskok"): 0, ("S5", "proboj"): 1, ("S6", "otskok"): 2, ("S6", "proboj"): 3}
CUR, PLAN, ENT, EATR, NB, IUR, VYS, EDN, OTL, ODN, LATE = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10  # столбцы состояния бумаги `st` (EDN — номер дня
# входа у бумаги; OTL — вход отложен до `vhod_s`, ODN — номер дня события отложенного входа; LATE — момент выхода `derzhat_dnej` уже прошёл
# к бару входа: решение о выходе по времени — на закрытии бара входа, ДОП3 раздел 9)
BOL = 1 << 60


class OshibkaYadra(RuntimeError):
    """Нарушен инвариант ядра (плечо: Σ|poz|/17 > 1)."""


@njit(cache=True)
def _uroven(mode, idx, side, iur, cl, lev):
    """Выход «возврат к уровню» (раздел 3, п. 7); NaN — выхода нет."""
    if mode == 0:  # S5 отскок: соседний по имени уровень лестницы S3…R3 (столбцы 0…6) в сторону сделки; NaN — соседа нет
        j = iur + side
        if j < 0 or j > 6:
            return False
        x = lev[idx, j]
        return cl >= x if side > 0 else cl <= x
    if mode == 1:  # S5 пробой: возврат за пробитый уровень
        x = lev[idx, iur]
        return cl < x if side > 0 else cl > x
    x = lev[idx, 0]  # S6: VWAP
    if mode == 2:
        return cl >= x if side > 0 else cl <= x
    return cl < x if side > 0 else cl > x


@njit(cache=True)
def _prichina(par, idx, side, ent, eatr, nb, iur, edn, late, c, lev, chas, dva, dvb, napr_syr, gran):
    """Первая сработавшая причина выхода на закрытии бара idx (порядок раздела 3, п. 6); 0 — нет.
    `derzhat_dnej` (par[8], раздел 8 контракта): решение на баре, после которого исполняется выход в день входа + k
    (`dva` — бар перед первым баром ≥ vremya_vyhoda этого дня, `dvb` — последний бар дня без такого бара); причина — vremya."""
    cl = c[idx]
    if par[2] == 0.0 and chas[idx]:
        return 1
    if par[8] > 0.0 and (late != 0.0 or dva[idx] == edn + par[8] or dvb[idx] == edn + par[8]):
        return 1
    if side > 0:
        if cl <= ent - par[4] * eatr:
            return 2
        if cl >= ent + par[5] * eatr:
            return 3
    else:
        if cl >= ent + par[4] * eatr:
            return 2
        if cl <= ent - par[5] * eatr:
            return 3
    if par[1] != 0.0 and _uroven(par[0], idx, side, iur, cl, lev):
        return 4
    if par[3] > 0.0 and nb >= par[3]:
        return 5
    if napr_syr[idx] == -side:
        return 6
    if gran[idx]:
        return 7
    return 0


@njit(cache=True)
def _sled(k, off, ptr, isetki, aktiv):
    """Момент сетки следующего бара бумаги k (после текущего, если он есть сейчас)."""
    j = off[k] + ptr[k] + (1 if aktiv[k] else 0)
    return isetki[j] if j < off[k + 1] else BOL


@njit(cache=True)
def _zanyato(k, st, off, ptr, isetki, aktiv):
    """Сколько других бумаг держат или будут держать позицию к моменту исполнения входа бумаги k.
    Занятое место не отдаётся: бумага с позицией или планом входа занята; вышедшая освобождает место,
    только если её выход исполняется не позже входа k (иначе на миг было бы больше мест, чем top_n)."""
    sk = _sled(k, off, ptr, isetki, aktiv)
    chislo = 0
    for a in range(st.shape[0]):
        if a == k:
            continue
        if st[a, PLAN] != 0.0:
            chislo += 1
        elif st[a, CUR] != 0.0 and _sled(a, off, ptr, isetki, aktiv) > sk:
            chislo += 1
    return chislo


@njit(cache=True)
def _ispolnit(t, st, off, ptr, isetki, aktiv, o, atr, dn, mn, par, poz):
    """Исполнение по открытию баров момента t: poz = план с прошлого бара. Возвращает Σ|позиций|.
    `vhod_s` (vs > 0, раздел 8а контракта): отложенный вход (OTL) ждёт — poz = 0, место занято планом — на барах дня события
    с началом раньше vs; исполняется по открытию первого бара с началом ≥ vs либо первого бара следующего дня бумаги."""
    summa = 0.0
    vs = par[9]
    for k in range(st.shape[0]):
        i = off[k] + ptr[k]
        aktiv[k] = i < off[k + 1] and isetki[i] == t
        if aktiv[k] and not (st[k, OTL] != 0.0 and dn[i] == st[k, ODN] and mn[i] < vs):
            poz[i] = st[k, PLAN]
            if st[k, PLAN] != 0.0 and st[k, CUR] == 0.0:
                st[k, ENT] = o[i]
                st[k, EATR] = atr[i]
                st[k, NB] = 0.0
                st[k, EDN] = st[k, ODN] if st[k, OTL] != 0.0 else dn[i]  # derzhat_dnej — от дня события
                st[k, OTL] = 0.0
                cel_den = st[k, EDN] + par[8]  # день выхода; бар решения (перед первым баром ≥ vremya_vyhoda) уже позади бара входа?
                st[k, LATE] = 1.0 if par[8] > 0.0 and (dn[i] > cel_den or (dn[i] == cel_den and mn[i] >= par[10])) else 0.0
            st[k, CUR] = st[k, PLAN]
        summa += abs(st[k, CUR])
    return summa


@njit(cache=True)
def _vyhody(st, off, ptr, aktiv, par, c, lev, chas, dva, dvb, napr_syr, gran, kod):
    """Решения на закрытии: выходы открытых позиций. Выход на последнем баре ряда не исполним — позиция открыта."""
    for k in range(st.shape[0]):
        st[k, VYS] = 0.0
        if not aktiv[k] or st[k, CUR] == 0.0:
            continue
        i = off[k] + ptr[k]
        st[k, NB] += 1.0
        side = 1 if st[k, CUR] > 0 else -1
        r = _prichina(par, i, side, st[k, ENT], st[k, EATR], st[k, NB], int(st[k, IUR]), st[k, EDN], st[k, LATE],
                      c, lev, chas, dva, dvb, napr_syr, gran)
        if r > 0 and i + 1 < off[k + 1]:
            st[k, PLAN] = 0.0
            kod[i] = r
            st[k, VYS] = 1.0


@njit(cache=True)
def _vhody(st, off, ptr, isetki, aktiv, par, napr, sila, iurov, chas, zapret, kand, ksila, dn, mn):
    """Решения на закрытии: входы свободных бумаг по убыванию sila (равенство — по номеру = алфавиту), top_n.
    `vhod_s` (par[9] > 0): бар t+1 того же дня начинается раньше vhod_s — вход отложен (OTL), место занято с бара t."""
    nk = 0
    for k in range(st.shape[0]):
        if not aktiv[k] or st[k, CUR] != 0.0 or st[k, PLAN] != 0.0 or st[k, VYS] != 0.0:
            continue
        i = off[k] + ptr[k]
        if napr[i] == 0 or zapret[i] or (par[2] == 0.0 and chas[i]) or i + 1 >= off[k + 1]:
            continue
        j = nk
        while j > 0 and ksila[j - 1] < sila[i]:
            kand[j] = kand[j - 1]
            ksila[j] = ksila[j - 1]
            j -= 1
        kand[j] = k
        ksila[j] = sila[i]
        nk += 1
    for m in range(nk):
        k = kand[m]
        i = off[k] + ptr[k]
        if par[6] > 0.0 and _zanyato(k, st, off, ptr, isetki, aktiv) >= par[6]:
            continue
        st[k, PLAN] = par[7] * napr[i]
        st[k, IUR] = iurov[i]
        st[k, OTL] = 1.0 if par[9] > 0.0 and dn[i + 1] == dn[i] and mn[i + 1] < par[9] else 0.0
        st[k, ODN] = dn[i]


@njit(cache=True)
def _yadro(par, T, off, isetki, o, c, atr, lev, napr, napr_syr, sila, iurov, chas, dn, dva, dvb, mn, zapret, gran, n_bum):
    """Проход по сетке времени. Возврат: poz, kod причины выхода на баре решения, код ошибки (0 — нет, иначе t+1)."""
    K = len(off) - 1
    poz = np.zeros(len(o))
    kod = np.zeros(len(o), np.int8)
    st = np.zeros((K, 11))
    ptr = np.zeros(K, np.int64)
    aktiv = np.zeros(K, np.bool_)
    kand = np.zeros(K, np.int64)
    ksila = np.zeros(K)
    for t in range(T):
        summa = _ispolnit(t, st, off, ptr, isetki, aktiv, o, atr, dn, mn, par, poz)
        if summa > n_bum * (1.0 + 1e-9):
            return poz, kod, t + 1
        _vyhody(st, off, ptr, aktiv, par, c, lev, chas, dva, dvb, napr_syr, gran, kod)
        _vhody(st, off, ptr, isetki, aktiv, par, napr, sila, iurov, chas, zapret, kand, ksila, dn, mn)
        for k in range(K):
            if aktiv[k]:
                ptr[k] += 1
    return poz, kod, 0


def _div(b):
    """Дивиденд на баре отсечки (доля цены, c_dividendy); у баров без столбца `div` — нет."""
    return b["div"].to_numpy(np.float64) if "div" in b else None


def _net_bar(open_, close, poz, kom, div=None):
    """Раздел 3, п. 3: g[t] = poz[t-1]·ln(open[t]/close[t-1]) + poz[t]·ln(close[t]/open[t]) + poz[t-1]·k·div[t]; kom[t] = kom·|Δpoz|.
    Дивиденд (DOP3, раздел 1): k = 0,87 у длинной, 1,0 у короткой; линейно, получатель — позиция на закрытии бара перед отсечкой."""
    prev = np.concatenate([[0.0], poz[:-1]])
    pclose = np.concatenate([[np.nan], close[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.where(prev != 0.0, prev * np.log(open_ / pclose), 0.0)
        telo = np.where(poz != 0.0, poz * np.log(close / open_), 0.0)
    if div is not None:
        gap = gap + prev * np.where(prev > 0.0, NALOG_K, 1.0) * div
    return gap + telo, np.abs(poz - prev), prev


def v_dni(bary, poz, komissiya=KOMISSIYA):
    """Свёртка баров одной бумаги в дни её баров (раздел 3, п. 4). eksp = max(среднее |poz| дня, |poz последнего бара до дня|)."""
    kolonki = ["den", "net", "eksp", "vhody", "oborot", "komissiya"]
    poz = np.asarray(poz, dtype=np.float64)
    if len(poz) == 0:
        return pd.DataFrame({k: [] for k in kolonki})
    den = bary["den"].to_numpy()
    g, dp, prev = _net_bar(bary["open"].to_numpy(np.float64), bary["close"].to_numpy(np.float64), poz, 0.0, _div(bary))
    nach = np.flatnonzero(np.concatenate([[True], den[1:] != den[:-1]]))
    chisl = np.diff(np.concatenate([nach, [len(poz)]]))
    apoz = np.abs(poz)
    perenos = np.where(nach > 0, apoz[np.maximum(nach - 1, 0)], 0.0)
    oborot = np.add.reduceat(dp, nach)
    return pd.DataFrame({
        "den": den[nach],
        "net": np.add.reduceat(g, nach) - komissiya * oborot,
        "eksp": np.maximum(np.add.reduceat(apoz, nach) / chisl, perenos),
        "vhody": np.add.reduceat(((poz != 0.0) & (prev == 0.0)).astype(np.int64), nach),
        "oborot": oborot,
        "komissiya": komissiya * oborot,
    })


def _sdelki_bumagi(tk, b, poz, kod):
    """Сделки одной бумаги: серии ненулевой poz; результат = Σ net баров серии, включая бар исполнения выхода."""
    nz = poz != 0.0
    nachala = np.flatnonzero(nz & ~np.concatenate([[False], nz[:-1]]))
    if len(nachala) == 0:
        return None
    n = len(poz)
    konec = np.full(len(nachala), n)
    ends = np.flatnonzero(~nz & np.concatenate([[False], nz[:-1]]))
    konec[:len(ends)] = ends
    zakryta = konec < n
    g, dp, _ = _net_bar(b["open"].to_numpy(np.float64), b["close"].to_numpy(np.float64), poz, KOMISSIYA, _div(b))
    cs = np.concatenate([[0.0], np.cumsum(g - KOMISSIYA * dp)])
    poslednij = np.minimum(konec, n - 1)
    vr, op_ = b["vremya"].to_numpy(), b["open"].to_numpy(np.float64)
    return pd.DataFrame({
        "ticker": tk, "vhod": vr[nachala],
        "vyhod": np.where(zakryta, vr[poslednij], np.datetime64("NaT")),
        "storona": np.where(poz[nachala] > 0, "long", "short"), "ves": np.abs(poz[nachala]),
        "cena_vhoda": op_[nachala], "cena_vyhoda": np.where(zakryta, op_[poslednij], np.nan),
        "barov": konec - nachala, "rezultat": cs[poslednij + 1] - cs[nachala],
        "prichina": np.where(zakryta, PRICHINY_VSE[kod[konec - 1].astype(np.int64)], "otkryta"),
    })


def chislo_vynuzhdennyh(sdelki, vremya_vyhoda=None):
    """Принудительные переносы: выход по времени, исполненный не в день входа (нет бара после vremya_vyhoda).
    При `derzhat_dnej` (передать `vremya_vyhoda`) выход по времени всегда в другой день, поэтому вынужденный —
    только исполненный на баре с началом раньше `vremya_vyhoda` (первый бар следующего дня, раздел 8 контракта)."""
    if len(sdelki) == 0:
        return 0
    inoj_den = sdelki["vyhod"].dt.normalize() != sdelki["vhod"].dt.normalize()
    vynuzhden = (sdelki["prichina"] == "vremya") & inoj_den
    if vremya_vyhoda is not None:
        vr = sdelki["vyhod"].dt
        vynuzhden &= (vr.hour * 60 + vr.minute) < minuty(vremya_vyhoda)
    return int(vynuzhden.sum())


def _parametry(op):
    stop = np.nan if op["stop_atr"] is None else op["stop_atr"]
    cel = np.nan if op["cel_atr"] is None else op["cel_atr"]
    top = 0 if op["top_n"] is None else op["top_n"]
    razmer = op["razmer"] * (1.0 if op["ves"] == "1/17" else N_BUMAG / op["top_n"])  # раздел 8: razmer — после ves
    return np.array([REZHIM_KOD[(op["strategiya"], op["rezhim"])], float(op["vyhod_uroven"]), float(op["perenos"]),
                     0 if op["maks_barov"] is None else op["maks_barov"], stop, cel, top, razmer,
                     0 if op["derzhat_dnej"] is None else op["derzhat_dnej"],
                     float(minuty(op["vhod_s"])) if op.get("vhod_s") else 0.0,  # 0 — без отложенного входа
                     float(minuty(op["vremya_vyhoda"]))], dtype=np.float64)


def _dni_bumagi(b, vyhod_min):
    """Номер дня бумаги (по её дням) и бары решения выхода `derzhat_dnej`: `dva` — номер дня, чей первый бар с началом
    ≥ vremya_vyhoda идёт следом (иначе −1); `dvb` — номер дня, у которого такого бара нет и это его последний бар."""
    den = b["den"].to_numpy()
    vr = b["vremya"]
    pozdno = ((vr.dt.hour * 60 + vr.dt.minute).to_numpy() >= vyhod_min)
    novyj = np.concatenate([[True], den[1:] != den[:-1]])
    dn = np.cumsum(novyj) - 1
    pervyj = pozdno & (novyj | ~np.concatenate([[False], pozdno[:-1]]))  # первый бар дня с началом ≥ vremya_vyhoda
    posledniy = np.concatenate([novyj[1:], [True]])
    est_v_dne = np.add.reduceat(pozdno.astype(np.int64), np.flatnonzero(novyj))[dn] > 0
    dva = np.where(np.concatenate([pervyj[1:], [False]]), np.concatenate([dn[1:], [-1]]), -1)
    dvb = np.where(posledniy & ~est_v_dne, dn, -1)
    return dn.astype(np.int64), dva.astype(np.int64), dvb.astype(np.int64)


def _urovni_bumagi(b, op):
    """S5: лестница из 7 столбцов S3, S2, S1, P, R1, R2, R3. Прежние варианты (klass, день, без S3/R3) — S2…R2 из `rynok` побитно,
    S3 и R3 = NaN; иное — `c_urovni_dop.matrica_urovnej` (стык Ц11г, ленивый импорт)."""
    if op["strategiya"] == "S5":
        if op.get("urovni_vid", "klass") == "klass" and op.get("urovni_period", "den") == "den" \
                and not {"S3", "R3"} & set(op.get("urovni") or ()):
            nan = np.full(len(b), np.nan)
            return np.column_stack([nan] + [b[u].to_numpy(np.float64) for u in UROVNI] + [nan])
        import c_urovni_dop
        return c_urovni_dop.matrica_urovnej(b, op)
    return b["vwap_" + op["vwap"]].to_numpy(np.float64).reshape(-1, 1)


def _stolbec_lestnicy(iur):
    """`i_urovnya` (0…4 — S2…R2, 5 — S3, 6 — R3) -> столбец лестницы: +1 для 0…4, 0 для S3, 6 для R3; −1 (нет) остаётся."""
    iur = np.asarray(iur, np.int64)
    return np.where(iur < 0, iur, np.where(iur <= 4, iur + 1, np.where(iur == 5, 0, 6)))


def _bar_ispolneniya(b, vhod_s):
    """Бар исполнения входа `e(i)` для бара решения i (n — бара нет). e(i) = i+1; при `vhod_s`, если бар i+1 того же дня начинается
    раньше vhod_s, — первый бар дня с началом ≥ vhod_s, иначе первый бар следующего дня бумаги. Общий для запретов дивиденда и пропуска перерыва."""
    n = len(b)
    e = np.minimum(np.arange(n) + 1, n)
    if vhod_s > 0 and n > 0:
        vr, den = b["vremya"], b["den"].to_numpy()
        mn = (vr.dt.hour * 60 + vr.dt.minute).to_numpy()
        nach = np.flatnonzero(np.concatenate([[True], den[1:] != den[:-1]]))
        dn = np.cumsum(np.isin(np.arange(n), nach)) - 1
        konec = np.append(nach[1:], n)
        pervyj = np.minimum.reduceat(np.where(mn >= vhod_s, np.arange(n), n), nach)  # n — такого бара в дне нет
        tsel = np.where(pervyj < n, pervyj, konec)[dn]  # первый бар следующего дня = конец этого
        otlozh = np.append((den[1:] == den[:-1]) & (mn[1:] < vhod_s), False)
        e = np.where(otlozh, tsel, e)
    return e


def _zapret_dividenda(b, vhod_s):
    """Бары решения, чьё исполнение входа (`e(i)`) попадает в день запрета `zapret_div` (DOP3, раздел 1)."""
    if "zapret_div" not in b or len(b) == 0:
        return np.zeros(len(b), bool)
    return np.append(b["zapret_div"].to_numpy(bool), False)[_bar_ispolneniya(b, vhod_s)]


def _zapret_pereryva(b, vhod_s, pered):
    """Бары решения, чьё исполнение входа лежит в дне перед перерывом торгов (ДОП4, раздел 3); `pered` — по дням K или None."""
    if pered is None or len(b) == 0:
        return np.zeros(len(b), bool)
    return PR.zapret_pered_pereryvom(b, pered, _bar_ispolneniya(b, vhod_s))


def _sobrat(rynok, op, sob, zapret, granicy, tickers):
    """Плоские массивы по бумагам (по алфавиту) для ядра."""
    dlina = 60 if op["tf"] == "H1" else 10
    vyhod_min = minuty(op["vremya_vyhoda"])
    vhod_s = minuty(op["vhod_s"]) if op.get("vhod_s") else 0
    g = op.get("propusk_pered_pereryvom")  # ДОП4, раздел 12, п. 2: расписание — общий календарь K = rynok["dni"], не дни бумаги
    pered = None if g is None else PR.pered_pereryvom(rynok["dni"], g)
    chasti ={k: [] for k in ("isetki", "o", "c", "atr", "lev", "napr", "napr_syr", "sila", "iur", "chas", "dn", "dva", "dvb",
                              "mn", "zap", "gran")}
    off = [0]
    for tk in tickers:
        b, s = rynok["bary"][tk], sob.get(tk)
        n = len(b)
        vr = b["vremya"]
        minuta = (vr.dt.hour * 60 + vr.dt.minute).to_numpy()
        den = b["den"].to_numpy()
        posledniy_v_dne = np.concatenate([den[1:] != den[:-1], [True]])  # п. 8: нет бара после vremya_vyhoda
        napr = np.zeros(n, np.int8) if s is None else np.asarray(s["napr"], np.int8)
        dn, dva, dvb = _dni_bumagi(b, vyhod_min)
        for k, v in (("dn", dn), ("dva", dva), ("dvb", dvb), ("mn", minuta.astype(np.int64)), ("isetki", b["i_setki"].to_numpy(np.int64)), ("o", b["open"].to_numpy(np.float64)),
                     ("c", b["close"].to_numpy(np.float64)), ("atr", b["atr"].to_numpy(np.float64)),
                     ("lev", _urovni_bumagi(b, op)), ("napr", napr),
                     ("napr_syr", np.asarray(s.get("napr_syroj", napr) if s is not None else napr, np.int8)),
                     ("sila", np.zeros(n) if s is None else np.asarray(s["sila"], np.float64)),
                     ("iur", np.full(n, -1, np.int64) if s is None else _stolbec_lestnicy(s["i_urovnya"])),
                     ("chas", (minuta + dlina >= vyhod_min) | posledniy_v_dne),
                     ("zap", np.asarray(zapret.get(tk, np.zeros(n, bool)), bool) | _zapret_dividenda(b, vhod_s)
                      | _zapret_pereryva(b, vhod_s, pered)),
                     ("gran", np.asarray(granicy.get(tk, np.zeros(n, bool)), bool))):
            if len(v) != n:
                raise ValueError(f"{tk}: длина массива {k} не равна числу баров")
            chasti[k].append(v)
        off.append(off[-1] + n)
    return np.array(off, np.int64), {k: np.concatenate(v) for k, v in chasti.items()}


def pozicii(rynok, op, sobytiya_po_bumagam, zapret=None, granicy=None):
    """Стык Ц2а-Ц2б: (dict бумага -> poz с открытия бара, DataFrame сделок формата 2.3). Плечо — OshibkaYadra."""
    op = normalizovat(op)
    tickers = sorted(rynok["bary"])
    lishnie = set(sobytiya_po_bumagam) - set(tickers)
    if lishnie:
        raise ValueError(f"события для бумаг, которых нет в rynok: {sorted(lishnie)}")
    off, m = _sobrat(rynok, op, sobytiya_po_bumagam, zapret or {}, granicy or {}, tickers)
    poz, kod, err = _yadro(_parametry(op), len(rynok["setka"]), off, m["isetki"], m["o"], m["c"],
                           m["atr"], m["lev"], m["napr"], m["napr_syr"], m["sila"], m["iur"], m["chas"], m["dn"], m["dva"],
                           m["dvb"], m["mn"], m["zap"], m["gran"], float(N_BUMAG))
    if err:
        raise OshibkaYadra(f"плечо: Σ|poz|/{N_BUMAG} > 1 на моменте сетки {err - 1}")
    poz_d = {tk: poz[off[i]:off[i + 1]].copy() for i, tk in enumerate(tickers)}
    kod_d = {tk: kod[off[i]:off[i + 1]] for i, tk in enumerate(tickers)}
    return poz_d, sdelki_iz_pozicij(rynok["bary"], poz_d, kod_d)


def sdelki_iz_pozicij(bary, poz_d, kod_d):
    """Журнал сделок (раздел 2.3) по позициям `poz_d` и кодам причин выхода `kod_d` (индекс `PRICHINY` на баре решения)."""
    kuski = [k for k in (_sdelki_bumagi(tk, bary[tk], poz_d[tk], kod_d[tk]) for tk in sorted(poz_d)) if k is not None]
    return pd.concat(kuski, ignore_index=True) if kuski else pd.DataFrame(
        {k: [] for k in ("ticker", "vhod", "vyhod", "storona", "ves", "cena_vhoda", "cena_vyhoda", "barov",
                         "rezultat", "prichina")})


def kody_iz_sdelok(b, sdelki_bumagi):
    """Обратное к `sdelki_iz_pozicij`: коды причин выхода по барам решения (бар перед исполнением выхода) одной бумаги."""
    kod = np.zeros(len(b), np.int8)
    zakr = sdelki_bumagi[sdelki_bumagi["vyhod"].notna()]
    ind = b["vremya"].searchsorted(pd.to_datetime(zakr["vyhod"]))
    kod[ind - 1] = [int(np.flatnonzero(PRICHINY_VSE == p)[0]) for p in zakr["prichina"]]
    return kod


if __name__ == "__main__":
    t = pd.date_range("2021-03-01 10:00", periods=3, freq="h")
    bb = pd.DataFrame({"vremya": t, "den": t.normalize(), "open": [100.0, 100.0, 110.0], "close": [100.0, 100.0, 110.0]})
    d = v_dni(bb, np.array([0.0, 1.0, 0.0]))
    assert abs(d["net"].iloc[0] - (np.log(110 / 100) - 2 * KOMISSIYA)) < 1e-12, d
    print("c_ispolnenie: самопроверка пройдена, сумма net", round(float(d["net"].sum()), 6))
