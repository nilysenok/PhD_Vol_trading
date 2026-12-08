"""K13: описание варианта (пара правил S1 + S2). Неизменяемые структуры, чтение из JSON карточки, проверка допустимых значений.
Карточка — `docs/plany/kontr/pravila/varianty/<id>.json`: {"id", "opisanie", "semejstvo", "ogovorka", "S1": {...}, "S2": {...}}.
Точные определения каждого поля — `docs/plany/kontr/pravila/DVIZHOK.md`; допустимые значения — `DOPUSTIMO` ниже (`opisanie_poley()`).
Неизвестный ключ, неверный тип или значение вне допуска — `VariantOshibka` (молчаливых умолчаний для лишних ключей нет).
"""
import hashlib, itertools, json
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Optional, Union, get_args, get_origin, get_type_hints

from . import ibs as ib, impuls as ip, limit as lm, lozhnyj_proboj as lp, nedelya, nochnoj as nj, obem_z as oz, oborot as ob, polosa_chas as pc, polosa_den as pdn, proverka_k21, rang as rg, razryv_div as rd, razryv_otkr as ro, shirota as sh, shok as sk, sobytie as sb, variant_proverki as vp, ves as vs, vnutridnevnye as vnu, zapret_korotkih as zk

TF = ("10m", "1h", "4h", "1d")
TF_MIN = {"10m": 10, "1h": 60, "4h": 240, "1d": 1440, **nedelya.TF_MIN_NED}      # "1w" (K24) — только tf_signala; в TF его нет, поэтому tf_vhoda, trend.tf, rynok.tf = 1w — ошибка
SESSII = ("osnovnaya", "vse")
NAPRAVLENIYA = ("obe", "dlinnye", "korotkie")      # K47: korotkie — только при блоке razryv_otkr (`variant_proverki.proverit_dop`)
TREND = ("net", "po_trendu", "bez_trenda")
RYNOK = ("net", "vyshe", "nizhe")
SREDNYAYA = ("z", "peresechenie", "doliya", "net")
SILA = ("z", "vyhod")
BAZA = ("cena", "otnositelno_indeksa", *proverka_k21.novye_bazy.BAZY)       # K21, K23
DEN = ("fajl", "osnovnaya")
PARAMETRY = ("postoyannye", "odni_na_vse", "svoi")
KRITERIJ = ("sharpe", "summa")
MAX_SETKA, MAX_ANSAMBL = 200, 50
BUMAGI = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER",
          "TATN", "VTBR")      # 17 бумаг диссертации, порядок как в strategies_walkforward.TICKERS; при равной силе сигнала раньше — выше


class VariantOshibka(ValueError): pass


@dataclass(frozen=True)
class Vhod:
    okno: int = 20
    porog: float = 2.0
    razvorot: bool = False
    baza: str = "cena"
    beta_okno: int = proverka_k21.BETA_OKNO     # K21
    gruppy: str = ""                            # K21


@dataclass(frozen=True)
class Trend:
    rezhim: str = "net"
    tf: str = "1d"
    okno: int = 50
    naklon: bool = False
    adx_okno: int = 14
    adx_porog: float = 25.0


@dataclass(frozen=True)
class Doli:
    okno: int
    doli: float


@dataclass(frozen=True)
class Oborot:
    okno: int
    min_rub: float


@dataclass(frozen=True)
class Obem:
    min_obem: Optional[Doli] = None
    max_obem: Optional[Doli] = None
    oborot: Optional[Oborot] = None


@dataclass(frozen=True)
class Rynok:
    rezhim: str = "net"
    tf: str = "1d"
    okno: int = 50


@dataclass(frozen=True)
class Seriya:
    n: int
    k: int


@dataclass(frozen=True)
class CenaZ:
    okno: int
    porog: float


@dataclass(frozen=True)
class Dop:
    rezhim_vol_max: Optional[float] = None
    rezhim_vol_min: Optional[float] = None
    serija: Optional[Seriya] = None
    cena_z: Optional[CenaZ] = None              # K21
    obem_z: Optional[oz.ObemZ] = None           # K35: в хэш при null не входит
    ibs: Optional[ib.Ibs] = None                # K36: в хэш при null не входит
    shirota: Optional[sh.Shirota] = None        # K36: в хэш при null не входит
    sobytie: Optional[sb.Sobytie] = None        # K37: в хэш при null не входит


@dataclass(frozen=True)
class Srednyaya:
    tip: str = "z"
    z: float = 0.5
    doliya: float = 1.0


@dataclass(frozen=True)
class Chast:
    doliya: float
    uroven_atr: float


@dataclass(frozen=True)
class Vyhod:
    srednyaya: Srednyaya = field(default_factory=Srednyaya)
    max_bar: Optional[int] = None
    stop_atr: Optional[float] = None
    cel_atr: Optional[float] = None
    atr_okno: int = 14
    pauza: int = 0
    chastichnyj: Optional[Chast] = None


@dataclass(frozen=True)
class Pribylnost:
    okno_let: int = 2
    min_summa: float = 0.0


@dataclass(frozen=True)
class Otbor:
    n_sil: Optional[int] = None
    sila: str = "z"
    pribylnost: Optional[Pribylnost] = None
    oborot: Optional[ob.Oborot] = None          # K38: null | отбор по рангу оборота (`oborot.py`); в хэш при null не входит


@dataclass(frozen=True)
class Parametry:
    rezhim: str = "postoyannye"
    setka: dict = field(default_factory=dict)
    kriterij: str = "sharpe"
    okno_let: int = 2


@dataclass(frozen=True)
class Pravila:
    """Правила одной стратегии (S1: z-оценка, S2: полоса Боллинджера)."""
    tf_signala: str = "1d"
    tf_vhoda: str = "1d"
    sessii: str = "osnovnaya"
    napravleniya: str = "obe"
    vhod: Vhod = field(default_factory=Vhod)
    trend: Trend = field(default_factory=Trend)
    obem: Obem = field(default_factory=Obem)
    rynok: Rynok = field(default_factory=Rynok)
    dop: Dop = field(default_factory=Dop)
    vyhod: Vyhod = field(default_factory=Vyhod)
    otbor: Otbor = field(default_factory=Otbor)
    parametry: Parametry = field(default_factory=Parametry)
    ansambl: Optional[dict] = None          # K18: null | {«путь числового поля»: [значения]} — усреднение по декартову произведению (до 50 членов)
    rang: Optional[rg.Rang] = None          # K25: null | раз в неделю N худших из 17 (`rang.py`); в хэш при null не входит
    razryv_div: Optional[rd.Razryv] = None  # K27: null | закрытие дивидендного разрыва (`razryv_div.py`); в хэш при null не входит
    nochnoj: Optional[nj.Nochnoj] = None    # K28: null | ночной возврат, 10-минутные бары (`nochnoj.py`); в хэш при null не входит
    razryv_otkr: Optional[ro.RazryvOtkr] = None  # K28: null | разрыв на открытии (`razryv_otkr.py`); в хэш при null не входит
    impuls: Optional[ip.Impuls] = None      # K35: null | импульс первых часов (`impuls.py`); в хэш при null не входит
    lozhnyj_proboj: Optional[lp.LozhnyjProboj] = None  # K35: null | ложный пробой уровня (`lozhnyj_proboj.py`); в хэш при null не входит
    shok: Optional[sk.Shok] = None          # K46: null | выброс 10-минутного бара (`shok.py`); в хэш при null не входит
    polosa_chas: Optional[pc.PolosaChas] = None  # K54: null | одиночный выход за часовую полосу (`polosa_chas.py`); в хэш при null не входит
    polosa_den: Optional[pdn.PolosaDen] = None   # K54: null | одиночный выход за дневную полосу (`polosa_den.py`); в хэш при null не входит
    vhod_limit: Optional[lm.VhodLimit] = None  # K37: null | лимитный вход дневного автомата (`limit.py`); в хэш при null не входит
    ves: Optional[vs.Ves] = None            # K39: null | размер сделки в mnozhitel раз больше рукава 1/17 (`ves.py`); в хэш при null не входит
    maks_pozicij: Optional[int] = None      # K41: null | не больше стольких открытых сделок стратегии (дневные варианты, `maks_pozicij.py`); в хэш при null не входит


@dataclass(frozen=True)
class Variant:
    id: str
    S1: Pravila
    S2: Pravila
    opisanie: str = ""
    semejstvo: str = ""
    ogovorka: str = ""
    dividendy: bool = False
    den: str = "fajl"          # K17: "fajl" — дневной бар файла диссертации; "osnovnaya" — из 10-минуток основной сессии (бумага и индекс)


DOPUSTIMO = {
    "tf_signala": "10m | 1h | 4h | 1d | 1w (K24, только при tf_vhoda = 1d) — таймфрейм, на котором считаются z/полоса и фильтры сигнала",
    "tf_vhoda": "10m | 1h | 4h | 1d, не старше tf_signala — таймфрейм входа/выхода/стопов",
    "sessii": "osnovnaya | vse — бары только основной сессии либо все (для 1d не действует)",
    "napravleniya": "obe | dlinnye | korotkie (K47: только при блоке razryv_otkr — убирает длинные)",
    "vhod.okno": "целое 2..500 — окно средней и σ (баров tf_signala)",
    "vhod.porog": "число > 0, <= 6 — S1: порог |z|; S2: k полосы (средняя ± k·σ)",
    "vhod.razvorot": "true | false — вход только после бара входа, закрывшегося в сторону средней",
    "vhod.baza": "cena | otnositelno_indeksa — z/полоса по цене бумаги либо по x = ln C бумаги − ln C индекса МосБиржи (K16); K21: ostatok_beta | "
                 "otnositelno_gruppy | dohodnost | dohodnost_otn (поля — `KARTOCHKA_8.md`, «Определения новых полей»)",
    "trend.rezhim": "net | po_trendu | bez_trenda",
    "trend.tf": "tf не младше tf_vhoda — таймфрейм фильтра тренда",
    "trend.okno": "целое 2..500 — окно длинной средней (баров trend.tf)",
    "trend.naklon": "true | false — требовать наклон длинной средней в ту же сторону",
    "trend.adx_okno": "целое 2..100",
    "trend.adx_porog": "число 0..100 — «нет тренда», если ADX < порога",
    "obem.min_obem.okno": "целое 2..500 (или весь блок null)",
    "obem.min_obem.doli": "число 0..10 — объём бара >= доли · SMA объёма",
    "obem.max_obem.okno": "целое 2..500 (или весь блок null)",
    "obem.max_obem.doli": "число 0..10 — объём бара < доли · SMA объёма (истощение)",
    "obem.oborot.okno": "целое 2..500 (или весь блок null)",
    "obem.oborot.min_rub": "число > 0 — средний оборот бара (close·volume) за окно не ниже, руб.",
    "rynok.rezhim": "net | vyshe | nizhe — индекс выше / ниже своей средней",
    "rynok.tf": "tf не младше tf_vhoda",
    "rynok.okno": "целое 2..500",
    "dop.rezhim_vol_max": "число > 0 или null — ATR14/SMA50(ATR14) строго меньше",
    "dop.rezhim_vol_min": "число > 0 или null — ATR14/SMA50(ATR14) строго больше значения (K16; зеркало rezhim_vol_max)",
    "dop.serija.n": "целое 2..20 (или весь блок null)",
    "dop.serija.k": "целое 1..n — для длинной входа >= k красных из n последних баров, для короткой >= k зелёных",
    "vyhod.srednyaya.tip": "z | peresechenie | doliya | net",
    "vyhod.srednyaya.z": "число > 0 — для tip=z: выход при |z| < z",
    "vyhod.srednyaya.doliya": "число (0,1] — для tip=doliya: выход, когда пройдена эта доля отклонения z до средней",
    "vyhod.max_bar": "целое >= 1 или null — выход по времени (баров tf_vhoda)",
    "vyhod.stop_atr": "число > 0 или null — стоп в долях ATR",
    "vyhod.cel_atr": "число > 0 или null — цель в долях ATR",
    "vyhod.atr_okno": "целое 2..100 — окно ATR (баров tf_vhoda)",
    "vyhod.pauza": "целое >= 0 — баров паузы после стопа",
    "vyhod.chastichnyj.doliya": "число (0,1) или весь блок null — доля позиции, закрываемая на первом уровне",
    "vyhod.chastichnyj.uroven_atr": "число > 0, меньше cel_atr — первый уровень в долях ATR",
    "otbor.n_sil": "целое 1..16 или null — торгуют только N бумаг с самым сильным сигналом",
    "otbor.sila": "z | vyhod — |z| либо глубина выхода за порог/полосу в σ",
    "otbor.pribylnost.okno_let": "целое 1..10 (или весь блок null) — окно отбора по прошлому, лет",
    "otbor.pribylnost.min_summa": "число — сумма net на окне строго больше",
    "parametry.rezhim": "postoyannye | odni_na_vse | svoi",
    "parametry.setka": "объект «путь поля: список чисел»; пуст при postoyannye; не более 200 комбинаций",
    "parametry.kriterij": "sharpe | summa — критерий выбора комбинации на окне",
    "parametry.okno_let": "целое 1..10 — окно выбора параметров, лет",
    "ansambl": "null или объект «путь числового поля: непустой список чисел» (те же пути, что в parametry.setka); не более 50 членов (произведение длин); "
               "несовместим с parametry.rezhim не postoyannye, otbor.n_sil и otbor.pribylnost (K18)",
}
DOPUSTIMO.update({**proverka_k21.DOPUSTIMO, **rg.DOPUSTIMO, **rd.DOPUSTIMO, **nj.DOPUSTIMO, **ro.DOPUSTIMO, **ip.DOPUSTIMO, **lp.DOPUSTIMO, **oz.DOPUSTIMO, **ob.DOPUSTIMO,**ib.DOPUSTIMO, **sh.DOPUSTIMO, **sk.DOPUSTIMO, **pc.DOPUSTIMO, **pdn.DOPUSTIMO, **vp.DOPUSTIMO})


def _znach(tip, v, put):
    if get_origin(tip) is Union:
        arg = [a for a in get_args(tip) if a is not type(None)][0]
        return None if v is None else _znach(arg, v, put)
    if is_dataclass(tip):
        return _sobrat(tip, v, put)
    if tip in (dict, tuple):                    # K60: `tuple` — список JSON (`razryv_otkr.bez_bumag`; хэшируемый набор правил; элементы проверяет поле)
        if not isinstance(v, dict if tip is dict else list):
            raise VariantOshibka(f"{put}: ожидался {'объект' if tip is dict else 'список'}")
        return tip(v)
    if tip is bool:
        if not isinstance(v, bool):
            raise VariantOshibka(f"{put}: ожидалось true/false, получено {v!r}")
        return v
    if tip is int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise VariantOshibka(f"{put}: ожидалось целое, получено {v!r}")
        return v
    if tip is float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise VariantOshibka(f"{put}: ожидалось число, получено {v!r}")
        return float(v)
    if tip is str:
        if not isinstance(v, str):
            raise VariantOshibka(f"{put}: ожидалась строка, получено {v!r}")
        return v
    raise VariantOshibka(f"{put}: тип {tip}")


def _sobrat(cls, d, put):
    if not isinstance(d, dict):
        raise VariantOshibka(f"{put}: ожидался объект")
    imena = {f.name for f in fields(cls)}
    lishnie = sorted(set(d) - imena)
    if lishnie:
        raise VariantOshibka(f"{put}: неизвестные ключи {lishnie}")
    hints = get_type_hints(cls)
    kw = {k: _znach(hints[k], v, f"{put}.{k}") for k, v in d.items()}
    try:
        return cls(**kw)
    except TypeError as e:
        raise VariantOshibka(f"{put}: {e}") from None


def _v(usl, msg):
    if not usl:
        raise VariantOshibka(msg)


def _tf(x, put):
    _v(x in TF, f"{put}: {x!r} не из {TF}")


def _okno(x, lo, hi, put):
    _v(lo <= x <= hi, f"{put}: {x} вне {lo}..{hi}")


def proverit(p, imya="S"):
    """Проверка допустимых значений одного набора правил."""
    _v(p.tf_signala in TF + nedelya.TF_NED, f"{imya}.tf_signala: {p.tf_signala!r} не из {TF + nedelya.TF_NED}")
    _tf(p.tf_vhoda, f"{imya}.tf_vhoda")
    nedelya.proverit(p, imya, _v)
    rg.proverit(p, imya, _v), rd.proverit(p, imya, _v), nj.proverit(p, imya, _v), ro.proverit(p, imya, _v), ip.proverit(p, imya, _v), lp.proverit(p, imya, _v), oz.proverit(p, imya, _v), ob.proverit(p, imya, _v), sk.proverit(p, imya, _v), pc.proverit(p, imya, _v), pdn.proverit(p, imya, _v)
    _v(TF_MIN[p.tf_vhoda] <= TF_MIN[p.tf_signala], f"{imya}: tf_vhoda старше tf_signala")
    _v(p.sessii in SESSII, f"{imya}.sessii: {p.sessii!r}")
    _v(p.napravleniya in NAPRAVLENIYA, f"{imya}.napravleniya: {p.napravleniya!r}")
    _okno(p.vhod.okno, 2, 500, f"{imya}.vhod.okno")
    _v(0 < p.vhod.porog <= 6, f"{imya}.vhod.porog: {p.vhod.porog}")
    _v(p.vhod.baza in BAZA, f"{imya}.vhod.baza: {p.vhod.baza!r}")
    proverka_k21.proverit(p, imya, _v)
    t = p.trend
    _v(t.rezhim in TREND, f"{imya}.trend.rezhim: {t.rezhim!r}")
    _tf(t.tf, f"{imya}.trend.tf")
    _v(TF_MIN[t.tf] >= TF_MIN[p.tf_vhoda], f"{imya}.trend.tf младше tf_vhoda")
    _okno(t.okno, 2, 500, f"{imya}.trend.okno")
    _okno(t.adx_okno, 2, 100, f"{imya}.trend.adx_okno")
    _v(0 <= t.adx_porog <= 100, f"{imya}.trend.adx_porog")
    for nm, b in (("min_obem", p.obem.min_obem), ("max_obem", p.obem.max_obem)):
        if b is not None:
            _okno(b.okno, 2, 500, f"{imya}.obem.{nm}.okno")
            _v(0 <= b.doli <= 10, f"{imya}.obem.{nm}.doli")
    if p.obem.oborot is not None:
        _okno(p.obem.oborot.okno, 2, 500, f"{imya}.obem.oborot.okno")
        _v(p.obem.oborot.min_rub > 0, f"{imya}.obem.oborot.min_rub")
    r = p.rynok
    _v(r.rezhim in RYNOK, f"{imya}.rynok.rezhim: {r.rezhim!r}")
    _tf(r.tf, f"{imya}.rynok.tf")
    _v(TF_MIN[r.tf] >= TF_MIN[p.tf_vhoda], f"{imya}.rynok.tf младше tf_vhoda")
    _okno(r.okno, 2, 500, f"{imya}.rynok.okno")
    vp.proverit_dop(p, imya, _v)        # K36: допуски dop.* (rezhim_vol_*, serija, ibs, shirota) — в `variant_proverki.py`
    y = p.vyhod
    _v(y.srednyaya.tip in SREDNYAYA, f"{imya}.vyhod.srednyaya.tip: {y.srednyaya.tip!r}")
    _v(y.srednyaya.z > 0, f"{imya}.vyhod.srednyaya.z")
    _v(0 < y.srednyaya.doliya <= 1, f"{imya}.vyhod.srednyaya.doliya")
    _v(y.max_bar is None or y.max_bar >= 1, f"{imya}.vyhod.max_bar")
    _v(y.stop_atr is None or y.stop_atr > 0, f"{imya}.vyhod.stop_atr")
    _v(y.cel_atr is None or y.cel_atr > 0, f"{imya}.vyhod.cel_atr")
    _okno(y.atr_okno, 2, 100, f"{imya}.vyhod.atr_okno")
    _v(y.pauza >= 0, f"{imya}.vyhod.pauza")
    _v(any(getattr(p, b) is not None for b in vnu.BLOKI) or y.srednyaya.tip != "net" or y.max_bar or y.stop_atr or y.cel_atr, f"{imya}.vyhod: нет ни одного выхода")      # K25: при rang выход — отбор
    if y.chastichnyj is not None:
        _v(0 < y.chastichnyj.doliya < 1, f"{imya}.vyhod.chastichnyj.doliya")
        _v(y.chastichnyj.uroven_atr > 0, f"{imya}.vyhod.chastichnyj.uroven_atr")
        _v(y.cel_atr is None or y.chastichnyj.uroven_atr < y.cel_atr, f"{imya}: первый уровень не ниже цели")
    o = p.otbor
    _v(o.n_sil is None or 1 <= o.n_sil <= 16, f"{imya}.otbor.n_sil")
    _v(o.sila in SILA, f"{imya}.otbor.sila: {o.sila!r}")
    if o.pribylnost is not None:
        _okno(o.pribylnost.okno_let, 1, 10, f"{imya}.otbor.pribylnost.okno_let")
    q = p.parametry
    _v(q.rezhim in PARAMETRY, f"{imya}.parametry.rezhim: {q.rezhim!r}")
    _v(q.kriterij in KRITERIJ, f"{imya}.parametry.kriterij: {q.kriterij!r}")
    _okno(q.okno_let, 1, 10, f"{imya}.parametry.okno_let")
    if q.rezhim == "postoyannye":
        _v(not q.setka, f"{imya}.parametry.setka должна быть пуста при postoyannye")
    else:
        _v(q.setka, f"{imya}.parametry.setka пуста при rezhim={q.rezhim}")
        n = 1
        for put, vals in q.setka.items():
            _v(isinstance(vals, list) and vals, f"{imya}.parametry.setka[{put}]: непустой список")
            _v(all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals), f"{imya}.parametry.setka[{put}]: числа")
            n *= len(vals)
        _v(n <= MAX_SETKA, f"{imya}.parametry.setka: {n} комбинаций > {MAX_SETKA}")
        for kombinaciya in komplekty(q):
            proverit(replace(primenit(p, kombinaciya), parametry=Parametry()), imya)
    if p.ansambl is not None:
        a = p.ansambl
        _v(a, f"{imya}.ansambl: пустой объект (для «без ансамбля» — null)")
        n = 1
        for put, vals in a.items():
            _v(isinstance(vals, list) and vals, f"{imya}.ansambl[{put}]: непустой список")
            _v(all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals), f"{imya}.ansambl[{put}]: числа")
            n *= len(vals)
        _v(n <= MAX_ANSAMBL, f"{imya}.ansambl: {n} членов > {MAX_ANSAMBL}")
        _v(q.rezhim == "postoyannye", f"{imya}.ansambl несовместим с parametry.rezhim={q.rezhim}")
        _v(o.n_sil is None, f"{imya}.ansambl несовместим с otbor.n_sil")
        _v(o.pribylnost is None, f"{imya}.ansambl несовместим с otbor.pribylnost")
        for chlen in chleny(p):
            proverit(chlen, imya)
    return p


def chleny(p):
    """K18: наборы правил членов ансамбля (без поля ansambl) в детерминированном порядке (ключи по алфавиту, значения как в карточке).
    Набор без ансамбля — один член, он сам."""
    if p.ansambl is None:
        return [p]
    bez = replace(p, ansambl=None)
    klyuchi = sorted(p.ansambl)
    return [primenit(bez, dict(zip(klyuchi, c))) for c in itertools.product(*(p.ansambl[k] for k in klyuchi))]


def primenit(p, znacheniya):
    """Новый набор правил с подставленными значениями {«a.b.c»: число}. Тип значения приводится к типу поля."""
    for put, v in znacheniya.items():
        p = _zamena(p, put.split("."), v, put)
    return p


def _zamena(obj, chasti, v, put):
    imya = chasti[0]
    tek = getattr(obj, imya, None) if hasattr(obj, imya) else None
    if not hasattr(obj, imya):
        raise VariantOshibka(f"setka: нет поля {put}")
    if len(chasti) == 1:
        tip = get_type_hints(type(obj))[imya]
        if get_origin(tip) is Union:
            tip = [a for a in get_args(tip) if a is not type(None)][0]
        if tip not in (int, float):
            raise VariantOshibka(f"setka: поле {put} не числовое")
        if tip is int and not float(v).is_integer():
            raise VariantOshibka(f"setka: поле {put} целое, получено {v!r}")
        return replace(obj, **{imya: int(v) if tip is int else float(v)})
    if tek is None:
        raise VariantOshibka(f"setka: блок {put.rsplit('.', 1)[0]} равен null")
    return replace(obj, **{imya: _zamena(tek, chasti[1:], v, put)})


def komplekty(q):
    """Все комбинации сетки в детерминированном порядке (ключи по алфавиту, значения как в карточке): список словарей."""
    klyuchi = sorted(q.setka)
    return [dict(zip(klyuchi, c)) for c in itertools.product(*(q.setka[k] for k in klyuchi))]


def iz_slovarya(d):
    if not isinstance(d, dict):
        raise VariantOshibka("карточка: ожидался объект")
    lishnie = sorted(set(d) - {"id", "opisanie", "semejstvo", "ogovorka", "S1", "S2", "dividendy", "den"})
    if lishnie:
        raise VariantOshibka(f"карточка: неизвестные ключи {lishnie}")
    for k in ("id", "S1", "S2"):
        if k not in d:
            raise VariantOshibka(f"карточка: нет ключа {k}")
    _v(isinstance(d["id"], str) and d["id"].replace("_", "").replace("-", "").isalnum(), "карточка: id — буквы, цифры, _ и -")
    v = Variant(id=d["id"], S1=_sobrat(Pravila, d["S1"], "S1"), S2=_sobrat(Pravila, d["S2"], "S2"),
                opisanie=str(d.get("opisanie", "")), semejstvo=str(d.get("semejstvo", "")), ogovorka=str(d.get("ogovorka", "")),
                dividendy=_znach(bool, d.get("dividendy", False), "карточка.dividendy"), den=_znach(str, d.get("den", "fajl"), "карточка.den"))
    _v(v.den in DEN, f"карточка.den: {v.den!r} не из {DEN}")
    proverit(v.S1, "S1"), proverit(v.S2, "S2"), vnu.proverit_den(v, _v), vp.proverit_variant(v, _v)
    return v


def zagruzit(path):
    return iz_slovarya(json.loads(Path(path).read_text(encoding="utf-8")))


def v_slovar(v):
    d = asdict(v)       # K25: `rang = null` в описание не входит; K35–K41: новые поля = null тоже не входят (`variant_proverki.ochistit`)
    return vp.ochistit({**d, **{s: {k: x for k, x in d[s].items() if k not in vnu.BLOKI or x is not None} for s in ("S1", "S2")}})


def _bez_novyh_umolchanij(d):
    """K16, K17: поля, добавленные после кругов 1–2, при значении по умолчанию не входят в хэш — хэши прежних вариантов не меняются."""
    d = json.loads(json.dumps(d))
    for sid in ("S1", "S2"):
        if d[sid]["vhod"].get("baza") == "cena":
            del d[sid]["vhod"]["baza"]
        if d[sid]["dop"].get("rezhim_vol_min") is None: d[sid]["dop"].pop("rezhim_vol_min", None)
        if d[sid]["dop"].get("cena_z") is None: d[sid]["dop"].pop("cena_z", None)                 # K21
        if d[sid]["vhod"].get("beta_okno") == proverka_k21.BETA_OKNO:
            del d[sid]["vhod"]["beta_okno"]
        if not d[sid]["vhod"].get("gruppy"):
            d[sid]["vhod"].pop("gruppy", None)
        if d[sid].get("ansambl") is None:           # K18
            d[sid].pop("ansambl", None)
    if d.get("dividendy") is False: del d["dividendy"]
    if d.get("den") == "fajl": del d["den"]         # K17
    return d


def hesh(v):
    """sha256 описания (канонический JSON) — для ключей кэша и записи в отчёты. Поля K16 со значением по умолчанию в хэш не входят."""
    return hashlib.sha256(json.dumps(vp.s_faylom(v, zk.s_faylom(v, _bez_novyh_umolchanij(v_slovar(v)))), sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()      # K48: + хэш файла фактов при zapret_korotkih


def puti(cls=Pravila, prefiks=""):
    """Все листовые пути полей набора правил (для описания и проверки полноты документа)."""
    out = []
    hints = get_type_hints(cls)
    for f in fields(cls):
        tip = hints[f.name]
        if get_origin(tip) is Union:
            tip = [a for a in get_args(tip) if a is not type(None)][0]
        put = prefiks + f.name
        if is_dataclass(tip):
            out += puti(tip, put + ".")
        else:
            out.append(put)
    return out


def opisanie_poley():
    """[(путь, допустимые значения)] по всем полям набора правил; нехватка описания — ошибка."""
    net = [p for p in puti() if p not in DOPUSTIMO]
    if net:
        raise VariantOshibka(f"нет описания полей: {net}")
    return [(p, DOPUSTIMO[p]) for p in puti()]
