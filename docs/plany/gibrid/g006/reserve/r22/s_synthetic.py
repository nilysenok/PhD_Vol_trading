"""Procedural artificial source: no filenames, Parquet or historical loader."""
from datetime import date

NAMES = tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())


class SyntheticSource:
    kind = 'R22_SYNTHETIC_ONLY'
    names = NAMES

    def __init__(self, physical_stop=None, replace_after=None, zero_date=date(2015, 1, 15)):
        self.physical_stop, self.replace_after = physical_stop, replace_after
        self.zero_date = zero_date
        self.recipe = 'R22 integer periodic artificial RV v2; zero='+zero_date.isoformat()+'; not historical data'
        self.calls = []

    def receive(self, day, asof):
        if not day < asof:
            raise PermissionError('source date must precede query')
        self.calls.append(day)
        if day < date(2014, 11, 1) or day.weekday() >= 5:
            return []
        if self.physical_stop is not None and day >= self.physical_stop:
            return []
        rows = []
        for i, ticker in enumerate(self.names):
            if ticker == 'HYDR' and day == date(2015, 1, 20):
                continue
            value = float((1+i % 3)*(1+(day.toordinal()+i) % 4))
            if ticker == 'ALRS' and day == self.zero_date:
                value = 0.
            if self.replace_after is not None and day >= self.replace_after:
                value = value*1024+1
            rows.append((ticker, value))
        return rows
