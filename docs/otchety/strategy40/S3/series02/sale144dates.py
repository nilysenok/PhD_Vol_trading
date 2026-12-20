"""Supply the date-only ndarray returned by audit70 as a DatetimeIndex."""
from unittest.mock import patch
import pandas as pd
import sale144


if __name__=='__main__':
    dates = pd.DatetimeIndex(sale144.a.read_dates())
    with patch.object(sale144.a,'read_dates',return_value=dates):
        sale144.assess()
