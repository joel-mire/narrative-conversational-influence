from narrative_influence.filter import Filter
from datetime import datetime, timezone, date, timedelta
import polars as pl
from constants import *

class OutsideDateRange(Filter):

  def __init__(self, start_date: date, end_date: date):
    _start_dt = datetime.combine(start_date, datetime.min.time(), tzinfo=timezone.utc)
    _end_dt = datetime.combine(end_date + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
    self.start_timestamp = int(_start_dt.timestamp())
    self.end_timestamp = int(_end_dt.timestamp())
    
  def apply(self, df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(
      (pl.col(TIMESTAMP_KEY) >= self.start_timestamp) &
      (pl.col(TIMESTAMP_KEY) <= self.end_timestamp)
    )