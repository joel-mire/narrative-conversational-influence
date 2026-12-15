from narrative_influence.filter import Filter
import polars as pl
from constants import *

class LinkOnly(Filter):
  def apply(self, df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(
      ~(
        (pl.col("text").str.split(" ").list.len() == 1) &
        (pl.col("text").str.contains("http"))
      )
    )