from narrative_influence.filter import Filter
import polars as pl

MAX_CHARS = 3000

class TooLong(Filter):
  def apply(self, df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(pl.col("text").str.len_chars() <= MAX_CHARS)
