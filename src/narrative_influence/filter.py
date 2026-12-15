from abc import ABC, abstractmethod
import polars as pl

class Filter(ABC):

  @abstractmethod
  def apply(self, df: pl.DataFrame) -> pl.DataFrame:
    pass