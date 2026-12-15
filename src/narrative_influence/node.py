from abc import ABC, abstractmethod
import polars as pl

class Node(ABC):

  requires_node_names: list[str] = []
  provides_cols: list[str] = []

  def __init__(self, targets: list[str]):
    self.targets = targets
  
  @abstractmethod
  def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
    pass