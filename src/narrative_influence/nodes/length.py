from constants import *
from narrative_influence.node import Node
import polars as pl
from narrative_influence.node_registry import register_node

@register_node("length")
class Length(Node):

  requires_node_names: list[str] = []
  provides_cols: list[str] = [LENGTH_KEY]

  def __init__(self,
               targets: list[str]):
    super().__init__(targets)

  def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
    target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))

    return target_df.with_columns(
      pl.col(TEXT_KEY).str.len_chars().alias(LENGTH_KEY)
    )