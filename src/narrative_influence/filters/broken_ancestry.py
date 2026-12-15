from narrative_influence.filter import Filter
import polars as pl
from constants import *

class BrokenAncestry(Filter):

  def apply(self, df: pl.DataFrame) -> pl.DataFrame:
    id_parent_dict = dict(zip(df[ID_KEY].to_list(), df[PARENT_ID_KEY].to_list()))
    valid_ids = set(df[ID_KEY].to_list())

    def has_valid_ancestry(row_id: str, 
                           parent_id: str | None, 
                           convo_id: str) -> bool:
      # root posts have no parent - they are always valid
      if parent_id is None:
        return row_id == convo_id

      current_id = parent_id
      while current_id is not None:
        if current_id not in valid_ids:
          # cur utt was previously removed by another filter, so this chain is broken
          return False

        if current_id == convo_id:
          # we reached the convo root, so the chain is valid
          return True
            
        # move up the chain
        current_id = id_parent_dict[current_id]
        
      # we moved up the chain as far as we could but never hit the convo_id, which means the chain is broken
      return False

    valid_mask = [
      has_valid_ancestry(row[ID_KEY], row[PARENT_ID_KEY], row[CONVO_ID_KEY])
      for row in df.iter_rows(named=True)
    ]
    # return df.filter(pl.Series(valid_mask))
    return df.filter(pl.Series(valid_mask, dtype=pl.Boolean))
