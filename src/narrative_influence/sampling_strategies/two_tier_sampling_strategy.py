from collections import defaultdict
from typing import Optional
from narrative_influence.sampling_strategy import SamplingStrategy
import polars as pl
from constants import *
import logging

logger = logging.getLogger(__name__)

_FUNCTION_IDS_DICT = defaultdict(set)

class TwoTierSamplingStrategy(SamplingStrategy):

  def __init__(self,
               global_unique_parents: bool = False,
               unique_convos: bool = False,
               stratify_on: Optional[dict] = None,
               parent_ids_path: Optional[str] = None):
    super().__init__(stratify_on=stratify_on, parent_ids_path=parent_ids_path)
    self.global_unique_parents = global_unique_parents
    self.unique_convos = unique_convos

  def get_candidates_df(self, df: pl.DataFrame) -> pl.DataFrame:
    # candidates must have 1+ children and meet minimum length
    candidates_df = df.filter(pl.col(CHILDREN_IDS_KEY).list.len() > 0)
    candidates_df = candidates_df.filter(pl.col(TEXT_KEY).str.len_chars() >= 125)

    # further optional filtering for uniqueness parents
    if self.global_unique_parents:
      candidates_df = self._apply_sequential_global_uniqueness_constraint(df=candidates_df,
                                                                          unique_cols=[SPEAKER_ID_KEY])

    # further optional filtering for unique conversations
    if self.unique_convos:
      candidates_df = self._apply_sequential_global_uniqueness_constraint(df=candidates_df,
                                                                          unique_cols=[CONVO_ID_KEY])

    return candidates_df

  def construct_final_df(self,
                         df: pl.DataFrame,
                         sampled_ids: set[str],
                         id_row_dict: dict[str, dict]) -> pl.DataFrame:
    logger.info(f"[TwoTier] Sampled parent IDs: {len(sampled_ids)}")
    _FUNCTION_IDS_DICT[FUNCTION_LABEL_PARENT].update(sampled_ids)
    final_df_ids = set(sampled_ids)
    for parent_id in sampled_ids:
      parent_row = id_row_dict[parent_id]
      # add children
      children_ids = parent_row[CHILDREN_IDS_KEY]
      _FUNCTION_IDS_DICT[FUNCTION_LABEL_CHILD].update(children_ids)
      final_df_ids.update(children_ids)
      # add ancestors
      ancestor_ids = parent_row[ANCESTOR_IDS_KEY]
      _FUNCTION_IDS_DICT[FUNCTION_LABEL_ANCESTOR].update(ancestor_ids)
      final_df_ids.update(ancestor_ids)
    final_df = df.filter(pl.col(ID_KEY).is_in(final_df_ids))
    return final_df

  def get_function_ids_dict(self) -> dict[str, set[str]]:
    return _FUNCTION_IDS_DICT

