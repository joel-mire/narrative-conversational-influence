from abc import ABC, abstractmethod
from pathlib import Path
from narrative_influence.filter_pipeline import FilterPipeline
from narrative_influence.sampling_strategies.two_tier_sampling_strategy import TwoTierSamplingStrategy
from narrative_influence.subreddit_topic_mapper import SubredditTopicMapper
from narrative_influence.dataset import Dataset
from common_utils import get_all_subreddits, save_df, get_id_row_dict
import polars as pl
from typing import Dict, Any
from narrative_influence.sampling_strategy import SamplingStrategy
from collections import defaultdict
from constants import *

def _get_sampling_strategy(strategy_config: Dict[str, Any]) -> SamplingStrategy:
  strategy_name = strategy_config['name']
  kwargs = strategy_config.get('kwargs', {})

  if strategy_name == "two_tier":
    return TwoTierSamplingStrategy(**kwargs)
  else:
    raise ValueError(f"Unsupported sampling strategy: {strategy_name}")
  
class Loader(ABC):

  def __init__(self,
               spec: Dict[str, Any],
               subreddit_topic_mapper: SubredditTopicMapper):
    self.topic_subreddits_dict = spec['topic_subreddits_dict']
    self.all_subreddits = get_all_subreddits(self.topic_subreddits_dict)
    self.sampling_strategy: SamplingStrategy = _get_sampling_strategy(spec['sampling_strategy'])
    self.samples_per_community = spec['samples_per_community']
    self.filter_pipeline = FilterPipeline.from_config(spec['filter_pipeline'])
    self.subreddit_topic_mapper = subreddit_topic_mapper
  
  def load_dataset(self,
                   dataset_path: Path,
                   force: bool = False,
                   name: str = "") -> Dataset:
    if not dataset_path.exists() or force:
      # load_df() now returns filtered DataFrame (per-subreddit filtering already applied)
      df = self.load_df()
      # Add ancestry information on the combined (filtered) DataFrame
      df = self.add_ancestors(df)
      df = self.add_children(df)
      # Apply sampling strategy on the combined DataFrame
      df = self.sampling_strategy.apply(df, self.samples_per_community)
      save_df(df, dataset_path)
    return Dataset(dataset_path, name=name)

  @abstractmethod
  def load_df(self) -> pl.DataFrame:
    pass

  def add_children(self, df: pl.DataFrame) -> pl.DataFrame:
    id_timestamp_dict = dict(zip(df[ID_KEY].to_list(), df[TIMESTAMP_KEY].to_list()))

    parent_children_dict = defaultdict(list)
    for child_id, parent_id in zip(df[ID_KEY].to_list(), df[PARENT_ID_KEY].to_list()):
      if parent_id:
        parent_children_dict[parent_id].append(child_id)

    children_ids_list = []
    for row_id in df[ID_KEY].to_list():
      child_ids = parent_children_dict.get(row_id, [])
      sorted_child_ids = sorted(child_ids, key=lambda child_id: id_timestamp_dict[child_id])
      children_ids_list.append(sorted_child_ids)

    return df.with_columns(pl.Series(CHILDREN_IDS_KEY, children_ids_list))

  def add_ancestors(self, df: pl.DataFrame) -> pl.DataFrame:
    id_row_dict = get_id_row_dict(df)
    ancestor_ids_list = [self._get_ancestor_ids(row_id, id_row_dict) for row_id in df[ID_KEY].to_list()]
    return df.with_columns(pl.Series(ANCESTOR_IDS_KEY, ancestor_ids_list))

  def _get_ancestor_ids(self, utt_id: str, id_row_dict: dict[str, dict]) -> list[str]:
    ancestor_ids = []
    cur_id = utt_id
    while cur_id in id_row_dict:
      parent_id = id_row_dict[cur_id].get(PARENT_ID_KEY)
      if not parent_id or parent_id not in id_row_dict:
        break
      ancestor_ids.append(parent_id)
      cur_id = parent_id

    # # If chain broke before reaching root, try to add root
    # convo_id = id_row_dict[utt_id].get(CONVO_ID_KEY)
    # if convo_id and utt_id != convo_id:  # Current utt is not original post
    #   if not ancestor_ids or ancestor_ids[-1] != convo_id:  # Last element is not root
    #     if convo_id in id_row_dict:  # Root exists in dataset
    #       ancestor_ids.append(convo_id)

    return list(reversed(ancestor_ids))

