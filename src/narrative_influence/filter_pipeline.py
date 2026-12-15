
from narrative_influence.filter import Filter
from narrative_influence.filters.outside_date_range import OutsideDateRange
from narrative_influence.filters.removed import Removed
from narrative_influence.filters.non_english import NonEnglish
from narrative_influence.filters.link_only import LinkOnly
from narrative_influence.filters.broken_ancestry import BrokenAncestry
from narrative_influence.filters.too_long import TooLong
import polars as pl
import logging

logger = logging.getLogger(__name__)

def get_filter(filter_config: dict) -> Filter:
  type = filter_config['type']
  if type == 'outside_date_range':
    return OutsideDateRange(filter_config['start_date'], filter_config['end_date'])
  elif type == 'removed':

    return Removed()
  elif type == 'non_english':
    return NonEnglish()
  elif type == 'link_only':
    return LinkOnly()
  elif type == 'broken_ancestry':
    return BrokenAncestry()
  elif type == 'too_long':
    return TooLong()
  else:
    raise ValueError(f"Unknown filter type: {type}")

class FilterPipeline:

  def __init__(self, stream_time_filters: list[Filter], post_stream_time_filters: list[Filter]):
    self.stream_time_filters = stream_time_filters
    self.post_stream_time_filters = post_stream_time_filters

  @classmethod
  def from_config(cls, filter_pipeline_config: dict):
    stream_time_filters = [
      get_filter(filter_config)
      for filter_config in filter_pipeline_config.get('stream_time', [])
    ]
    post_stream_time_filters = [
      get_filter(filter_config)
      for filter_config in filter_pipeline_config.get('post_stream_time', [])
    ]
    return cls(stream_time_filters, post_stream_time_filters)

  def apply_stream_time(self, df: pl.DataFrame) -> pl.DataFrame:
    for filter_obj in self.stream_time_filters:
      df = filter_obj.apply(df)
    return df

  def apply_post_stream_time(self, df: pl.DataFrame) -> pl.DataFrame:
    num_filters = len(self.post_stream_time_filters)
    logger.info(f"Filtering: Applying {num_filters} post-stream filters...")
    for i, filter_obj in enumerate(self.post_stream_time_filters, 1):
      logger.info(f"[{i}/{num_filters}] {filter_obj.__class__.__name__}")
      pre_df_len = len(df)
      df = filter_obj.apply(df)
      logger.info(f"Filter applied: {pre_df_len} -> {len(df)} utterances")
    return df
