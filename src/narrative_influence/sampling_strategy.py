from abc import ABC, abstractmethod
import polars as pl
import random
from typing import Optional
from constants import *
import logging

logger = logging.getLogger(__name__)

class SamplingStrategy(ABC):

  def __init__(self, stratify_on: Optional[dict] = None, parent_ids_path: Optional[str] = None):
    """
    Args:
      stratify_on: optional stratification config (feature, n_bins, value_range)
      parent_ids_path: optional CSV of parents (columns: subreddit, id), relative to the project root.
        When set, sampling is skipped and exactly these parents are used, which replays an
        earlier sample (e.g. the one behind the paper). When unset, a fresh sample is drawn;
        uniform draws are deterministic given RANDOM_SEED.
    """
    self.stratify_on = stratify_on
    self.parent_ids_path = parent_ids_path

  def apply(self,
            df: pl.DataFrame,
            num_samples_per_subreddit: int) -> pl.DataFrame:
    candidates_df = self.get_candidates_df(df)
    sampled_ids: set[str] = self._get_sampled_ids(
        candidates_df,
        df,  # Full df needed for looking up children
        num_samples_per_subreddit
    )
    id_row_dict = {row[ID_KEY]: row for row in df.iter_rows(named=True)}
    final_df = self.construct_final_df(df, sampled_ids, id_row_dict)
    final_df = self._add_function_col(final_df)
    return final_df

  @abstractmethod
  def get_candidates_df(self, df: pl.DataFrame) -> pl.DataFrame:
    pass

  def _get_sampled_ids(self,
                       candidates_df: pl.DataFrame,
                       full_df: pl.DataFrame,
                       num_samples_per_subreddit: int) -> set[str]:
    from narrative_influence.stratified_sampling import compute_mean_child_feature, stratified_sample_from_bins

    if self.parent_ids_path:
      return self._load_parent_ids(full_df)

    random.seed(RANDOM_SEED)
    sampled_ids = set()
    # Sorted so the order the RNG is consumed in doesn't depend on hashing or polars' row order
    unique_subreddits = sorted(candidates_df[SUBREDDIT_KEY].unique().to_list())

    for subreddit in unique_subreddits:
      subreddit_candidates_df = candidates_df.filter(pl.col(SUBREDDIT_KEY) == subreddit)

      available_utt_ids = set(subreddit_candidates_df[ID_KEY].to_list())

      num_to_sample = min(num_samples_per_subreddit, len(available_utt_ids))
      logger.info(f"[Sampling] {subreddit}: {len(available_utt_ids)} available, sampling {num_to_sample}")

      if self.stratify_on:
        logger.info(f"[Sampling] {subreddit}: STRATIFIED SAMPLING ENABLED on feature '{self.stratify_on['feature']}' with {self.stratify_on['n_bins']} bins")
        parent_mean_scores = compute_mean_child_feature(
            candidates_df=subreddit_candidates_df,
            full_df=full_df,
            feature_node_name=self.stratify_on["feature"],
            num_samples_per_subreddit=num_to_sample,
            subreddit=subreddit
        )

        subreddit_sampled_ids = stratified_sample_from_bins(
            parent_mean_scores=parent_mean_scores,
            stratify_config=self.stratify_on,
            num_samples=num_to_sample,
            subreddit=subreddit
        )
      else:
        # Uniform random sampling (original behavior)
        logger.info(f"[Sampling] {subreddit}: Using uniform random sampling (stratification disabled)")
        subreddit_sampled_ids = set(random.sample(sorted(available_utt_ids), num_to_sample))

      sampled_ids.update(subreddit_sampled_ids)

    logger.info(f"[Sampling] Total sampled IDs: {len(sampled_ids)}")
    return sampled_ids

  def _load_parent_ids(self, full_df: pl.DataFrame) -> set[str]:
    path = PROJECT_ROOT_PATH / self.parent_ids_path
    parents = pl.read_csv(path, schema={SUBREDDIT_KEY: pl.Utf8, ID_KEY: pl.Utf8})
    found = parents.join(full_df.select(ID_KEY, SUBREDDIT_KEY), on=ID_KEY, how="left", suffix="_loaded")
    missing = found.filter(pl.col(f"{SUBREDDIT_KEY}_loaded").is_null())
    moved = found.filter(pl.col(SUBREDDIT_KEY) != pl.col(f"{SUBREDDIT_KEY}_loaded"))
    if missing.height or moved.height:
      raise ValueError(f"{missing.height} of {parents.height} parents in {path} are not in the loaded data and "
                       f"{moved.height} are in a different subreddit (e.g. {(missing[ID_KEY].to_list() + moved[ID_KEY].to_list())[:5]}); "
                       f"the raw dumps or filters differ from the original run")
    logger.info(f"[Sampling] Replaying {parents.height} parents from {path}")
    return set(parents[ID_KEY].to_list())

  @abstractmethod
  def construct_final_df(self,
                         df: pl.DataFrame,
                         sampled_ids: set[str],
                         id_row_dict: dict[str, dict]) -> pl.DataFrame:
    pass

  @abstractmethod
  def get_function_ids_dict(self) -> dict[str, set[str]]:
    pass

  def _add_function_col(self, df: pl.DataFrame) -> pl.DataFrame:
    function_ids_dict = self.get_function_ids_dict()
    id_function_dict = {}
    for function, ids in function_ids_dict.items():
      for id in ids:
        id_function_dict[id] = function
    return df.with_columns(pl.col(ID_KEY).replace(id_function_dict).alias(FUNCTION_KEY))

  def _apply_sequential_global_uniqueness_constraint(self,
                                                     df: pl.DataFrame,
                                                     unique_cols: list[str]) -> pl.DataFrame:
    df = df.sample(fraction=1.0, shuffle=True, seed=RANDOM_SEED)
    for col in unique_cols:
      df = df.unique(subset=[col], keep='first', maintain_order=True)
    return df
