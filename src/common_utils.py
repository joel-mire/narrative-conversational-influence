from pathlib import Path
from typing import Any, Dict
import yaml
from itertools import chain
import json
import re
import polars as pl
import pandas as pd
from constants import *
import torch
import gc
import logging

def load_yaml(path: Path) -> Dict[str, Any]:
  with open(path, 'r') as f:
    return yaml.safe_load(f)

def load_json(path: Path) -> Dict[str, Dict]:
  with open(path, 'r') as f:
    return json.load(f)
          
def get_all_subreddits(topic_subreddits_dict: Dict[str, list]) -> list[str]:
  return list(chain.from_iterable(topic_subreddits_dict.values()))

def save_df(df,
            path: str) -> None:
  """Save a Polars or Pandas DataFrame to Parquet format.

  Parquet supports nested data and is more efficient than CSV.
  """
  Path(path).parent.mkdir(parents=True, exist_ok=True)
  if isinstance(df, pl.DataFrame):
    df.write_parquet(path)
  elif isinstance(df, pd.DataFrame):
    df.to_parquet(path, index=False)
  else:
    raise TypeError(f"Unsupported dataframe type: {type(df)}")


def variant_col(col: str, variant: str) -> str:
  """Column holding a model variant's scores for `col`, e.g. stance -> stance__gpt55."""
  return f"{col}__{variant}"

def get_id_row_dict(df: pl.DataFrame) -> dict[str, dict]:
  return {row[ID_KEY]: row for row in df.iter_rows(named=True)}

def create_llm_request(custom_id: str,
                       model: str,
                       system_prompt: str,
                       user_prompt: str,
                       temperature: float = None,
                       metadata: Dict[str, Any] = None,
                       response_format: str = "text",
                       reasoning_effort: str = None) -> Dict[str, Any]:
  """Create a standardized LLM request dict for handler processing.

  Args:
      custom_id: Unique identifier for this request
      model: Model name to use
      system_prompt: System prompt text
      user_prompt: User prompt text
      temperature: Optional temperature parameter (if None, uses model default)
      metadata: Optional metadata dict to attach to the request
      response_format: Response format type - "json" for json_object, "text" for plain text (default: "json")

  Returns:
      Request dict in the format expected by Handler.process()
  """
  params = {
      "model": model,
      "messages": [
          {"role": "system", "content": system_prompt},
          {"role": "user", "content": user_prompt},
      ]
  }

  if response_format == "json":
    params["response_format"] = {"type": "json_object"}

  if temperature is not None:
    params["temperature"] = temperature

  if reasoning_effort is not None:
    params["reasoning_effort"] = reasoning_effort

  request = {
      "custom_id": custom_id,
      "params": params
  }

  if metadata is not None:
    request["metadata"] = metadata

  return request

def extract_likert_score(resp: dict, min_score: int = 1, max_score: int = 5, default: int = 3) -> int:
  """Extract an integer Likert score from an LLM response bracketed as [N], clamping out-of-range values."""
  logger = logging.getLogger(__name__)
  response_content = resp["response"]
  if response_content is None:
      logger.warning(f"Got None response for {resp.get('custom_id', 'unknown')}, defaulting to {default}")
      return default
  try:
      cleaned = response_content.strip()
      match = re.search(r'\[(-?\d+)\]', cleaned)
      if match:
          score = int(match.group(1))
      else:
          numbers = re.findall(r'-?\d+', cleaned)
          if not numbers:
              logger.warning(f"Could not parse score from '{cleaned}' for {resp.get('custom_id', 'unknown')}, defaulting to {default}")
              return default
          score = int(numbers[0])
      clamped = max(min_score, min(max_score, score))
      if clamped != score:
          logger.warning(f"Score {score} out of range [{min_score}-{max_score}] for {resp.get('custom_id', 'unknown')}, clamping to {clamped}")
      return clamped
  except (ValueError, AttributeError) as e:
      logger.warning(f"Failed to parse response for {resp.get('custom_id', 'unknown')}: {e}, defaulting to {default}")
      return default


def narrabert_category_exprs(prefix: str = "") -> list[pl.Expr]:
  """NarraBERT category scores (1-5): agency (mean of NarraBERT's five agency dimensions), setting
  (mean of its four setting dimensions), and overall (mean of agency, setting, and LLM-rated event
  centricity). All three are null when any input is missing. `prefix` is prepended to every input
  and output column name, e.g. 'p_' for the analysis tables."""
  col = lambda key: pl.col(prefix + key)
  agency = pl.mean_horizontal([col(k) for k in NARRABERT_AGENCY_KEYS])
  setting = pl.mean_horizontal([col(k) for k in NARRABERT_SETTING_KEYS])
  overall = pl.mean_horizontal(agency, setting, col(EVENT_CENTRICITY_KEY))
  inputs = NARRABERT_AGENCY_KEYS + NARRABERT_SETTING_KEYS + [EVENT_CENTRICITY_KEY]
  complete = pl.all_horizontal([col(k).is_not_null() for k in inputs])
  return [pl.when(complete).then(score).alias(prefix + key) for key, score in
          [(NARRABERT_AGENCY_KEY, agency), (NARRABERT_SETTING_KEY, setting), (NARRABERT_OVERALL_KEY, overall)]]


def get_metric_names(construct: str) -> list[str]:
  config = load_yaml(CONFIG_PATH)
  if construct in config["constructs"]:
    return config["constructs"][construct]["metrics"]
  return []

def get_all_metric_names(constructs: list[str]) -> list[str]:
  return list(chain.from_iterable(get_metric_names(construct) for construct in constructs))

def get_dataset_constructs(dataset_config: dict) -> list[str]:
  constructs = set()
  function_constructs = dataset_config.get("function_constructs", {})
  for construct_list in function_constructs.values():
    constructs.update(construct_list)
  return list(constructs)

def clear_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()