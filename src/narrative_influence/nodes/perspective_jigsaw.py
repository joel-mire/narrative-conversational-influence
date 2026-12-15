from narrative_influence.node import Node
from constants import *
import polars as pl
from narrative_influence.node_registry import register_node
from googleapiclient import discovery
from googleapiclient.errors import HttpError
import time
from tqdm import tqdm
import os
import logging

logger = logging.getLogger(__name__)

@register_node("perspective_jigsaw")
class PerspectiveJigsaw(Node):

  BYTE_LIMIT = 20480
  RATE_LIMIT_QPS = 1
  MAX_RETRIES = 10
  ATTRIBUTE_METRIC_DICT = {
    # Toxicity
    # "TOXICITY": TOXICITY_KEY,
    # "SEVERE_TOXICITY": "severe_toxicity",
    # "IDENTITY_ATTACK": IDENTITY_ATTACK, # 
    # "INSULT": "insult",
    # "PROFANITY": "profanity",
    # "THREAT": "threat",
    # Bridging
    # "AFFINITY_EXPERIMENTAL": "affinity",
    # "COMPASSION_EXPERIMENTAL": "compassion",
    # "CURIOSITY_EXPERIMENTAL": CURIOSITY_KEY, # 
    # "NUANCE_EXPERIMENTAL": NUANCE_KEY, #
    "PERSONAL_STORY_EXPERIMENTAL": PERSONAL_STORY_KEY,
    # "REASONING_EXPERIMENTAL": "reasoning",
    # "RESPECT_EXPERIMENTAL": "respect"
  }
  
  requires_node_names: list[str] = []
  provides_cols: list[str] = [
    # Toxicity attributes
    # TOXICITY_KEY,
    # IDENTITY_ATTACK,
    # Bridging attributes
    # CURIOSITY_KEY,
    # NUANCE_KEY,
    PERSONAL_STORY_KEY,
    # AFFINITY_KEY,
    # COMPASSION_KEY,
    # REASONING_KEY,
    # RESPECT_KEY
  ]

  def __init__(self,
               targets: list[str],
               api_key_env_var: str):
    super().__init__(targets)
    api_key = os.environ.get(api_key_env_var)
    self.client = discovery.build(
      "commentanalyzer",
      "v1alpha1",
      developerKey=api_key,
      discoveryServiceUrl="https://commentanalyzer.googleapis.com/$discovery/rest?version=v1alpha1",
      static_discovery=False
    )

  def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
      target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))

      results = []
      for row in tqdm(target_df.iter_rows(named=True), total=len(target_df)):
        results.append({
          ID_KEY: row[ID_KEY],
          **self._get_attribute_scores(row[TEXT_KEY])
        })
      result_df = pl.DataFrame(results)
      
      return target_df.join(result_df.select(['id'] + self.provides_cols), on='id', how='left')

  def _chunk_text(self, text: str) -> list[tuple[str, int]]:
      """Split text into non-overlapping chunks that each fit within byte_limit.

      Boundaries are adjusted backwards past any UTF-8 continuation bytes
      (10xxxxxx) so that no multi-byte character is split across chunks.

      Args:
          text: Input text to chunk

      Returns:
          List of (chunk_text, byte_length) tuples
      """
      encoded = text.encode("utf-8")
      chunks = []
      start = 0
      while start < len(encoded):
          end = min(start + self.BYTE_LIMIT, len(encoded))
          # If we're not at the end and we landed inside a multi-byte char, walk back to the start of that character.
          if end < len(encoded):
              while end > start and (encoded[end] & 0xC0) == 0x80:
                  end -= 1
          chunks.append((encoded[start:end].decode("utf-8"), end - start))
          start = end
      return chunks

  def _scores_from_response(self, response: dict) -> dict[str, float]:
      """Extract metric scores from a single API response.

      Args:
          response: Raw API response dict

      Returns:
          Dict mapping metric names to scores for attributes present in the response
      """
      attribute_scores = response.get('attributeScores', {})
      return {
          self.ATTRIBUTE_METRIC_DICT[att]: attribute_scores[att]['summaryScore']['value']
          for att in self.ATTRIBUTE_METRIC_DICT
          if att in attribute_scores
      }

  def _get_attribute_scores(self, text: str) -> dict[str, float]:
      """Get scores for a single text, using a sliding window + weighted average if the text exceeds byte_limit.

      Args:
          text: Input text to analyze

      Returns:
          Dictionary mapping metric names to scores
      """
      zero_scores = {metric: 0.0 for metric in self.provides_cols}

      if not text:
          return zero_scores

      chunks = self._chunk_text(text)

      # Collect (scores, byte_weight) for each chunk that gets a valid response
      weighted_scores: list[tuple[dict[str, float], int]] = []
      for chunk_text, chunk_bytes in chunks:
          analyze_request = {
              'comment': {'text': chunk_text},
              'languages': ['en'],
              'requestedAttributes': {att_key: {} for att_key in self.ATTRIBUTE_METRIC_DICT},
              'doNotStore': True
          }

          response = self._call_api_with_retries(analyze_request)
          weighted_scores.append((self._scores_from_response(response), chunk_bytes))

      # Weighted average across chunks
      total_bytes = sum(weight for _, weight in weighted_scores)
      averaged = {metric: 0.0 for metric in self.provides_cols}
      for scores, weight in weighted_scores:
          for metric in self.provides_cols:
              averaged[metric] += scores.get(metric, 0.0) * weight
      for metric in averaged:
          averaged[metric] /= total_bytes
      return averaged

  def _call_api_with_retries(self, analyze_request: dict) -> dict:
      """Call the Perspective API with exponential backoff on rate limits.

      Args:
          analyze_request: The request body to send to the API

      Returns:
          The API response dict.

      Raises:
          RuntimeError: If all retries are exhausted or a non-retryable error occurs.
      """
      for attempt in range(self.MAX_RETRIES):
          try:
              response = self.client.comments().analyze(body=analyze_request).execute()
              time.sleep(1.0 / self.RATE_LIMIT_QPS)
              return response

          except HttpError as e:
              if e.resp.status == 429 and attempt < self.MAX_RETRIES - 1:
                  wait_time = (2 ** attempt) * 5
                  logger.warning(f"Rate limited. Waiting {wait_time}s before retry {attempt + 1}/{self.MAX_RETRIES}")
                  time.sleep(wait_time)
                  continue
              raise RuntimeError(f"HTTP error {e.resp.status}: {e}") from e

      raise RuntimeError(f"Max retries ({self.MAX_RETRIES}) reached. Giving up on this text.")


