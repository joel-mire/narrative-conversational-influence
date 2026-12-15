from constants import *
from narrative_influence.node import Node
import polars as pl
from narrative_influence.node_registry import register_node
from transformers import pipeline

@register_node("storyseeker")
class StorySeeker(Node):
  """
  Story probability using story-seeker model from HuggingFace.

  Reference: "Where Do People Tell Stories Online? Story Detection Across Online Communities"
  """

  requires_node_names: list[str] = []
  provides_cols: list[str] = [STORYSEEKER_KEY]

  def __init__(self,
               targets: list[str],
               hf_model: str):
    super().__init__(targets)
    self.pipe = pipeline(
        "text-classification",
        model=hf_model,
        device_map="auto",
        truncation=True
    )

  def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
    target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))

    texts = target_df["text"].to_list()
    results = self.pipe(texts)
    story_probs = [self._extract_story_prob(result) for result in results]
    return target_df.with_columns(pl.Series(STORYSEEKER_KEY, story_probs))

  def _extract_story_prob(self, result: dict) -> float:
    label = result['label']
    score = result['score']
    if label == 'LABEL_1':
      # story
      return score
    else:
      # not story
      return 1 - score