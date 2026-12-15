from narrative_influence.node import Node
from constants import *
from llm.handler_factory import make_handler
from common_utils import create_llm_request, extract_likert_score
import polars as pl
from typing import Any
from narrative_influence.node_registry import register_node


@register_node("emotional_intensity")
class EmotionalIntensity(Node):

  requires_node_names: list[str] = []
  provides_cols: list[str] = [EMOTIONAL_INTENSITY_KEY]

  def __init__(self,
               targets: list[str],
               model: str,
               handler_strategy: str,
               fallback_score: int = 0):
    super().__init__(targets)
    self.model = model
    self.handler = make_handler(handler_strategy)
    self.fallback_score = fallback_score
    system_prompt_path = PROMPT_TEMPLATES_DIR / EMOTIONAL_INTENSITY_KEY / "system.txt"
    self.system_prompt = system_prompt_path.read_text()
    user_prompt_template_path = PROMPT_TEMPLATES_DIR / EMOTIONAL_INTENSITY_KEY / "prompt.txt"
    self.user_prompt_template = user_prompt_template_path.read_text()

  def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
    target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))
    target_utts = target_df.to_dicts()
    scores = self._get_scores(target_utts, force)
    return pl.DataFrame({
        ID_KEY: [u[ID_KEY] for u in target_utts],
        EMOTIONAL_INTENSITY_KEY: scores,
    })

  def build_request_for_utt(self, utt: dict[str, Any]) -> dict:
    user_prompt = self.user_prompt_template.format(parent_text=utt[TEXT_KEY])
    return create_llm_request(
        custom_id=utt[ID_KEY],
        model=self.model,
        system_prompt=self.system_prompt,
        user_prompt=user_prompt,
        metadata={"id": utt[ID_KEY]}
    )

  def _get_scores(self,
                  target_utts: list[dict[str, Any]],
                  force: bool = False) -> list[int]:
    requests = [self.build_request_for_utt(utt) for utt in target_utts]
    responses = self.handler.process(model=self.model,
                                     requests=requests,
                                     cache_key=EMOTIONAL_INTENSITY_KEY,
                                     force=force)
    return [extract_likert_score(resp, min_score=-1, max_score=2, default=self.fallback_score) for resp in responses]
