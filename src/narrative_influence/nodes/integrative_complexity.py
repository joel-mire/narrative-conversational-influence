from narrative_influence.node import Node
from constants import *
from llm.handler_factory import make_handler
from common_utils import create_llm_request, extract_likert_score
import polars as pl
from typing import Any
from narrative_influence.node_registry import register_node
import logging

logger = logging.getLogger(__name__)

@register_node("integrative_complexity")
class IntegrativeComplexity(Node):

  requires_node_names: list[str] = []
  provides_cols: list[str] = [INTEGRATIVE_COMPLEXITY_KEY]

  def __init__(self,
               targets: list[str],
               model: str,
               handler_strategy: str):
    super().__init__(targets)
    self.model = model
    self.handler = make_handler(handler_strategy)
    system_prompt_path = PROMPT_TEMPLATES_DIR / INTEGRATIVE_COMPLEXITY_KEY / "system.txt"
    self.system_prompt = system_prompt_path.read_text()
    user_prompt_template_path = PROMPT_TEMPLATES_DIR / INTEGRATIVE_COMPLEXITY_KEY / "prompt.txt"
    self.user_prompt_template = user_prompt_template_path.read_text()

  def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
    target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))

    all_utts = df.to_dicts()
    utt_by_id = {u[ID_KEY]: u for u in all_utts}

    target_utts = target_df.to_dicts()
    complexity_scores = self._get_complexity_scores(target_utts, utt_by_id, force)

    return pl.DataFrame({
        ID_KEY: [u[ID_KEY] for u in target_utts],
        INTEGRATIVE_COMPLEXITY_KEY: complexity_scores,
    })

  def build_request_for_child(self, child_utt: dict[str, Any], utt_by_id: dict[str, dict[str, Any]]) -> dict:
    parent = utt_by_id[child_utt[PARENT_ID_KEY]]
    user_prompt = self.user_prompt_template.format(
        parent_text=parent[TEXT_KEY],
        child_text=child_utt[TEXT_KEY]
    )

    return create_llm_request(
        custom_id=f"{child_utt[ID_KEY]}_{parent[ID_KEY]}",
        model=self.model,
        system_prompt=self.system_prompt,
        user_prompt=user_prompt,
        metadata={"child_id": child_utt[ID_KEY], "parent_id": parent[ID_KEY]}
    )

  def _get_complexity_scores(self,
                             target_utts: list[dict[str, Any]],
                             utt_by_id: dict[str, dict[str, Any]],
                             force: bool = False) -> list[int]:
    requests = [self.build_request_for_child(utt, utt_by_id) for utt in target_utts]

    responses = self.handler.process(model=self.model,
                                     requests=requests,
                                     cache_key=INTEGRATIVE_COMPLEXITY_KEY,
                                     force=force)

    return [extract_likert_score(resp, max_score=7, default=1) for resp in responses]
