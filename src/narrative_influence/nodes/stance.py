from narrative_influence.node import Node
from constants import *
from llm.handler_factory import make_handler
from common_utils import create_llm_request
import polars as pl
from typing import Any
import json
from narrative_influence.node_registry import register_node
import logging

logger = logging.getLogger(__name__)

STANCE_MAPPING = {
   "counter": -1,
   "neutral": 0,
   "support": 1
}

@register_node("stance")
class Stance(Node):

  requires_node_names: list[str] = []
  provides_cols: list[str] = [STANCE_KEY]

  def __init__(self,
               targets: list[str],
               model: str,
               handler_strategy: str):
    super().__init__(targets)
    self.model = model
    self.handler = make_handler(handler_strategy)
    system_prompt_path = PROMPT_TEMPLATES_DIR / STANCE_KEY / "system.txt"
    self.system_prompt = system_prompt_path.read_text()
    user_prompt_template_path = PROMPT_TEMPLATES_DIR / STANCE_KEY / "prompt.txt"
    self.user_prompt_template = user_prompt_template_path.read_text()

  def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
    target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))

    all_utts = df.to_dicts()
    utt_by_id = {u[ID_KEY]: u for u in all_utts}

    target_utts = target_df.to_dicts()
    stances = self._get_stances(target_utts, utt_by_id, force)

    return pl.DataFrame({
        ID_KEY: [u[ID_KEY] for u in target_utts],
        STANCE_KEY: stances,
    })

  def _get_stances(self,
                   target_utts: list[dict[str, Any]],
                   utt_by_id: dict[str, dict[str, Any]],
                   force: bool = False) -> list[int]:
    requests = []
    for utt in target_utts:
      parent = utt_by_id[utt[PARENT_ID_KEY]]
      user_prompt = self.user_prompt_template.format(parent_text=parent[TEXT_KEY],
                                                     child_text=utt[TEXT_KEY])

      request = create_llm_request(custom_id=f"{utt[ID_KEY]}_{parent[ID_KEY]}",
                                   model=self.model,
                                   system_prompt=self.system_prompt,
                                   user_prompt=user_prompt,
                                   metadata={"child_id": utt[ID_KEY],"parent_id": parent[ID_KEY]},
                                   response_format="json")
      requests.append(request)

    responses = self.handler.process(model=self.model,
                                     requests=requests,
                                     cache_key=STANCE_KEY,
                                     force=force)
                                     
    stances = []
    for resp in responses:
        response_content = resp["response"]
        if response_content is None:
            logger.warning(f"Got None response for request {resp.get('custom_id', 'unknown')}, defaulting to neutral stance")
            stances.append(STANCE_MAPPING["neutral"])
            continue

        try:
            # Extract JSON from response - handle various formats:
            # 1. Plain JSON: {"stance": "..."}
            # 2. Markdown wrapped: ```json\n{...}\n```
            # 3. Text + markdown: "explanation...\n```json\n{...}\n```"
            # 4. Text + JSON: "explanation...\n{...}"

            cleaned = response_content.strip()

            # Find JSON block - look for ```json...``` first
            if '```json' in cleaned:
                start = cleaned.find('```json') + 7  # Move past ```json
                end = cleaned.find('```', start)
                if end != -1:
                    cleaned = cleaned[start:end].strip()
            # Otherwise look for first { and last }
            elif '{' in cleaned and '}' in cleaned:
                start = cleaned.find('{')
                end = cleaned.rfind('}') + 1
                cleaned = cleaned[start:end]

            parsed = json.loads(cleaned)
            if isinstance(parsed, str):
                stance = STANCE_MAPPING[parsed]
            else:
                stance = STANCE_MAPPING[parsed["stance"]]
            stances.append(stance)
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning(f"Failed to parse response for {resp.get('custom_id', 'unknown')}: {e}, defaulting to neutral stance")
            stances.append(STANCE_MAPPING["neutral"])

    return stances 