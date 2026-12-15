from narrative_influence.node import Node
from constants import *
from llm.handler_factory import make_handler
from common_utils import create_llm_request
import polars as pl
from typing import Any
import ast
import difflib
import json
import re
from narrative_influence.node_registry import register_node
import logging

logger = logging.getLogger(__name__)

_LABEL_TO_SCORE = {"present": 1, "absent": 0, "negated": -1}
_ABSENT_SCORE = _LABEL_TO_SCORE["absent"]
_VALID_LABELS = list(_LABEL_TO_SCORE.keys())
# Common synonyms/aliases that the model produces but aren't exact matches
_LABEL_ALIASES = {"none": "absent", "neutral": "absent", "null": "absent", "no_signal": "absent", "missing": "absent"}


def _normalize_label(raw: str) -> int | None:
    """Map a raw label string to a score, handling aliases and near-typos."""
    label = raw.strip().lower()
    if label in _LABEL_TO_SCORE:
        return _LABEL_TO_SCORE[label]
    if label in _LABEL_ALIASES:
        return _LABEL_TO_SCORE[_LABEL_ALIASES[label]]
    # Handle phrases containing a valid label, e.g. "explicitly present"
    for valid in _VALID_LABELS:
        if re.search(r'\b' + valid + r'\b', label):
            return _LABEL_TO_SCORE[valid]
    matches = difflib.get_close_matches(label, _VALID_LABELS, n=1, cutoff=0.6)
    if matches:
        return _LABEL_TO_SCORE[matches[0]]
    return None


def _try_parse_json(text: str) -> dict | None:
    """Try multiple strategies to extract a dict from a string."""
    # Standard parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Extract the first {...} block (handles "extra data" / trailing text)
    m = re.search(r'\{[^{}]*\}', text)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    # Python-style dict with single quotes
    try:
        result = ast.literal_eval(text)
        if isinstance(result, dict):
            return result
    except (ValueError, SyntaxError):
        pass
    return None


@register_node("empathy")
class Empathy(Node):

  requires_node_names: list[str] = []
  provides_cols: list[str] = [EMPATHY_AFFECTIVE_KEY, EMPATHY_COGNITIVE_KEY, EMPATHY_KEY]

  def __init__(self,
               targets: list[str],
               model: str,
               handler_strategy: str):
    super().__init__(targets)
    self.model = model
    self.handler = make_handler(handler_strategy)
    system_prompt_path = PROMPT_TEMPLATES_DIR / EMPATHY_KEY / "system.txt"
    self.system_prompt = system_prompt_path.read_text()
    user_prompt_template_path = PROMPT_TEMPLATES_DIR / EMPATHY_KEY / "prompt.txt"
    self.user_prompt_template = user_prompt_template_path.read_text()

  def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
    target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))

    all_utts = df.to_dicts()
    utt_by_id = {u[ID_KEY]: u for u in all_utts}

    target_utts = target_df.to_dicts()
    scores = self._get_empathy_scores(target_utts, utt_by_id, force)

    return pl.DataFrame({
        ID_KEY:                [u[ID_KEY] for u in target_utts],
        EMPATHY_AFFECTIVE_KEY: [s["affective"] for s in scores],
        EMPATHY_COGNITIVE_KEY: [s["cognitive"] for s in scores],
        EMPATHY_KEY:           [s["affective"] + s["cognitive"] for s in scores],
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
        metadata={"child_id": child_utt[ID_KEY], "parent_id": parent[ID_KEY]},
        response_format="json",
    )

  def extract_score_from_response(self, resp: dict) -> dict[str, int]:
    """Parse affective and cognitive empathy labels from JSON response.

    Returns dict with 'affective' and 'cognitive' scores (-1, 0, or 1), defaulting to 0 on failure.
    """
    default = {"affective": _ABSENT_SCORE, "cognitive": _ABSENT_SCORE}
    custom_id = resp.get('custom_id', 'unknown')
    response_content = resp["response"]
    if response_content is None:
        logger.warning(f"Got None response for {custom_id}, defaulting to absent")
        return default

    try:
        cleaned = re.sub(r'```(?:json)?\s*|\s*```', '', response_content).strip()
        parsed = _try_parse_json(cleaned)
        if parsed is None:
            logger.warning(f"Failed to parse response for {custom_id}, defaulting to absent")
            return default

        # "affective" key may be missing or empty (e.g. {'': 'absent', ...})
        affective_raw = parsed.get("affective") or parsed.get("", "") or ""
        cognitive_raw = parsed.get("cognitive") or ""

        affective = _normalize_label(str(affective_raw))
        cognitive = _normalize_label(str(cognitive_raw))

        if affective is None or cognitive is None:
            logger.warning(f"Unexpected labels in response for {custom_id}: {parsed}, defaulting to absent")
            return default
        return {"affective": affective, "cognitive": cognitive}
    except Exception as e:
        logger.warning(f"Failed to parse response for {custom_id}: {e}, defaulting to absent")
        return default

  def _get_empathy_scores(self,
                          target_utts: list[dict[str, Any]],
                          utt_by_id: dict[str, dict[str, Any]],
                          force: bool = False) -> list[dict[str, int]]:
    requests = [self.build_request_for_child(utt, utt_by_id) for utt in target_utts]
    responses = self.handler.process(model=self.model,
                                     requests=requests,
                                     cache_key=EMPATHY_KEY,
                                     force=force)
    return [self.extract_score_from_response(resp) for resp in responses]
