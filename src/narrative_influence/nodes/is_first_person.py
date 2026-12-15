import polars as pl
import logging
from typing import Any
from constants import (
    FUNCTION_KEY, ID_KEY, TEXT_KEY,
    STORY_THRESHOLDS, IS_FIRST_PERSON_KEY, PROMPT_TEMPLATES_DIR,
)
from narrative_influence.node import Node
from narrative_influence.node_registry import register_node
from llm.handler_factory import make_handler
from common_utils import create_llm_request, narrabert_category_exprs

logger = logging.getLogger(__name__)


@register_node("is_first_person")
class IsFirstPerson(Node):
    """Whether a parent is told in the first person. Labeled only for parents that are a story under
    at least one narrativity definition (score >= STORY_THRESHOLDS); other parents get null."""

    requires_node_names: list[str] = ["storyseeker", "argus", "perspective_jigsaw", "narrabert", "event_centricity"]
    provides_cols: list[str] = [IS_FIRST_PERSON_KEY]

    def __init__(self, targets: list[str], model: str, handler_strategy: str):
        super().__init__(targets)
        self.model = model
        self.handler = make_handler(handler_strategy)
        template_dir = PROMPT_TEMPLATES_DIR / IS_FIRST_PERSON_KEY
        self.system_prompt = (template_dir / "system.txt").read_text()
        self.user_prompt_template = (template_dir / "prompt.txt").read_text()

    def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
        target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))

        # NarraBERT overall, one of the STORY_THRESHOLDS scores, is not stored by a node
        scores = target_df.with_columns(narrabert_category_exprs())
        is_story_any = pl.any_horizontal([
            (pl.col(score) >= threshold).fill_null(False) for score, threshold in STORY_THRESHOLDS.items()
        ])
        story_utts = scores.filter(is_story_any).to_dicts()
        logger.info(f"is_first_person: labeling {len(story_utts)} of {target_df.height} {self.targets} "
                    f"that are a story under any of {list(STORY_THRESHOLDS)}")

        labels = self._get_labels(story_utts, force) if story_utts else []

        result_df = pl.DataFrame({
            ID_KEY: [u[ID_KEY] for u in story_utts],
            IS_FIRST_PERSON_KEY: labels,
        }, schema={ID_KEY: pl.Utf8, IS_FIRST_PERSON_KEY: pl.Boolean})

        return target_df.join(result_df, on=ID_KEY, how="left")

    def _get_labels(self, utts: list[dict[str, Any]], force: bool) -> list[bool | None]:
        requests = [
            create_llm_request(
                custom_id=utt[ID_KEY],
                model=self.model,
                system_prompt=self.system_prompt,
                user_prompt=self.user_prompt_template.format(text=utt[TEXT_KEY]),
                metadata={"id": utt[ID_KEY]},
                response_format="text",
            )
            for utt in utts
        ]

        responses = self.handler.process(
            model=self.model,
            requests=requests,
            cache_key=IS_FIRST_PERSON_KEY,
            force=force,
        )

        # Missing or unparseable responses stay null rather than False, so they are not mistaken for
        # non-first-person stories downstream
        labels = []
        for resp in responses:
            content = resp["response"]
            if content is None:
                logger.warning(f"Got None response for {resp.get('custom_id')}, leaving label null")
                labels.append(None)
                continue
            cleaned = content.strip().lower()
            if "true" in cleaned:
                labels.append(True)
            elif "false" in cleaned:
                labels.append(False)
            else:
                logger.warning(f"Could not parse response for {resp.get('custom_id')}: {content.strip()!r}, leaving label null")
                labels.append(None)

        return labels
