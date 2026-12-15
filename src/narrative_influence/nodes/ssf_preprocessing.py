import sys
from narrative_influence.node import Node
from constants import *
from narrative_influence.node_registry import register_node
from narrative_influence.subreddit_topic_mapper import SubredditTopicMapper
from llm.handler_factory import make_handler
from common_utils import create_llm_request
import polars as pl
import logging

logger = logging.getLogger(__name__)

# Add SSF src to path
sys.path.insert(0, str(SSF_SRC_DIR))
from ssf.prompt_builders.ConversationContextConsolidationPromptBuilder import ConversationContextConsolidationPromptBuilder


@register_node("ssf_preprocessing")
class SsfPreprocessing(Node):
    """
    Preprocessing for Social Story Frames (SSF) inference.

    Generates conversational context metadata for each utterance:
    - community_description: Subreddit description
    - progenitor_context: Summary of top-level post
    - ancestral_context: Summary of ancestor chain
    - conversation_context: Consolidated conversational context
    """

    requires_node_names: list[str] = []
    provides_cols: list[str] = [
        "community_description",
        "progenitor_context",
        "ancestral_context",
        "conversation_context"
    ]

    def __init__(self,
                 targets: list[str],
                 model: str,
                 handler_strategy: str,
                 k_ancestors: int = 3):
        super().__init__(targets)
        self.model = model
        self.handler = make_handler(handler_strategy)
        self.k_ancestors = k_ancestors
        self.subreddit_topic_mapper = SubredditTopicMapper()

        # Load prompt templates
        prompt_templates_dir = PROMPT_TEMPLATES_DIR / "ssf_preprocessing"
        self.progenitor_template = (prompt_templates_dir / "progenitor.txt").read_text()
        self.ancestral_template = (prompt_templates_dir / "ancestral.txt").read_text()

    def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
        """
        Generate all preprocessing context for target utterances.

        Args:
            df: DataFrame with all utterances (needed for ancestor lookup)
            force: If True, regenerate all contexts even if cached

        Returns:
            DataFrame with id and context columns for target utterances
        """
        target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))
        target_utts = target_df.to_dicts()

        # Build lookup dicts for efficient ancestor retrieval
        all_utts = df.to_dicts()
        id_to_utt = {u[ID_KEY]: u for u in all_utts}

        logger.info(f"Generating SSF preprocessing for {len(target_utts)} utterances...")

        # Step 1: Get community descriptions (no LLM)
        logger.info("Step 1/4: Getting community descriptions...")
        community_descriptions = self._get_community_descriptions(target_utts)

        # Step 2: Generate progenitor contexts
        logger.info("Step 2/4: Generating progenitor contexts...")
        progenitor_contexts = self._get_progenitor_contexts(target_utts, id_to_utt, force)

        # Step 3: Generate ancestral contexts
        logger.info("Step 3/4: Generating ancestral contexts...")
        ancestral_contexts = self._get_ancestral_contexts(target_utts, id_to_utt, force)

        # Step 4: Generate conversation contexts (consolidate progenitor + ancestral)
        logger.info("Step 4/4: Generating conversation contexts...")
        conversation_contexts = self._get_conversation_contexts(
            ancestral_contexts, force
        )

        # Clean up LLM handler to free GPU memory
        logger.info("Cleaning up LLM handler and freeing GPU memory...")
        self.handler.cleanup()

        return pl.DataFrame({
            ID_KEY: [u[ID_KEY] for u in target_utts],
            "community_description": community_descriptions,
            "progenitor_context": progenitor_contexts,
            "ancestral_context": ancestral_contexts,
            "conversation_context": conversation_contexts
        })

    def _get_community_descriptions(self, target_utts: list[dict]) -> list[str | None]:
        """Get community descriptions from SubredditTopicMapper (no LLM needed)."""
        descriptions = []
        for utt in target_utts:
            subreddit = utt.get(SUBREDDIT_KEY)
            if subreddit:
                desc = self.subreddit_topic_mapper.get_public_description(subreddit)
                descriptions.append(desc)
            else:
                descriptions.append(None)
        return descriptions

    def _get_progenitor_contexts(self,
                                  target_utts: list[dict],
                                  id_to_utt: dict[str, dict],
                                  force: bool) -> list[str | None]:
        """
        Generate progenitor context summaries using LLM.

        For each utterance, finds the top-level post (progenitor) and generates
        a 1-sentence summary. If the utterance IS the progenitor, returns special message.
        """
        # Build prompts
        requests = []
        utt_id_list = []

        for utt in target_utts:
            utt_id = utt[ID_KEY]
            utt_id_list.append(utt_id)

            # Find progenitor by traversing ancestor chain
            progenitor = self._get_progenitor(utt, id_to_utt)

            # Check if current utterance is the progenitor
            if progenitor is None or progenitor[ID_KEY] == utt_id:
                # Skip LLM call for top-level posts
                continue

            # Build prompt for progenitor summarization
            progenitor_text = progenitor.get(TEXT_KEY, "")
            if not progenitor_text.strip():
                continue

            # Use template to build prompt
            user_prompt = self.progenitor_template.format(progenitor_text=progenitor_text)

            requests.append(create_llm_request(
                custom_id=utt_id,
                model=self.model,
                system_prompt="",
                user_prompt=user_prompt,
                metadata={"utt_id": utt_id}
            ))

        # Call LLM
        responses = self.handler.process(
            self.model,
            requests,
            cache_key="ssf_progenitor_contexts",
            force=force
        )

        # Build response lookup
        id_to_response = {r["custom_id"]: r["response"] for r in responses}

        # Build results in original order
        results = []
        for utt in target_utts:
            utt_id = utt[ID_KEY]
            progenitor = self._get_progenitor(utt, id_to_utt)

            if progenitor is None or progenitor[ID_KEY] == utt_id:
                results.append("[SKIP] The current text is the first post in the conversation.")
            elif utt_id in id_to_response:
                results.append(id_to_response[utt_id])
            else:
                results.append("[SKIP] Details about the first post in the conversation are unavailable.")

        return results

    def _get_ancestral_contexts(self,
                                 target_utts: list[dict],
                                 id_to_utt: dict[str, dict],
                                 force: bool) -> list[str | None]:
        """
        Generate ancestral context summaries using LLM.

        For each utterance, extracts k most recent ancestors and generates
        a summary of the conversation chain.
        """
        requests = []
        utt_id_list = []

        for utt in target_utts:
            utt_id = utt[ID_KEY]
            utt_id_list.append(utt_id)

            # Get k most recent ancestors
            ancestor_ids = utt.get(ANCESTOR_IDS_KEY, [])
            if not ancestor_ids:
                continue

            # Get convo_id (root post) to exclude it from ancestral context
            # The root post is already covered by progenitor_context
            convo_id = utt.get(CONVO_ID_KEY)

            # Filter out root post from ancestors
            non_root_ancestor_ids = [aid for aid in ancestor_ids if aid != convo_id]

            # Take last k ancestors (most recent) from non-root ancestors
            k_ancestor_ids = non_root_ancestor_ids[-self.k_ancestors:] if len(non_root_ancestor_ids) > self.k_ancestors else non_root_ancestor_ids

            # Get ancestor texts
            ancestor_texts = []
            for ancestor_id in k_ancestor_ids:
                if ancestor_id in id_to_utt:
                    text = id_to_utt[ancestor_id].get(TEXT_KEY, "").strip()
                    if text:
                        ancestor_texts.append(text)

            if not ancestor_texts:
                continue

            # Build prompt using template
            summary_count = len(ancestor_texts)
            ancestor_texts_formatted = "\n".join(f"- {text}" for text in ancestor_texts)
            user_prompt = self.ancestral_template.format(
                summary_count=summary_count,
                ancestor_texts=ancestor_texts_formatted
            )

            requests.append(create_llm_request(
                custom_id=utt_id,
                model=self.model,
                system_prompt="",
                user_prompt=user_prompt,
                metadata={"utt_id": utt_id}
            ))

        # Call LLM
        responses = self.handler.process(
            self.model,
            requests,
            cache_key="ssf_ancestral_contexts",
            force=force
        )

        # Build response lookup
        id_to_response = {r["custom_id"]: r["response"] for r in responses}

        # Build results in original order
        results = []
        for utt in target_utts:
            utt_id = utt[ID_KEY]
            if utt_id in id_to_response:
                results.append(id_to_response[utt_id])
            else:
                results.append("[SKIP] There is no prior conversational context.")

        return results

    def _get_conversation_contexts(self,
                                    ancestral_contexts: list[str],
                                    force: bool) -> list[str]:
        """
        Consolidate ancestral context into a conversation summary using LLM.

        Uses ConversationContextConsolidationPromptBuilder from SSF.
        Skips utterances with no ancestral context (progenitor is handled separately in ssf.py).
        """
        requests = []

        for i, ancestral_ctx in enumerate(ancestral_contexts):
            if ancestral_ctx is None or ancestral_ctx.startswith("[SKIP]"):
                continue

            prompt_builder = ConversationContextConsolidationPromptBuilder()
            prompt_builder.ancestral_summary(ancestral_ctx)
            # Note: We skip preceding_peers_summary since we're not using PreviousContextTransformer

            requests.append(create_llm_request(
                custom_id=str(i),
                model=self.model,
                system_prompt="",
                user_prompt=prompt_builder.build(),
                metadata={"index": i}
            ))

        # Call LLM
        responses = self.handler.process(
            self.model,
            requests,
            cache_key="ssf_conversation_contexts",
            force=force
        )

        # Build response lookup
        idx_to_response = {int(r["custom_id"]): r["response"] for r in responses}

        # Build results in original order
        results = []
        for i in range(len(ancestral_contexts)):
            if i in idx_to_response:
                results.append(idx_to_response[i])
            else:
                results.append("[SKIP] There is no prior conversational context.")

        return results

    def _get_progenitor(self, utt: dict, id_to_utt: dict[str, dict]) -> dict | None:
        """Find the top-level post (progenitor) for an utterance."""
        ancestor_ids = utt.get(ANCESTOR_IDS_KEY, [])
        if not ancestor_ids:
            # This utterance is a top-level post
            return None

        # First ancestor is the progenitor (top-level post)
        progenitor_id = ancestor_ids[0]
        return id_to_utt.get(progenitor_id)
