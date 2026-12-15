import sys
from narrative_influence.node import Node
from constants import *
from narrative_influence.node_registry import register_node
import polars as pl
import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Add SSF src to path
sys.path.insert(0, str(SSF_SRC_DIR))

from ssf.Taxonomy import Taxonomy
from ssf.prompt_builders.InferenceGenerationPromptBuilder import InferenceGenerationPromptBuilder
from ssf.prompt_builders.InferenceClassificationPromptBuilder import InferenceClassificationPromptBuilder
from ssf.generation_strategies.configs import ModelConfig, GenerationConfig
from ssf.generation_strategies.VllmGenerationStrategy import VllmGenerationStrategy
from ssf.utils.TorchUtils import clear_torch_memory
from ssf.utils import InferenceUtils


@register_node("ssf")
class Ssf(Node):
    """
    Social Story Frames (SSF) inference generation and classification for overall_goal and narrative_intent.

    Uses SSF-generator and SSF-classifier models to generate and classify author-focused taxonomy dimensions.
    """

    requires_node_names: list[str] = ["ssf_preprocessing"]

    # Overall goal binary columns
    OVERALL_GOAL_LABELS = [
        'affirm_identity_self',
        'entertain',
        'persuade_debate',
        'provide_emotional_support',
        'provide_experiential_accounts',
        'provide_info_support',
        'request_emotional_support',
        'request_experiential_accounts',
        'request_info_support',
    ]

    # Narrative intent binary columns
    NARRATIVE_INTENT_LABELS = [
        'clarify_what_transpired',
        'convey_emotional_support_need',
        'convey_similar_experience',
        'entertain',
        'justify_challenge_offer_belief_norm',
        'release_pent_up_emotions',
        'show_identity',
    ]

    # Build provides_cols: inference columns + binary label columns
    provides_cols: list[str] = [
        OVERALL_GOAL_INFERENCE_KEY,
        # NARRATIVE_INTENT_INFERENCE_KEY,
    ] + [f'overall_goal_{label}_bin' for label in OVERALL_GOAL_LABELS]
      # + [f'narrative_intent_{label}_bin' for label in NARRATIVE_INTENT_LABELS]
    
    # SSF model configurations
    SSF_GENERATOR_HF = "joelmire/llama3.1-8b-it-ssf-generator"
    SSF_CLASSIFIER_HF = "joelmire/llama3.1-8b-it-ssf-classifier"
    BASE_MODEL_HF = "meta-llama/Llama-3.1-8B-Instruct"

    # Dimensions to process (both are author-focused)
    # DIMENSIONS = ["overall_goal", "narrative_intent"]
    DIMENSIONS = ["overall_goal"]

    def __init__(self, targets: list[str]):
        super().__init__(targets)

        # Load SSF taxonomy
        self.taxonomy = Taxonomy(taxonomy_dir=str(SSF_TAXONOMY_DIR))

        # Setup model and generation configs
        self.model_config = ModelConfig(model_name=self.BASE_MODEL_HF)
        self.generation_config = GenerationConfig(
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=512,
            batch_size=16,  # Let vLLM handle batching automatically with continuous batching
            max_model_len=4096  # Increased from 2048 to handle longer prompts
        )

        # Create cache directories for prompts and outputs
        self.cache_dir = SSF_CACHE_DIR
        self.prompts_dir = self.cache_dir / "prompts"
        self.outputs_dir = self.cache_dir / "outputs"
        self.prompts_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        # Will initialize strategies lazily to avoid loading both models at once
        self.generator_strategy = None
        self.classifier_strategy = None

    def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
        """
        Generate SSF inferences and classifications for overall_goal and narrative_intent.

        Args:
            df: DataFrame containing parent utterances with 'text', 'id', and optionally 'subreddit' columns
            force: If True, recompute even if cached results exist

        Returns:
            DataFrame with id and the 4 SSF columns
        """
        target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))

        # Convert to list of dicts for easier processing
        target_utts = target_df.to_dicts()

        # Store results by dimension
        results_by_dim = {}

        # STEP 1: Generate all inferences using generator
        logger.info("Initializing SSF-Generator...")
        self.generator_strategy = VllmGenerationStrategy(
            model_config=self.model_config,
            generation_config=self.generation_config,
            base_model_name=self.BASE_MODEL_HF,
            lora_adapter_path=self.SSF_GENERATOR_HF
        )

        for dim in self.DIMENSIONS:
            logger.info(f"Generating inferences for {dim}...")
            inferences = self._generate_inferences(target_utts, dim, force=force)
            results_by_dim[dim] = {'inferences': inferences}

        # Clean up generator memory
        logger.info("Cleaning up SSF-Generator memory...")
        clear_torch_memory(self.generator_strategy)
        self.generator_strategy = None

        # STEP 2: Classify all inferences using classifier
        logger.info("Initializing SSF-Classifier...")
        self.classifier_strategy = VllmGenerationStrategy(
            model_config=self.model_config,
            generation_config=self.generation_config,
            base_model_name=self.BASE_MODEL_HF,
            lora_adapter_path=self.SSF_CLASSIFIER_HF
        )

        for dim in self.DIMENSIONS:
            logger.info(f"Classifying inferences for {dim}...")
            labels = self._classify_inferences(results_by_dim[dim]['inferences'], dim, force=force)
            results_by_dim[dim]['labels'] = labels

        # Clean up classifier memory
        logger.info("Cleaning up SSF-Classifier memory...")
        clear_torch_memory(self.classifier_strategy)
        self.classifier_strategy = None

        # Build result dataframe
        result_data = {ID_KEY: [u[ID_KEY] for u in target_utts]}

        # Add inference columns (dict type, for reference/debugging)
        result_data[OVERALL_GOAL_INFERENCE_KEY] = [
            inf['inference'] for inf in results_by_dim['overall_goal']['inferences']
        ]
        # result_data[NARRATIVE_INTENT_INFERENCE_KEY] = [
        #     inf['inference'] for inf in results_by_dim['narrative_intent']['inferences']
        # ]

        # Flatten overall_goal labels into binary columns
        overall_goal_labels = results_by_dim['overall_goal']['labels']
        for label in self.OVERALL_GOAL_LABELS:
            col_name = f'overall_goal_{label}_bin'
            result_data[col_name] = [
                1 if label in label_list else 0
                for label_list in overall_goal_labels
            ]

        # Flatten narrative_intent labels into binary columns
        # narrative_intent_labels = results_by_dim['narrative_intent']['labels']
        # for label in self.NARRATIVE_INTENT_LABELS:
        #     col_name = f'narrative_intent_{label}_bin'
        #     result_data[col_name] = [
        #         1 if label in label_list else 0
        #         for label_list in narrative_intent_labels
        #     ]

        return pl.DataFrame(result_data)

    def _cache_complete(self, output_path: Path, target_ids: set) -> tuple[bool, list]:
        """Return (is_complete, records) where is_complete means cached IDs exactly match target_ids."""
        if not output_path.exists():
            return False, []
        records = InferenceUtils.read_jsonl(str(output_path))
        cached_ids = {r['id'] for r in records}
        return cached_ids == target_ids, records

    def _generate_inferences(self, target_utts: list[dict], dim: str, force: bool = False) -> list[dict]:
        """
        Generate inferences for a given dimension using SSF-generator.

        Returns list of dicts with 'id' and 'inference' keys.
        """
        # Get tokenizer for truncation
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.BASE_MODEL_HF, trust_remote_code=True)

        # Build prompts
        dim_prompts_list = []
        for utt in target_utts:
            # Truncate text to 1024 tokens to avoid exceeding context length
            text = utt[TEXT_KEY]
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) > 1024:
                tokens = tokens[:1024]
                text = tokenizer.decode(tokens, skip_special_tokens=True)

            prompt_builder = InferenceGenerationPromptBuilder(
                taxonomy=self.taxonomy,
                dim=dim,
                text=text,
                single_output=True
            )

            # Add subreddit context if available
            if SUBREDDIT_KEY in utt and utt[SUBREDDIT_KEY]:
                prompt_builder.community_name(utt[SUBREDDIT_KEY])

            # Add community description from preprocessing
            community_desc = utt.get("community_description")
            if community_desc:
                prompt_builder.community_description(community_desc)

            # Add progenitor context from preprocessing
            progenitor_ctx = utt.get("progenitor_context")
            if progenitor_ctx and not progenitor_ctx.startswith("[SKIP]"):
                prompt_builder.progenitor_summary(progenitor_ctx)

            # Add conversation context from preprocessing
            conversation_ctx = utt.get("conversation_context")
            if conversation_ctx and not conversation_ctx.startswith("[SKIP]"):
                prompt_builder.conversation_summary(conversation_ctx)

            prompt_text = prompt_builder.build()
            dim_prompts_list.append({"id": utt[ID_KEY], "prompt": prompt_text})

        # Save prompts to cache directory
        prompts_path = self.prompts_dir / f"generation_{dim}.jsonl"
        InferenceUtils.save_prompts_as_jsonl(dim_prompts_list, str(prompts_path))
        logger.info(f"  Saved generation prompts to {prompts_path}")

        # Generate inferences (skip if cache covers all target IDs and force=False)
        output_path = self.outputs_dir / f"generation_{dim}.jsonl"
        target_ids = {u[ID_KEY] for u in target_utts}
        complete, cached = self._cache_complete(output_path, target_ids) if not force else (False, [])
        if complete:
            logger.info(f"  Using cached generation outputs from {output_path} ({len(cached)} records)")
            outputs = cached
        else:
            logger.info(f"  Cache has {len(cached)}/{len(target_utts)} records, regenerating...")
            self.generator_strategy.generate(str(prompts_path), str(output_path))
            logger.info(f"  Saved generation outputs to {output_path}")
            outputs = InferenceUtils.read_jsonl(str(output_path))

        # Parse inferences
        inferences = []
        for output in outputs:
            try:
                parsed_output = InferenceUtils.parse_json(output['output'])
            except ValueError:
                logger.warning(f"Failed to parse JSON for id={output.get('id')}, falling back to raw text. Raw: {output['output'][:120]!r}")
                parsed_output = output['output']
            inferences.append({
                'id': output['id'],
                'inference': parsed_output
            })

        return inferences

    def _classify_inferences(self, inferences: list[dict], dim: str, force: bool = False) -> list[list[str]]:
        """
        Classify inferences for a given dimension using SSF-classifier.

        Returns list of label lists (one per inference).
        """
        # Build classification prompts
        classification_prompts = []
        for item in inferences:
            inference_text = item['inference']
            prompt_builder = InferenceClassificationPromptBuilder(
                taxonomy=self.taxonomy,
                text=inference_text,
                dim=dim,
                k=0  # Zero-shot classification
            )
            classification_prompts.append({
                "id": item['id'],
                "prompt": prompt_builder.build()
            })

        # Save prompts to cache directory
        prompts_path = self.prompts_dir / f"classification_{dim}.jsonl"
        InferenceUtils.save_prompts_as_jsonl(classification_prompts, str(prompts_path))
        logger.info(f"  Saved classification prompts to {prompts_path}")

        # Run classification (skip if cache covers all inference IDs and force=False)
        output_path = self.outputs_dir / f"classification_{dim}.jsonl"
        target_ids = {item['id'] for item in inferences}
        complete, cached = self._cache_complete(output_path, target_ids) if not force else (False, [])
        if complete:
            logger.info(f"  Using cached classification outputs from {output_path} ({len(cached)} records)")
            outputs = cached
        else:
            logger.info(f"  Cache has {len(cached)}/{len(inferences)} records, reclassifying...")
            self.classifier_strategy.generate(str(prompts_path), str(output_path))
            logger.info(f"  Saved classification outputs to {output_path}")
            outputs = InferenceUtils.read_jsonl(str(output_path))

        # Parse labels
        labels = []
        for output in outputs:
            output_text = output['output']
            parsed_labels = self._parse_labels(output_text)
            labels.append(parsed_labels)

        return labels

    def _parse_labels(self, output_text: str) -> list[str]:
        """Parse labels from classifier output JSON."""
        try:
            # Clean up output text (remove markdown code blocks if present)
            cleaned = output_text.lstrip("```json").rstrip("```").strip()
            parsed = InferenceUtils.parse_json(cleaned)
            categories = parsed.get('response', [])
            return categories if isinstance(categories, list) else ([categories] if categories else [])
        except Exception as e:
            logger.warning(f"Failed to parse labels from output: {output_text[:100]}... Error: {e}")
            return []
