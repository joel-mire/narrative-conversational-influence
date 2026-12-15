from constants import *
from narrative_influence.node import Node
import polars as pl
from narrative_influence.node_registry import register_node
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
import logging
from common_utils import clear_gpu_memory

logger = logging.getLogger(__name__)


def expected_likert(probs, is_story=False):
    """Compute expected value from probability distribution.

    For story (binary): E[X] = 0*p[0] + 1*p[1] (range: 0-1)
    For others (5-class): E[X] = 1*p[0] + 2*p[1] + 3*p[2] + 4*p[3] + 5*p[4] (range: 1-5)
    """
    if is_story:
        values = np.array([0.0, 1.0])
    else:
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    if len(probs.shape) == 1:
        return float(np.dot(probs, values))
    else:
        return probs @ values


@register_node("argus")
class Argus(Node):
    """
    ARGUS models for story classification, agency, event sequencing, and narrative engagement.

    Reference: "ARGUS: Measuring Personal Narratives and Event Sequencing in Online Communities"

    Implements six models:
    - ARGUS-Story: Binary classifier (0=not story, 1=story)
    - ARGUS-Agency: 5-class Likert scale (1-5, measuring personal agency)
    - ARGUS-Event-Sequencing: 5-class Likert scale (1-5, measuring event sequencing complexity)
    - ARGUS-Surprise: 5-class Likert scale (1-5, measuring surprise in narrative)
    - ARGUS-Suspense: 5-class Likert scale (1-5, measuring suspense in narrative)
    - ARGUS-Curiosity: 5-class Likert scale (1-5, measuring curiosity evoked)

    All models use temperature calibration for better probability estimates.
    Outputs only the expected values (aggregate scores) for each model.
    """

    requires_node_names: list[str] = []

    # Only provide expected value columns (calibrated, but without _cal suffix)
    provides_cols: list[str] = [
        ARGUS_STORY_KEY,      # Expected value for story (range: 0-1)
        ARGUS_AGENCY_KEY,     # Expected value for agency (range: 1-5)
        ARGUS_EVENT_SEQ_KEY,  # Expected value for event sequencing (range: 1-5)
        ARGUS_SURPRISE_KEY,   # Expected value for surprise (range: 1-5)
        ARGUS_SUSPENSE_KEY,   # Expected value for suspense (range: 1-5)
        ARGUS_CURIOSITY_KEY,  # Expected value for curiosity (range: 1-5)
    ]

    # ARGUS model names on HuggingFace
    ARGUS_STORY_HF = "sara-nabhani/ARGUS-Story"
    ARGUS_AGENCY_HF = "sara-nabhani/ARGUS-Agency"
    ARGUS_EVENT_SEQ_HF = "sara-nabhani/ARGUS-Event-Sequencing"
    ARGUS_SURPRISE_HF = "sara-nabhani/ARGUS-Surprise"
    ARGUS_SUSPENSE_HF = "sara-nabhani/ARGUS-Suspense"
    ARGUS_CURIOSITY_HF = "sara-nabhani/ARGUS-Curiosity"

    def __init__(self,
                 targets: list[str],
                 batch_size: int = 32,
                 max_length: int = 512,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__(targets)
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device

        # Models and tokenizers will be loaded lazily
        self.models = {}
        self.tokenizers = {}
        self.temperatures = {}

    def _load_model(self, model_name: str, model_hf: str, num_labels: int):
        """Load ARGUS model and tokenizer.

        Args:
            model_name: Name identifier for the model (e.g., 'story', 'agency')
            model_hf: HuggingFace model path
            num_labels: Number of labels (2 for binary, 5 for Likert)
        """
        if model_name not in self.models:
            logger.info(f"Loading ARGUS-{model_name.title()} model from {model_hf}...")
            self.tokenizers[model_name] = AutoTokenizer.from_pretrained(model_hf, use_fast=True)
            self.models[model_name] = AutoModelForSequenceClassification.from_pretrained(
                model_hf, num_labels=num_labels
            )
            self.models[model_name].to(self.device)
            self.models[model_name].eval()
            self.temperatures[model_name] = getattr(self.models[model_name].config, "temperature", 1.0)
            logger.info(f"  {model_name.title()} model loaded (temperature={self.temperatures[model_name]:.6f})")

    def _run_inference(self, texts: list[str], model, tokenizer, temperature: float, is_story: bool = False):
        """Run inference on a list of texts using the specified model.

        Args:
            texts: List of text strings to classify
            model: The transformer model to use
            tokenizer: The tokenizer for the model
            temperature: Temperature for calibration
            is_story: Whether this is the story model (binary) or not (5-class)

        Returns:
            Array of expected values (calibrated)
        """
        probs_all_cal = []

        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = texts[start:start + self.batch_size]

                # Tokenize
                enc = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}

                # Get logits
                logits = model(**enc).logits

                # Calibrated probabilities (with temperature)
                logits_cal = logits / temperature
                probs_cal = torch.softmax(logits_cal, dim=-1)
                probs_all_cal.extend(probs_cal.cpu().numpy())

        # Convert to numpy array
        probs_cal = np.array(probs_all_cal)

        # Compute expected values (calibrated)
        expected_cal = np.array([expected_likert(probs, is_story=is_story) for probs in probs_cal])

        return expected_cal

    def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
        """Compute ARGUS metrics for all six models.

        Args:
            df: DataFrame with text column
            force: If True, recompute even if cached results exist

        Returns:
            DataFrame with ARGUS expected value predictions (calibrated)
        """
        target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))
        texts = target_df[TEXT_KEY].to_list()

        if len(texts) == 0:
            # Return empty dataframe with correct schema
            return target_df.with_columns([
                pl.Series(col, [], dtype=pl.Float64) for col in self.provides_cols
            ])

        result_data = {ID_KEY: target_df[ID_KEY].to_list()}

        # Define all models to run
        models_config = [
            ('story', self.ARGUS_STORY_HF, 2, ARGUS_STORY_KEY, True),
            ('agency', self.ARGUS_AGENCY_HF, 5, ARGUS_AGENCY_KEY, False),
            ('event_seq', self.ARGUS_EVENT_SEQ_HF, 5, ARGUS_EVENT_SEQ_KEY, False),
            ('surprise', self.ARGUS_SURPRISE_HF, 5, ARGUS_SURPRISE_KEY, False),
            ('suspense', self.ARGUS_SUSPENSE_HF, 5, ARGUS_SUSPENSE_KEY, False),
            ('curiosity', self.ARGUS_CURIOSITY_HF, 5, ARGUS_CURIOSITY_KEY, False),
        ]

        # Run each model
        stats = {}
        for model_name, model_hf, num_labels, result_key, is_story in models_config:
            logger.info(f"Running ARGUS-{model_name.replace('_', '-').title()} on {len(texts)} texts...")
            self._load_model(model_name, model_hf, num_labels)
            expected = self._run_inference(
                texts,
                self.models[model_name],
                self.tokenizers[model_name],
                self.temperatures[model_name],
                is_story=is_story
            )
            result_data[result_key] = expected
            stats[model_name] = (expected.mean(), expected.std())

            # Clean up model immediately after use to free memory
            del self.models[model_name]
            del self.tokenizers[model_name]
            del self.temperatures[model_name]
            clear_gpu_memory()
            logger.info(f"  Cleaned up {model_name} model and freed memory")

        logger.info(f"\nARGUS inference complete!")
        logger.info(f"  Story:      mean={stats['story'][0]:.3f}, std={stats['story'][1]:.3f}")
        logger.info(f"  Agency:     mean={stats['agency'][0]:.3f}, std={stats['agency'][1]:.3f}")
        logger.info(f"  Event-Seq:  mean={stats['event_seq'][0]:.3f}, std={stats['event_seq'][1]:.3f}")
        logger.info(f"  Surprise:   mean={stats['surprise'][0]:.3f}, std={stats['surprise'][1]:.3f}")
        logger.info(f"  Suspense:   mean={stats['suspense'][0]:.3f}, std={stats['suspense'][1]:.3f}")
        logger.info(f"  Curiosity:  mean={stats['curiosity'][0]:.3f}, std={stats['curiosity'][1]:.3f}")

        return pl.DataFrame(result_data)
