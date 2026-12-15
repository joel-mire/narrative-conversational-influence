from constants import *
from narrative_influence.node import Node
import polars as pl
from narrative_influence.node_registry import register_node
from transformers import AutoModel, AutoTokenizer
from huggingface_hub import hf_hub_download
import torch
from torch import nn
import numpy as np
import json
import logging
from tqdm import tqdm
from common_utils import clear_gpu_memory

logger = logging.getLogger(__name__)

N_DIMS = 9
# Head order in the checkpoint's config.json "dims"; must line up with NarraBert.provides_cols
CHECKPOINT_DIMS = ["focalization", "emotion", "cognition", "change_of_state", "conflict",
                   "concreteness", "temporal_grounding", "spatial_grounding", "sensory"]


class NarrativeRoBERTa(nn.Module):
    """RoBERTa-base backbone with 9 linear regression heads on the [CLS] token.

    Mirrors the architecture from the NarraBERT training script
    (narratives_in_pretraining_data_release/src/narrabert/train_likert.py).
    """

    def __init__(self, model_name: str, n_dims: int):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden = self.backbone.config.hidden_size
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(n_dims)])

    def forward(self, input_ids, attention_mask):
        cls = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        return torch.cat([h(cls) for h in self.heads], dim=1)


@register_node("narrabert")
class NarraBert(Node):
    """
    NarraBERT narrative dimension scores (CLS-Lab/narrative-likert-roberta).

    Loads the latest checkpoint on the Hub unless `revision` pins one. The weights were
    re-released on 2026-09-07, so scores from earlier runs are not comparable with later ones.

    Reference: "Characterizing Narrative Content in Web-scale LLM Pretraining Data"

    A single RoBERTa-base model with 9 regression heads predicts 1-5 Likert scores for:
    - Agency: focalization, emotion, cognition, change_of_state, conflict
    - Setting: concreteness, temporal_grounding, spatial_grounding, sensory

    No category or overall score is computed here; common_utils.narrabert_category_exprs
    aggregates the dimensions.

    The model was trained on passages of at most 200 tokens, so texts are split into
    consecutive non-overlapping windows of max_length - 2 content tokens, covering the
    whole text. Each window is scored independently, predictions are clamped to 1-5, and
    window scores are combined per dimension according to `aggregation`:
    - "max" (default): the highest window score, i.e. the most narrative passage.
    - "mean": the average of window scores weighted by each window's content-token count.

    Column names do not encode the aggregation, so changing it on an already-scored
    dataset needs `force_nodes: [narrabert]` in config.yaml.
    """

    requires_node_names: list[str] = []

    # Order must match the model's head order (heads.0 ... heads.8)
    provides_cols: list[str] = [
        NARRABERT_FOCALIZATION_KEY,        # Agency (1-5)
        NARRABERT_EMOTION_KEY,             # Agency (1-5)
        NARRABERT_COGNITION_KEY,           # Agency (1-5)
        NARRABERT_CHANGE_OF_STATE_KEY,     # Agency (1-5)
        NARRABERT_CONFLICT_KEY,            # Agency (1-5)
        NARRABERT_CONCRETENESS_KEY,        # Setting (1-5)
        NARRABERT_TEMPORAL_GROUNDING_KEY,  # Setting (1-5)
        NARRABERT_SPATIAL_GROUNDING_KEY,   # Setting (1-5)
        NARRABERT_SENSORY_KEY,             # Setting (1-5)
    ]

    BACKBONE_HF = "roberta-base"
    AGGREGATIONS = ("max", "mean")

    def __init__(self,
                 targets: list[str],
                 hf_model: str = "CLS-Lab/narrative-likert-roberta",
                 revision: str | None = None,
                 batch_size: int = 32,
                 max_length: int = 200,
                 aggregation: str = "max",
                 device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__(targets)
        if aggregation not in self.AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {self.AGGREGATIONS}, got '{aggregation}'")
        self.hf_model = hf_model
        self.revision = revision
        self.batch_size = batch_size
        self.max_length = max_length
        self.aggregation = aggregation
        self.device = device

        # Model and tokenizer are loaded lazily
        self.model = None
        self.tokenizer = None

    def _load_model(self):
        if self.model is not None:
            return
        logger.info(f"Loading NarraBERT model from {self.hf_model} (revision={self.revision or 'latest'})...")
        # Validate against the checkpoint's own config before loading weights
        with open(hf_hub_download(repo_id=self.hf_model, filename="config.json", revision=self.revision)) as f:
            checkpoint_config = json.load(f)
        if checkpoint_config["dims"] != CHECKPOINT_DIMS:
            raise ValueError(f"{self.hf_model} head order {checkpoint_config['dims']} does not match "
                             f"expected {CHECKPOINT_DIMS}")
        if checkpoint_config["max_len"] != self.max_length:
            raise ValueError(f"{self.hf_model} was trained with max_len={checkpoint_config['max_len']}, "
                             f"but max_length={self.max_length}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.hf_model, subfolder="tokenizer",
                                                       revision=self.revision, use_fast=True)
        checkpoint_path = hf_hub_download(repo_id=self.hf_model, filename="model.pt", revision=self.revision)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if f"heads.{N_DIMS - 1}.weight" not in state_dict:
            raise ValueError(
                f"Expected {N_DIMS} regression heads in {self.hf_model} checkpoint, "
                f"but 'heads.{N_DIMS - 1}.weight' is missing"
            )
        self.model = NarrativeRoBERTa(self.BACKBONE_HF, n_dims=N_DIMS)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        logger.info("  NarraBERT model loaded")

    def _chunk_text(self, text: str) -> tuple[list[list[int]], list[int]]:
        """Split a text into non-overlapping chunks of at most max_length - 2 content
        tokens (leaving room for <s> and </s>). Returns (chunk input_ids with special
        tokens, content-token counts used as aggregation weights)."""
        content_ids = self.tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        max_content = self.max_length - 2
        chunks, weights = [], []
        for start in range(0, len(content_ids), max_content):
            chunk = content_ids[start:start + max_content]
            chunks.append([self.tokenizer.cls_token_id] + chunk + [self.tokenizer.sep_token_id])
            weights.append(len(chunk))
        return chunks, weights

    def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
        target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))
        texts = target_df[TEXT_KEY].to_list()

        if len(texts) == 0:
            return target_df.with_columns([
                pl.Series(col, [], dtype=pl.Float64) for col in self.provides_cols
            ])

        self._load_model()

        # Flatten all chunks across texts so inference can be batched efficiently
        all_chunks: list[list[int]] = []
        chunk_text_idx: list[int] = []
        chunk_weights: list[int] = []
        for text_idx, text in enumerate(texts):
            chunks, weights = self._chunk_text(text if text else "")
            for chunk, weight in zip(chunks, weights):
                all_chunks.append(chunk)
                chunk_text_idx.append(text_idx)
                chunk_weights.append(weight)

        logger.info(f"Running NarraBERT on {len(texts)} texts ({len(all_chunks)} windows, "
                    f"aggregation={self.aggregation})...")

        pad_id = self.tokenizer.pad_token_id
        chunk_preds = []
        with torch.no_grad():
            for start in tqdm(range(0, len(all_chunks), self.batch_size), desc="NarraBERT batches"):
                batch = all_chunks[start:start + self.batch_size]
                # Pad to max_length, mirroring training's padding="max_length"
                input_ids = torch.full((len(batch), self.max_length), pad_id, dtype=torch.long)
                attention_mask = torch.zeros((len(batch), self.max_length), dtype=torch.long)
                for i, chunk in enumerate(batch):
                    input_ids[i, :len(chunk)] = torch.tensor(chunk, dtype=torch.long)
                    attention_mask[i, :len(chunk)] = 1
                preds = self.model(input_ids.to(self.device), attention_mask.to(self.device))
                chunk_preds.extend(preds.cpu().numpy())

        # Clamp to the valid Likert range, matching the training eval and demo space
        chunk_preds = np.clip(np.array(chunk_preds), 1.0, 5.0)

        # Combine window scores per text and dimension. Texts with zero content tokens
        # have no windows and get null scores.
        dim_scores = np.full((len(texts), N_DIMS), np.nan)
        if self.aggregation == "max":
            for pred, text_idx in zip(chunk_preds, chunk_text_idx):
                dim_scores[text_idx] = np.fmax(dim_scores[text_idx], pred)
        else:
            # Weighted average (weights = content-token counts)
            weighted_sums = np.zeros((len(texts), N_DIMS))
            weight_totals = np.zeros(len(texts))
            for pred, text_idx, weight in zip(chunk_preds, chunk_text_idx, chunk_weights):
                weighted_sums[text_idx] += weight * pred
                weight_totals[text_idx] += weight
            has_content = weight_totals > 0
            dim_scores[has_content] = weighted_sums[has_content] / weight_totals[has_content, None]

        result_data = {ID_KEY: target_df[ID_KEY].to_list()}
        for dim_idx, col in enumerate(self.provides_cols):
            result_data[col] = dim_scores[:, dim_idx]
        result_df = pl.DataFrame(result_data).with_columns([
            pl.col(col).fill_nan(None) for col in self.provides_cols
        ])

        logger.info("\nNarraBERT inference complete!")
        for col in self.provides_cols:
            logger.info(f"  {col}: mean={result_df[col].mean():.3f}, std={result_df[col].std():.3f}")

        # Clean up model to free memory
        self.model = None
        self.tokenizer = None
        clear_gpu_memory()

        return result_df
