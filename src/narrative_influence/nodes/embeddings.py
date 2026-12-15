import polars as pl
import logging

from constants import FUNCTION_KEY, TEXT_KEY, EMBEDDING_KEY
from narrative_influence.node import Node
from narrative_influence.node_registry import register_node

logger = logging.getLogger(__name__)


@register_node("embeddings")
class Embeddings(Node):
    """SBERT embeddings of post text, stored as List[Float32]."""

    requires_node_names: list[str] = []
    provides_cols: list[str] = [EMBEDDING_KEY]

    def __init__(self, targets: list[str], model_name: str = "all-MiniLM-L6-v2",
                 max_seq_length: int | None = None):
        super().__init__(targets)
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading SentenceTransformer model: {model_name}")
        self._model = SentenceTransformer(model_name)
        if max_seq_length is not None:
            self._model.max_seq_length = max_seq_length

    def compute(self, df: pl.DataFrame, force: bool = False) -> pl.DataFrame:
        target_df = df.filter(pl.col(FUNCTION_KEY).is_in(self.targets))
        texts = target_df[TEXT_KEY].fill_null("").to_list()
        logger.info(f"Encoding {len(texts)} texts with SBERT...")
        embeddings = self._model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        emb_series = pl.Series(
            EMBEDDING_KEY,
            [emb.tolist() for emb in embeddings],
            dtype=pl.List(pl.Float32),
        )
        return target_df.with_columns(emb_series)
