from narrative_influence.filter import Filter
import polars as pl
from constants import *

EXACT_MATCH_PHRASES = [
  "",
  "deleted",
  "removed",
  "[deleted]",
  "[removed]",
  "[ deleted ]",
  "[ removed ]",
  "comment deleted",
  "comment removed",
  "post deleted",
  "post removed",
  "clean",
  "removed by moderator",
  "removed by moderators",
  "removed by the moderators",
  "removed by mods",
  "moderator removed",
  "removed for rule violation",
  "rule violation",
  "content removed",
  "edit: deleted",
  "edit: removed",
  "redacted",
  "[redacted]",
  "nuked",
  "wiped",
  "scrubbed",
  "[ removed by reddit ]"
]

ANY_OCCURRENCE_PHRASES = [
  "[deleted]",
  "[removed]",
  "[ deleted ]",
  "[ removed ]",
  "[ removed by reddit ]",
  "edit: [",
  "edit: ",
  "i am a bot"
]

class Removed(Filter):
  def apply(self, df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(
      ~pl.col("text")
      .str.strip_chars()
      .str.to_lowercase()
      .is_in(EXACT_MATCH_PHRASES)
    ).filter(
      ~pl.col("text")
      .str.to_lowercase()
      .str.contains_any(ANY_OCCURRENCE_PHRASES)
    )