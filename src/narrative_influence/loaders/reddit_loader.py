from narrative_influence.loader import Loader
from narrative_influence.subreddit_topic_mapper import SubredditTopicMapper
from typing import Dict, Any
import polars as pl
import subprocess
from common_utils import load_json
from constants import *
from joblib import Parallel, delayed
import orjson
import json
import zstandard
from typing import BinaryIO, Iterator
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)

POST_HINT_MEDIA_FLAGS = set(["image", "rich:video", "link", "hosted:video", "video", "gallery"])

def _get_zst_json_stream(f: BinaryIO,
                         chunk_size: int = DECOMPRESSION_CHUNK_SIZE) -> Iterator[dict]:
    """
    Stream JSON records from a zstandard-compressed file.

    Efficiently decompresses .zst files in chunks and yields parsed JSON objects.
    Adapted from arctic_shift for optimal performance on Reddit data archives.

    The file contains newline-delimited JSON records. This function handles records
    that may span chunk boundaries by maintaining a buffer of incomplete lines.

    Args:
        f: Binary file handle to .zst file
        chunk_size: Size of decompression chunks (default: 10MB)

    Yields:
        Parsed JSON dictionaries
    """
    decompressor = zstandard.ZstdDecompressor(max_window_size=2**31)
    current_string = ""

    def yield_lines_json():
      """
      Parse complete lines from buffer, keeping incomplete final line.

      Example: if current_string = '{"id":1}\n{"id":2}\n{"id"'
      - Yields record 1 and 2
      - Sets current_string = '{"id"' (incomplete line after last \n)
      """
      nonlocal current_string
      lines = current_string.split("\n")
      current_string = lines[-1]  # Keep fragment after last newline
      for line in lines[:-1]:  # Process all complete lines
        try:
          yield _parse_json(line)
        except (json.JSONDecodeError, orjson.JSONDecodeError):
          logger.error(f"Error parsing line: {line[:100]}...", exc_info=True)
          continue

    zst_reader = decompressor.stream_reader(f)

    # Main decompression loop: process chunks and yield complete lines
    while True:
      chunk = zst_reader.read(chunk_size)
      if not chunk:
        break
      current_string += chunk.decode("utf-8", "replace")
      yield from yield_lines_json()

    # Process complete lines from final chunk
    # Example: if last chunk added '{"id":3}\n{"id":4}\n' to buffer
    # This yields records 3 and 4, leaving current_string = ''
    yield from yield_lines_json()

    # Handle final incomplete line (file doesn't end with \n)
    # Example: if file ended with '{"id":5}' (no trailing newline)
    # current_string = '{"id":5}' after previous step, so parse it here
    if len(current_string) > 0:
      try:
        yield _parse_json(current_string)
      except (json.JSONDecodeError, orjson.JSONDecodeError):
        logger.error(f"Error parsing final line: {current_string[:100]}...", exc_info=True)

def _parse_json(line: str) -> dict:
    return orjson.loads(line)
       
class RedditLoader(Loader):

  def __init__(self,
               spec: Dict[str, Any], 
               subreddit_topic_mapper: SubredditTopicMapper):
    super().__init__(spec, subreddit_topic_mapper)
    self.subreddit_metadata = load_json(CLEAN_TORRENTED_SUBREDDIT_METADATA_PATH)

  def load_df(self) -> pl.DataFrame:
    self._ensure_files_downloaded()
    spec_subreddit_to_topic = {
      sub: topic
      for topic, subs in self.topic_subreddits_dict.items()
      for sub in subs
    }
    subreddit_topic_pairs = [
      (subreddit_name, self.subreddit_topic_mapper.get_topic(subreddit_name) if subreddit_name in self.subreddit_topic_mapper.get_available_subreddits() else spec_subreddit_to_topic[subreddit_name])
      for subreddit_name in self.all_subreddits
    ]
    # One subreddit per worker, on every CPU. Each subreddit can be millions of records, so lower
    # n_jobs if large subreddits run out of memory
    dfs = Parallel(n_jobs=-1, backend='loky', verbose=10)(
      delayed(self._process_subreddit)(subreddit_name, topic)
      for subreddit_name, topic in subreddit_topic_pairs
    )

    # Concatenate all subreddit DataFrames
    logger.info("Concatenating all subreddit DataFrames...")
    df = pl.concat(dfs, how="vertical")
    logger.info(f"Final combined DataFrame: {len(df)} records")
    return df
  
  def _ensure_files_downloaded(self) -> None:
    missing_file_indices = self._get_missing_file_indices()
    if not missing_file_indices:
      return
    ranges = self._queue_file_downloads(missing_file_indices)

    raise RuntimeError(
      f"Subreddit files not ready - downloads have been queued.\n"
      f"Queued indices: {', '.join(f'{l}-{h}' if l != h else str(l) for l, h in ranges)}\n"
      f"The downloads have been started in transmission. Please wait for them to complete, then re-run this script.\n"
      f"To check download progress:\n"
      f"  transmission-remote -t {TORRENT_ID} -i\n"
      f"Files will be downloaded to: {TORRENT_DOWNLOAD_DIR}"
    )

  def _get_missing_file_indices(self):
    missing_indices = []
    for subreddit in self.all_subreddits:
      comments_exists, submissions_exists = self._check_files_exist(subreddit)
      metadata = self.subreddit_metadata[subreddit]
      idx_comments = metadata['idx_comments']
      idx_submissions = metadata['idx_submissions']
      if not comments_exists:
        missing_indices.append(idx_comments)
      if not submissions_exists:
        missing_indices.append(idx_submissions)
    return missing_indices
  
  def _check_files_exist(self, subreddit: str) -> tuple[bool, bool]:
    comments_path = self._get_file_path(subreddit, "comments")
    posts_path = self._get_file_path(subreddit, "submissions")
    return comments_path.exists(), posts_path.exists()
  
  def _get_file_path(self, subreddit: str, file_type: str) -> Path:
    return TORRENT_DOWNLOAD_DIR / f"{subreddit}_{file_type}.zst"

  def _queue_file_downloads(self, file_indices: list[int]) -> list[tuple[int, int]]:
    file_indices.sort()
    ranges = self._group_indices_into_ranges(file_indices)
    for lower_idx, higher_idx in ranges:
        range_str = f"{lower_idx}-{higher_idx}" if lower_idx != higher_idx else str(lower_idx)
        cmd = ["transmission-remote", "-t", str(TORRENT_ID), "-g", range_str]
        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to queue downloads: {e.stderr}")
    return ranges

  def _group_indices_into_ranges(self, indices: list[int]) -> list[tuple[int, int]]:
    ranges = []
    if not indices:
      return ranges
    current_range = [indices[0], indices[0]]
    for idx in indices[1:]:
      if idx == current_range[1] + 1:
        current_range[1] = idx
      else:
        ranges.append(tuple(current_range))
        current_range = [idx, idx]
    ranges.append(tuple(current_range))
    return ranges

  def _process_subreddit(self, subreddit_name: str, topic: str) -> pl.DataFrame:
    # Process files in batches to reduce memory usage
    BATCH_SIZE = 100_000  # Process 100k records at a time

    # Define schema explicitly to prevent type inference issues
    schema = {
      ID_KEY: pl.Utf8,
      SPEAKER_ID_KEY: pl.Utf8,
      SUBREDDIT_KEY: pl.Utf8,
      TIMESTAMP_KEY: pl.Int64,
      SCORE_KEY: pl.Int64,
      TOPIC_KEY: pl.Utf8,
      TEXT_KEY: pl.Utf8,
      PARENT_ID_KEY: pl.Utf8,
      CONVO_ID_KEY: pl.Utf8
    }

    filtered_dfs = []

    for file_type in ["comments", "submissions"]:
      file_path = self._get_file_path(subreddit_name, file_type)
      records_batch = []

      with open(file_path, "rb") as f:
        json_stream = _get_zst_json_stream(f)
        for row in tqdm(json_stream, desc=f"{subreddit_name}/{file_type}", unit=" records"):
          try:
            record = self._build_record(row, file_type, subreddit_name, topic)
            if record is not None:
              records_batch.append(record)

              # Process batch when it reaches threshold
              if len(records_batch) >= BATCH_SIZE:
                batch_df = pl.DataFrame(records_batch, schema=schema)
                batch_df = self.filter_pipeline.apply_stream_time(batch_df)
                filtered_dfs.append(batch_df)
                records_batch = []  # Clear batch

          except KeyError as e:
            logger.warning(f"Missing field {e} in record, skipping")
            continue

      # Process final batch
      if records_batch:
        batch_df = pl.DataFrame(records_batch, schema=schema)
        batch_df = self.filter_pipeline.apply_stream_time(batch_df)
        filtered_dfs.append(batch_df)

    # Concatenate all filtered batches
    logger.info(f"[{subreddit_name}] Concatenating {len(filtered_dfs)} filtered batches...")
    df = pl.concat(filtered_dfs, how="vertical")
    logger.info(f"[{subreddit_name}] After stream-time filters: {len(df)} records")

    # Apply post-stream filters that need full dataset
    df = self.filter_pipeline.apply_post_stream_time(df)
    logger.info(f"[{subreddit_name}] Final: {len(df)} records")

    return df
  
  def _build_record(self, 
                    row: dict, 
                    file_type: str, 
                    subreddit: str, 
                    topic: str) -> dict:
    if "post_hint" in row and row["post_hint"] in POST_HINT_MEDIA_FLAGS:
      return None # signal to caller to skip this record
  
    created_utc = row["created_utc"]
    if isinstance(created_utc, str):
        created_utc = int(created_utc)

    record = {
        ID_KEY: row["id"],
        SPEAKER_ID_KEY: row["author"],
        SUBREDDIT_KEY: subreddit,
        TIMESTAMP_KEY: created_utc,
        SCORE_KEY: row["score"],
        TOPIC_KEY: topic
    }

    if file_type == "submissions":
      # For posts, use title + selftext
      title = row["title"]
      body = row["selftext"]
      if not (body and body.strip()):  # link-only
        return None # signal to caller to skip this record
      combined_text = f"{title}\n\n{body}".strip()
      record[TEXT_KEY] = combined_text
      record[PARENT_ID_KEY] = None
      record[CONVO_ID_KEY] = row["id"]
    else:
      record[TEXT_KEY] = row["body"]
      # Strip Reddit's type prefix (t1_, t3_, etc) from parent_id and link_id
      parent_id_full = str(row["parent_id"])
      if "_" not in parent_id_full:
        return None
      record[PARENT_ID_KEY] = parent_id_full.split("_", 1)[1]
      link_id_full = str(row["link_id"])
      record[CONVO_ID_KEY] = link_id_full.split("_", 1)[1]

    return record
