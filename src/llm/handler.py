from abc import ABC, abstractmethod
from llm.cache import Cache
from constants import *
import logging

logger = logging.getLogger(__name__)

def model_cache_key(model: str, cache_key: str) -> str:
  """Cache folder for one model's responses to one measure, e.g. 'Qwen__Qwen3.5-9B/stance'.
  Keying by model lets responses from different models to the same request coexist."""
  return f"{model.replace('/', '__')}/{cache_key}"

def _is_cached(cache: dict, request: dict) -> bool:
  """A cached response counts only if it was made from the same request (model, messages, settings), so
  editing a prompt can't silently reuse answers to the old one."""
  item = cache.get(request["custom_id"])
  return item is not None and item["params"] == request["params"]

class Handler(ABC):

  def __init__(self):
    self.cache = Cache(LLM_CACHE_DIR)

  def __enter__(self):
    """Context manager entry - no-op by default."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    """Context manager exit - no-op by default."""
    return False

  def process(self,
              model: str,
              requests: list[dict],
              cache_key: str,
              force: bool = False) -> list[dict]:
    """Return one response item per request, in request order (callers pair them with their inputs by
    position), answering from the cache where it can and asking the model for the rest."""
    cache_key = model_cache_key(model, cache_key)
    if force:
      self.cache.clear(cache_key)

    if not requests:
      return []

    cache = self.cache.get(cache_key)
    uncached_requests = [req for req in requests if not _is_cached(cache, req)]
    stale = sum(req["custom_id"] in cache for req in uncached_requests)

    logger.info(f"Processing {len(uncached_requests)} uncached llm requests"
                + (f" ({stale} cached with a different prompt or settings)" if stale else ""))
    items: list[dict] = self.process_chunk(model, uncached_requests) if uncached_requests else []
    self.cache.put(cache_key, items)

    updated_cache = self.cache.get(cache_key)
    missing = [request["custom_id"] for request in requests if not _is_cached(updated_cache, request)]
    if missing:
      raise RuntimeError(f"{len(missing)} of {len(requests)} requests got no response (e.g. {missing[:3]})")
    return [updated_cache[request["custom_id"]] for request in requests]

  @abstractmethod
  def process_chunk(self, model: str, requests: list[dict]) -> list[dict]:
    """Ask the model for every request; return the requests with a "response" added."""
    pass
