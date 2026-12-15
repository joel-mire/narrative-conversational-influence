from pathlib import Path
import json
from typing import Any

class Cache:

  def __init__(self, cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)
    self.cache_dir = cache_dir

  def get(self, key: str):
    cache_path = self._get_cache_path(key)
    if not cache_path.exists():
      return {}
    cache = {}
    with open(cache_path, "r") as f:
      for line in f:
        item = json.loads(line)
        cache[item["custom_id"]] = item
    return cache

  def _get_cache_path(self, key: str) -> Path:
    cache_path = self.cache_dir / key
    cache_path.mkdir(parents=True, exist_ok=True)
    return cache_path / "cache.jsonl"    
  
  def put(self, key: str, items: list[dict[str, Any]]) -> None:
    cache_path = self._get_cache_path(key)
    cache = self.get(key)
    for item in items:
      cache[item["custom_id"]] = item
    with open(cache_path, "w") as f:
      for item in cache.values():
        f.write(json.dumps(item) + "\n")

  def clear(self, key: str) -> None:
    cache_path = self._get_cache_path(key)
    if cache_path.exists():
      cache_path.unlink()


