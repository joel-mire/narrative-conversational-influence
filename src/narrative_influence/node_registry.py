from typing import Dict, Type
from narrative_influence.node import Node
from constants import *
from common_utils import load_yaml

_NODE_CLS_DICT: Dict[str, Type[Node]] = {}
_COL_NODE_DICT: Dict[str, str] = {}

def register_node(node_name: str):
  def decorator(cls: Type[Node]):
    _NODE_CLS_DICT[node_name] = cls
    for col in cls.provides_cols:
      _COL_NODE_DICT[col] = node_name
    return cls
  return decorator

def get_node_by_name(node_name: str, dataset_name: str = "", overrides: dict | None = None) -> Node:
  """Build a node from its `nodes:` settings in config.yaml; `overrides` replaces some of them
  (e.g. the model, for a model variant)."""
  import inspect
  config = load_yaml(CONFIG_PATH)
  node_configs = config["nodes"]
  node_kwargs = {**node_configs.get(node_name, {}), **(overrides or {})}
  cls = _NODE_CLS_DICT[node_name]
  if dataset_name and "dataset_name" in inspect.signature(cls.__init__).parameters:
    node_kwargs = {**node_kwargs, "dataset_name": dataset_name}
  return cls(**node_kwargs)

def get_node_name_for_col(col: str) -> str:
  return _COL_NODE_DICT[col]

def get_cols(node_name: str) -> list[str]:
  return _NODE_CLS_DICT[node_name].provides_cols