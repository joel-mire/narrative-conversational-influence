from pathlib import Path
import polars as pl
from narrative_influence import node_registry
from constants import *
from common_utils import load_yaml, save_df, variant_col

def _build_node_columns_dict(columns: set[str]) -> dict[str, set[str]]:
  node_columns_dict = {}
  for col in columns:
    node_name = node_registry.get_node_name_for_col(col)
    if node_name not in node_columns_dict:
      node_columns_dict[node_name] = set()
    node_columns_dict[node_name].add(col)
  return node_columns_dict

class Dataset:

  def __init__(self, dataset_path: Path, name: str = ""):
    self.dataset_path = dataset_path
    self.name = name
    self.df = pl.read_parquet(self.dataset_path)
    self.config = load_yaml(CONFIG_PATH)

  def compute(self,
              columns: set[str],
              global_force: bool = False,
              model_variants: dict[str, dict] | None = None) -> pl.DataFrame:
    """Compute the nodes behind `columns` with their `nodes:` settings, then, for each model variant
    ({name: {model, handler_strategy, nodes}}), recompute the listed nodes with the variant's
    settings into `<col>__<name>` columns, alongside the main ones."""
    node_columns_dict = _build_node_columns_dict(columns)
    for node_name in node_columns_dict:
      self._compute_node(node_name, force=global_force)
    for variant, spec in (model_variants or {}).items():
      overrides = {k: v for k, v in spec.items() if k != "nodes"}
      for node_name in spec["nodes"]:
        if node_name in node_columns_dict:
          self._compute_variant_node(node_name, variant, overrides, force=global_force)
    return self

  def _compute_variant_node(self, node_name: str, variant: str, overrides: dict, force: bool) -> None:
    variant_cols = [variant_col(c, variant) for c in node_registry.get_cols(node_name)]
    if all(c in self.df.columns for c in variant_cols) and not force:
      return
    node = node_registry.get_node_by_name(node_name, dataset_name=self.name, overrides=overrides)
    # Dependencies (e.g. the narrativity scores is_first_person filters on) use the main settings
    for dep_node_name in node.requires_node_names:
      self._compute_node(dep_node_name, force=False)
    # Hide the main model's columns (and any earlier variant run) so the node's own join can't collide
    input_df = self.df.drop([c for c in node.provides_cols + variant_cols if c in self.df.columns])
    target_df = node.compute(input_df, force=force)
    renamed = target_df.select([ID_KEY] + node.provides_cols).rename(
        {c: variant_col(c, variant) for c in node.provides_cols})
    self.df = self.df.drop([c for c in variant_cols if c in self.df.columns]).join(renamed, on=ID_KEY, how="left")
    save_df(self.df, self.dataset_path)

  def _should_force_node(self, node_name: str, global_force: bool) -> bool:
    force_node_names = self.config.get("force_nodes", [])
    return global_force or node_name in force_node_names
  
  def _compute_node(self,
                    node_name: str,
                    force: bool) -> None:
    # Get effective force flag (node-specific can override global)
    effective_force = self._should_force_node(node_name, force)

    if self._have_computed_node(node_name) and not effective_force:
      return
    node = node_registry.get_node_by_name(node_name, dataset_name=self.name)
    # Pass the global flag, not effective_force: a node in force_nodes doesn't force its
    # dependencies; list them in force_nodes too to recompute them
    for dep_node_name in node.requires_node_names:
      self._compute_node(dep_node_name, force=force)

    # Drop existing columns before passing to compute to avoid duplicate
    # column conflicts when the node joins its results back onto target_df
    existing_cols_to_drop = [col for col in node.provides_cols if col in self.df.columns]
    if existing_cols_to_drop:
      self.df = self.df.drop(existing_cols_to_drop)

    # Pass full dataframe to node (it needs to access parents/ancestors/etc)
    # Node will filter to targets internally and return only target rows
    target_df = node.compute(self.df, force=effective_force)

    # merge results back to full df
    cols_to_join = [ID_KEY] + node.provides_cols
    self.df = self.df.join(target_df.select(cols_to_join), on=ID_KEY, how="left")
    save_df(self.df, self.dataset_path)

  def _have_computed_node(self, node_name: str) -> bool:
    cols = node_registry.get_cols(node_name)
    return all(col in self.df.columns for col in cols)