import os
# Set vLLM to use spawn for multiprocessing (required for CUDA)
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

# Set up logging FIRST, before any project imports
import logging
logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress vllm logging (after basicConfig)
logging.getLogger("vllm").setLevel(logging.WARNING)

# Now import project modules
from constants import *
from common_utils import load_yaml, get_all_metric_names, get_dataset_constructs
from narrative_influence.subreddit_topic_mapper import SubredditTopicMapper
from narrative_influence.loaders.reddit_loader import RedditLoader

# dataset name -> (config section, output path)
DATASETS = {
  "validation": ("validation_dataset", VALIDATION_PATH_RAW),
  "t2": ("two_tier_dataset", T2_PATH_RAW),
}

def build_dataset(name: str, config: dict) -> None:
  """Sample the dataset (or load it if it exists), then compute its measures, including any
  model variants it lists (e.g. GPT-5.5 scores alongside Qwen's)."""
  section, dataset_path = DATASETS[name]
  dataset_config = config[section]
  loader = RedditLoader(spec=dataset_config[DATASET_SPEC_KEY],
                        subreddit_topic_mapper=SubredditTopicMapper())
  dataset = loader.load_dataset(dataset_path=dataset_path,
                                force=dataset_config[FORCE_DATASET_KEY],
                                name=name)
  metrics = get_all_metric_names(get_dataset_constructs(dataset_config))
  model_variants = {v: config["model_variants"][v] for v in dataset_config.get("model_variants", [])}
  dataset.compute(metrics, global_force=dataset_config[FORCE_METRICS_KEY], model_variants=model_variants)

if __name__ == "__main__":
  import argparse
  parser = argparse.ArgumentParser(description="Build a dataset and compute its measures (see config.yaml).")
  parser.add_argument("dataset", choices=list(DATASETS))
  build_dataset(parser.parse_args().dataset, load_yaml(CONFIG_PATH))
