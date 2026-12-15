"""Helper module for stratified sampling based on mean child feature values."""

import random
import numpy as np
import polars as pl
from collections import defaultdict
from constants import *
from narrative_influence import node_registry
import logging

logger = logging.getLogger(__name__)

BUDGET_MULTIPLIER = 3  # score at most this many times as many candidate parents as the subreddit needs

def compute_mean_child_feature(candidates_df: pl.DataFrame,
                               full_df: pl.DataFrame,
                               feature_node_name: str,
                               num_samples_per_subreddit: int,
                               subreddit: str) -> dict[str, float]:
    """Compute the mean child feature score (e.g. integrative complexity) for a random subset of parent candidates.

    At most BUDGET_MULTIPLIER x num_samples_per_subreddit candidates are scored, with the feature node's own
    compute() on all of their children.

    Args:
        candidates_df: DataFrame of parent candidate utterances (potentially very large)
        full_df: Full DataFrame (needed for looking up children and their ancestors)
        feature_node_name: Name of a child-level node to compute (e.g., "integrative_complexity")
        num_samples_per_subreddit: Target number of samples per subreddit
        subreddit: Subreddit name (for logging)

    Returns:
        Dictionary mapping parent_id to mean child feature score
    """
    budget = min(num_samples_per_subreddit * BUDGET_MULTIPLIER, len(candidates_df))
    if budget < len(candidates_df):
        logger.info(f"[Stratification] {subreddit}: Limiting evaluation to {budget}/{len(candidates_df)} candidates")
        eval_candidates_df = candidates_df.sample(n=budget, shuffle=True, seed=RANDOM_SEED)
    else:
        eval_candidates_df = candidates_df

    node = node_registry.get_node_by_name(feature_node_name)

    # Collect all children that need evaluation
    parent_to_children = {}
    all_children_ids = set()

    for row in eval_candidates_df.iter_rows(named=True):
        parent_id = row[ID_KEY]
        children_ids = row.get(CHILDREN_IDS_KEY, [])
        if children_ids:
            parent_to_children[parent_id] = children_ids
            all_children_ids.update(children_ids)

    if not all_children_ids:
        logger.info(f"[Stratification] {subreddit}: No children found for candidates")
        return {}

    logger.info(f"[Stratification] {subreddit}: Evaluating {len(all_children_ids)} children from "
                f"{len(parent_to_children)} parents with '{feature_node_name}'")

    # Get the column name that this node provides
    if not node.provides_cols:
        raise ValueError(f"Node {feature_node_name} does not specify provides_cols")
    score_col = node.provides_cols[0]  # e.g., "integrativeComplexity"

    # Build evaluation DataFrame containing:
    # 1. All children (marked as "child" function)
    # 2. All their ancestors (the node may need them as context, e.g. IC rates each child against its parent)

    # Get all ancestor IDs needed for the children
    all_needed_ids = set(all_children_ids)
    children_df = full_df.filter(pl.col(ID_KEY).is_in(all_children_ids))

    for row in children_df.iter_rows(named=True):
        ancestor_ids = row.get(ANCESTOR_IDS_KEY, [])
        all_needed_ids.update(ancestor_ids)

    # Filter to needed utterances and mark children with "child" function
    eval_df = full_df.filter(pl.col(ID_KEY).is_in(all_needed_ids))
    # Add function column marking children (function column doesn't exist yet during sampling)
    eval_df = eval_df.with_columns([
        pl.when(pl.col(ID_KEY).is_in(all_children_ids))
          .then(pl.lit("child"))
          .otherwise(None)
          .alias(FUNCTION_KEY)
    ])

    # Set node to target children
    node.targets = ["child"]

    # Compute scores
    scores_df = node.compute(eval_df)

    # Build child_id -> score mapping
    child_to_score = dict(zip(scores_df[ID_KEY], scores_df[score_col]))

    # Compute mean score per parent
    parent_mean_scores = {}
    for parent_id, children_ids in parent_to_children.items():
        child_scores = [
            child_to_score[cid]
            for cid in children_ids
            if cid in child_to_score
        ]
        if child_scores:
            parent_mean_scores[parent_id] = float(np.mean(child_scores))

    logger.info(f"[Stratification] {subreddit}: Computed mean scores for {len(parent_mean_scores)} parents")

    # Show score distribution
    if parent_mean_scores:
        scores = list(parent_mean_scores.values())
        logger.info(f"[Stratification] {subreddit}: Score distribution - min: {min(scores):.3f}, max: {max(scores):.3f}, mean: {np.mean(scores):.3f}, median: {np.median(scores):.3f}")

    return parent_mean_scores


def stratified_sample_from_bins(
    parent_mean_scores: dict[str, float],
    stratify_config: dict,
    num_samples: int,
    subreddit: str
) -> set[str]:
    """Sample parent IDs using stratified sampling with iterative deficit redistribution.

    Uses equal-width binning with deficit redistribution to nearest neighbors.

    Args:
        parent_mean_scores: Dict mapping parent_id to mean child feature score
        stratify_config: Config dict with keys: n_bins, value_range
        num_samples: Total number of samples to draw
        subreddit: Subreddit name (for logging)

    Returns:
        Set of sampled parent IDs
    """
    if not parent_mean_scores:
        logger.info(f"[Stratification] {subreddit}: No parent scores available, returning empty set")
        return set()

    # Create bins
    n_bins = stratify_config["n_bins"]
    bin_edges = np.linspace(
        stratify_config["value_range"][0],
        stratify_config["value_range"][1],
        n_bins + 1
    )

    # Assign parents to bins
    parent_ids = list(parent_mean_scores.keys())
    scores = [parent_mean_scores[pid] for pid in parent_ids]

    # Use digitize to get numeric bin indices
    bin_assignments = np.digitize(scores, bin_edges) - 1
    # Clip to valid range [0, n_bins-1]
    bin_assignments = np.clip(bin_assignments, 0, n_bins - 1).tolist()

    # Group parents by bin
    bins = defaultdict(list)
    for parent_id, bin_idx in zip(parent_ids, bin_assignments):
        if bin_idx is not None:
            bins[bin_idx].append(parent_id)

    # Log bin distribution
    bin_sizes = {bin_idx: len(parents) for bin_idx, parents in bins.items()}
    logger.info(f"[Stratification] {subreddit}: Bin distribution: {bin_sizes}")

    # Initialize sampling state
    target_per_bin = num_samples // n_bins
    sampled_ids = set()
    remaining_in_bin = {}  # How many parents left in each bin
    deficits = {}  # How many more we need from each bin

    # First pass: sample target_per_bin from each bin
    for bin_idx in range(n_bins):
        bin_parents = bins.get(bin_idx, [])

        if len(bin_parents) >= target_per_bin:
            # Sample target amount
            sampled = random.sample(bin_parents, target_per_bin)
            sampled_ids.update(sampled)
            remaining_in_bin[bin_idx] = len(bin_parents) - target_per_bin
            deficits[bin_idx] = 0
        else:
            # Take all and track deficit
            sampled_ids.update(bin_parents)
            remaining_in_bin[bin_idx] = 0
            deficits[bin_idx] = target_per_bin - len(bin_parents)

    logger.info(f"[Stratification] {subreddit}: After first pass - sampled {len(sampled_ids)}, deficits: {deficits}")

    # Iterative deficit redistribution
    max_iterations = n_bins * 2  # Safety limit
    iteration = 0

    while any(d > 0 for d in deficits.values()) and any(r > 0 for r in remaining_in_bin.values()) and iteration < max_iterations:
        iteration += 1
        resolved_any = False

        for bin_idx in range(n_bins):
            if deficits[bin_idx] == 0:
                continue

            remaining_deficit = deficits[bin_idx]

            # Search for nearest neighbors with capacity
            for radius in range(1, n_bins):
                neighbors = []

                left_idx = bin_idx - radius
                right_idx = bin_idx + radius

                if left_idx >= 0 and remaining_in_bin.get(left_idx, 0) > 0:
                    neighbors.append(left_idx)
                if right_idx < n_bins and remaining_in_bin.get(right_idx, 0) > 0:
                    neighbors.append(right_idx)

                if not neighbors:
                    continue

                # Distribute deficit among neighbors
                if len(neighbors) == 1:
                    neighbor_idx = neighbors[0]
                    transfer = min(remaining_deficit, remaining_in_bin[neighbor_idx])

                    # Sample additional from neighbor
                    _sample_additional_from_bin(bins[neighbor_idx], transfer, sampled_ids)

                    remaining_deficit -= transfer
                    remaining_in_bin[neighbor_idx] -= transfer
                    resolved_any = True

                elif len(neighbors) == 2:
                    left_idx, right_idx = neighbors

                    # Equal split of deficit
                    left_share = remaining_deficit // 2
                    right_share = remaining_deficit - left_share

                    # Take from left
                    left_take = min(left_share, remaining_in_bin[left_idx])
                    _sample_additional_from_bin(bins[left_idx], left_take, sampled_ids)
                    remaining_deficit -= left_take
                    remaining_in_bin[left_idx] -= left_take

                    # Take from right
                    right_take = min(right_share, remaining_in_bin[right_idx])
                    _sample_additional_from_bin(bins[right_idx], right_take, sampled_ids)
                    remaining_deficit -= right_take
                    remaining_in_bin[right_idx] -= right_take

                    resolved_any = True

                if remaining_deficit == 0:
                    break

            # Update deficit for this bin
            deficits[bin_idx] = remaining_deficit

        if not resolved_any:
            # No progress made, stop iterating
            break

    total_deficit = sum(deficits.values())
    if total_deficit > 0:
        logger.warning(f"[Stratification] {subreddit}: Could not fully resolve deficits. Remaining deficit: {total_deficit}")

    logger.info(f"[Stratification] {subreddit}: Final sampled {len(sampled_ids)}/{num_samples} target samples after {iteration} iterations")

    return sampled_ids


def _sample_additional_from_bin(bin_parents: list[str], count: int, already_sampled: set[str]) -> None:
    """Sample additional parents from a bin, avoiding already sampled ones.

    Args:
        bin_parents: List of all parent IDs in the bin
        count: Number of additional samples to take
        already_sampled: Set of already sampled parent IDs (updated in-place)
    """
    not_yet_sampled = [p for p in bin_parents if p not in already_sampled]
    to_sample = min(count, len(not_yet_sampled))

    if to_sample > 0:
        additional = random.sample(not_yet_sampled, to_sample)
        already_sampled.update(additional)
