# How Do Stories Influence Online Conversations?

Code and data for the ICWSM 2027 paper. We match high- and low-narrativity Reddit posts and comments
(25,458 parents across 48 subreddits) and estimate how narrativity relates to the stance, empathy and integrative
complexity of their replies.

## Setup

Python 3.12+ with [uv](https://docs.astral.sh/uv/), and R 4.6 with renv:

```bash
uv sync --extra dev               # Python packages, including Jupyter
Rscript -e 'renv::restore()'      # R packages (the project's .Rprofile activates renv)
```

## Reproducing the results

The repo ships the scored, matched data, so the paper's tables and figures reproduce without Reddit access or a GPU:

| Step | Produces |
|---|---|
| `Rscript scripts/analysis/fit_models.R` (about an hour) | the mixed-effects models: result CSVs in `outputs/results/`, regression tables in `outputs/tables/` |
| `notebooks/03_analyze.ipynb` | the results figures and tables (`outputs/figures/`, `outputs/tables/`) |
| `notebooks/04_summarize_dataset.ipynb` | the dataset statistics (per-subreddit counts, `outputs/figures/dataset_counts_distributions.pdf`) |
| `notebooks/validation/02`–`04` | annotator agreement, model–human agreement (including GPT-5.5 and AutoIC), event-centricity agreement |

`outputs/` already holds the results, so the notebooks also run without refitting. `scripts/analysis/README.md`
describes the models and result files.

## Rebuilding the data from scratch

This needs about 100 GPU hours (NVIDIA A6000) and:

- The per-subreddit Reddit dumps from [Academic Torrents](https://academictorrents.com/details/3e3f64dee22dc304cdd2546254ca1f8e8ae542b4),
  as `<subreddit>_comments.zst` and `<subreddit>_submissions.zst` in `../torrent-downloads/reddit/subreddits24/`
  (`TORRENT_DOWNLOAD_DIR` in `src/constants.py`). When files are missing, the loader tries to queue them in a
  running Transmission client (`TORRENT_ID` in `src/constants.py`).
- The [subreddit rules table](https://github.com/sTechLab/AIRules/blob/main/rules_subreddit_set/README.md) at
  `data/subreddit_metadata/rules_subreddit_set.csv`.
- SocialStoryFrames: `git clone https://github.com/joel-mire/social-story-frames submodules/social-story-frames`.
- Access to `meta-llama/Llama-3.1-8B-Instruct` on Hugging Face (gated).
- A Perspective API key in `USER_GCLOUD_API_KEY` (the PersonalStory measure), and an OpenAI key in
  `OPENAI_API_KEY` (only for the GPT-5.5 comparison).

Then:

```bash
uv run python scripts/build_datasets.py t2           # the main sample (replays data/sampling/t2_parent_ids.csv) and its scores
uv run python scripts/build_datasets.py validation   # the annotation sample, with GPT-5.5 scores
```

and run `notebooks/02_preprocess.ipynb` (aggregation, filtering and matching) before the steps above.
`notebooks/01_select_subreddits.ipynb` documents how the 48 subreddits were chosen; `config.yaml` already lists them.

The LLM measures were scored at temperature 1.0 without a fixed seed, so re-scoring won't reproduce the shipped
scores exactly. The code loads each model's latest revision; the paper used these:

| Model | Used for | Revision |
|---|---|---|
| `Qwen/Qwen3.5-9B` | stance, empathy, IC, first person, emotional intensity, subjectivity, event centricity, SSF contexts | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| `Qwen/Qwen3-Embedding-0.6B` | parent embeddings (matching) | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| `mariaantoniak/storyseeker` | StorySeeker | `4253302856b557f549e5f918d5c4ffb395791a00` |
| `CLS-Lab/narrative-likert-roberta` | NarraBERT | `19cb8b6a379d5b8f7b7093f9fcb1ae0b413dbc60` |
| `roberta-base` | NarraBERT backbone | `e2da8e2f811d1448a5b465c236feacd80ffbac7b` |
| `sara-nabhani/ARGUS-Story` | ArgusStory | `61cea0c34cc186536d5992edbaa1615c8b2bd6a7` |
| `sara-nabhani/ARGUS-Suspense` | suspense | `8830180edcacbda64fe0732cb9418ec392d917a7` |
| `sara-nabhani/ARGUS-Curiosity` | curiosity | `556b2422d75dfa5ada11a4a62e39cd3cf295f33d` |
| `sara-nabhani/ARGUS-Agency` | (computed, not in the paper) | `3978809f83e623f56a88c7ea58040b3375c426d8` |
| `sara-nabhani/ARGUS-Event-Sequencing` | (computed, not in the paper) | `45457422feb5bf9eba8e6288b423cba83a8e4fe5` |
| `sara-nabhani/ARGUS-Surprise` | (computed, not in the paper) | `9e73048e35c1c68cda49e8c45a47540896f09f3c` |
| `meta-llama/Llama-3.1-8B-Instruct` | SSF base model | `0e9e39f249a16976918f6564b8830bc894c89659` |
| `joelmire/llama3.1-8b-it-ssf-generator` | SSF generator (LoRA) | `8346e82fb142c8a37f28fd1273d2331f1e4ed91b` |
| `joelmire/llama3.1-8b-it-ssf-classifier` | SSF intent classifier (LoRA) | `b12d8bb54b73657b321fd9a481e68b442e6867d3` |

## Data

`data/` holds Reddit post and comment IDs, subreddits and model scores, but no Reddit text or usernames; the IDs
let you recover the text from the dumps. `data/features/processed/` has the scored parents and the matched pairs,
`data/features/raw/validation.parquet` the scores for the annotation sample, `data/annotation/` the human
annotations, and `data/sampling/` the sampled parent IDs.

## License

Code: MIT (`LICENSE`). Data (`data/`): CC BY-NC 4.0 (`data/LICENSE.md`).

## Citation

```bibtex
@inproceedings{mire2027stories,
  title     = {How Do Stories Influence Online Conversations?},
  author    = {Mire, Joel and Wu, Sophie and Halevy, Karina H. and Shen, Jocelyn J. and Antoniak, Maria and
               Wilson, Steven R. and Piper, Andrew and Sap, Maarten},
  booktitle = {Proceedings of the International AAAI Conference on Web and Social Media (ICWSM)},
  year      = {2027}
}
```
