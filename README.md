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

The repo ships the scored, matched data, so the paper's results reproduce without Reddit access or a GPU:

| Step | Produces |
|---|---|
| `Rscript scripts/analysis/fit_models.R` (about an hour) | the mixed-effects models: result CSVs in `outputs/results/`, regression tables in `outputs/tables/` |
| `notebooks/03_analyze.ipynb` | the results figures and tables |
| `notebooks/04_summarize_dataset.ipynb` | the dataset statistics |

`outputs/` already holds the results, so the notebooks also run without refitting. `scripts/analysis/README.md`
describes the models and result files.

## Rebuilding the data from scratch

This needs about 100 GPU hours and:

- The per-subreddit Reddit dumps from [Academic Torrents](https://academictorrents.com/details/3e3f64dee22dc304cdd2546254ca1f8e8ae542b4),
  in `../torrent-downloads/reddit/subreddits24/` (`TORRENT_DOWNLOAD_DIR` in `src/constants.py`).
- The [subreddit rules table](https://github.com/sTechLab/AIRules/blob/main/rules_subreddit_set/README.md) at
  `data/subreddit_metadata/rules_subreddit_set.csv`.
- SocialStoryFrames: `git clone https://github.com/joel-mire/social-story-frames submodules/social-story-frames`.
- Access to `meta-llama/Llama-3.1-8B-Instruct` on Hugging Face, and a Perspective API key in `USER_GCLOUD_API_KEY`.

Then run `uv run python scripts/build_datasets.py t2` and `notebooks/02_preprocess.ipynb` before the steps above.

The paper used these model revisions:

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
| `meta-llama/Llama-3.1-8B-Instruct` | SSF base model | `0e9e39f249a16976918f6564b8830bc894c89659` |
| `joelmire/llama3.1-8b-it-ssf-generator` | SSF generator (LoRA) | `8346e82fb142c8a37f28fd1273d2331f1e4ed91b` |
| `joelmire/llama3.1-8b-it-ssf-classifier` | SSF intent classifier (LoRA) | `b12d8bb54b73657b321fd9a481e68b442e6867d3` |

## Data

`data/` holds Reddit post and comment IDs, subreddits and model scores, but no Reddit text or usernames; the IDs
let you recover the text from the dumps. `data/features/processed/` has the scored parents and the matched pairs,
and `data/sampling/` the sampled parent IDs.

## License

Code: MIT (`LICENSE`). Data (`data/`): CC BY-NC 4.0 (`data/LICENSE.md`).

## Citation

Coming soon.
