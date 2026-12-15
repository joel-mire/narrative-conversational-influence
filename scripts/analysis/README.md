# Analysis models

`fit_models.R` fits every mixed-effects model for the narrativity analysis and writes tidy result files;
`notebooks/03_analyze.ipynb` reads them to make tables and figures.

## Pipeline

1. `python scripts/build_datasets.py t2` samples conversations and computes features → `data/features/raw/t2.parquet`
   (`... validation` builds `data/features/raw/validation.parquet`, including the GPT-5.5 `__gpt55` columns)
2. `notebooks/02_preprocess.ipynb` aggregates, binarizes and matches → `data/features/processed/t2.parquet`
   and, per narrativity definition, two matched-pairs files named in `config.yaml`: matched across the full sample
   (`matched_pairs`, the main models) and within subreddits (`matched_pairs_within_subreddit`, the `paired` model)
3. `Rscript scripts/analysis/fit_models.R` fits the models → result CSVs in `outputs/results/`, regression tables in
   `outputs/tables/`, fitted models in `cache/model_fits/`
4. `notebooks/03_analyze.ipynb` makes the figures (`outputs/figures/`) and the remaining tables from those CSVs

Settings shared by these steps (narrativity definitions, cosine thresholds, variables, matching design) are in the
`analysis` section of `config.yaml`.

## Running

From the project root (the project's `.Rprofile` activates renv):

```bash
Rscript scripts/analysis/fit_models.R       # reuses models saved in cache/model_fits
Rscript scripts/analysis/fit_models.R --refit   # refits everything (about an hour)
```

A full fit takes about an hour and the saved models about 3 GB; rerunning from saved models (e.g. after changing
output code) takes about 15 minutes. Use `--refit` (or delete `cache/model_fits/`) after the input data or
model definitions change: saved models are reused by name, not checked against the data.

In VS Code, install the R extension (`REditorSupport.r`) to run the script line by line (Ctrl+Enter) in an R terminal
started from the project root.

## Models

Every model is fit by maximum likelihood with `lmerTest::lmer`. Because a single optimizer can stop early at a worse
fit without a warning, each model is refit with every optimizer in `lme4::allFit` and the one with the highest
log-likelihood is kept. p-values and 95% CIs use Satterthwaite degrees of freedom.

| `model` | Data | Fixed effects | Random effects |
|---|---|---|---|
| `basic` | T2 posts, without that definition's non-first-person stories (as in the matched pairs) | narrativity + post controls | (1 + narrativity \| subreddit) |
| `content` | matched pairs at `threshold` | narrativity + post controls | + (1 \| pair_id) |
| `content_intent` | matched pairs | + intents | + (1 \| pair_id) |
| `engagement` | matched pairs | narrativity × engagement features + post controls | + (1 \| pair_id) |
| `intent` | matched pairs | narrativity × intents + post controls | + (1 \| pair_id) |
| `paired` | within-subreddit pairs, story minus non-story (one row per pair) | 0 + narrativity + post controls | (0 + narrativity \| subreddit) |
| `participation` | matched pairs | as `content`, with outcome `c_logReplies` or `c_length` | + (1 \| pair_id) |

Only the models the paper reports are fit. `basic`, `content`, `content_intent` and `paired` are fit for every
narrativity measure; `engagement`, `intent` and `participation` only for the paper's main measure, StorySeeker
(`MAIN_MEASURE` in `fit_models.R`). `content` models at thresholds other than the main one form the cosine
sensitivity analysis.

`paired` is the pair fixed-effects robustness check. Each pair's story and non-story come from the same subreddit
(`02_preprocess` builds these pairs in every run, beside the main ones). Each variable keeps its name but holds the
within-pair difference. Differencing removes each pair's intercept, as pair fixed effects would, and also the
subreddit intercept, so only within-pair differences inform the narrativity coefficient. The subreddit slope stays.

`participation` asks whether narrativity relates to how people reply: `c_logReplies` is the log number of direct
replies (unstandardized, so 100 × (exp(β) − 1) is the % difference per SD of narrativity), and `c_length` is the
mean reply length (log, z-scored). Both come after the parent, so they are outcomes here and never controls. Every
sampled parent has at least one reply, so whether a post gets any reply is not observed.

## Output files

Result CSVs are in `outputs/results/`; `.tex` tables are in `outputs/tables/`.

Each row is tied to a model by `name` (`<slug>_<outcome>_<model>_<threshold or "all">`).

| File | One row per | Columns |
|---|---|---|
| `models.csv` | model | `narrativity`, `outcome`, `model`, `threshold`, `formula`, `n_obs`, `n_subreddits`, `n_pairs`, `singular`, `r2_marginal`, `r2_conditional`, `r2_status`, `var_fixed`, `var_random`, `var_residual`, `var_narrativity` |
| `fixed_effects.csv` | model × term | `estimate`, `std_error`, `df`, `t`, `p`, `ci_low`, `ci_high` |
| `random_effects.csv` | model × variance component | `grp`, `var1`, `var2`, `vcov` (variance or covariance), `sdcor` (SD or correlation) |
| `slope_sd.csv` | `content` model at the main threshold, main measure | 95% profile-likelihood CI (`ci_low`, `ci_high`) for the narrativity slope SD |
| `subreddit_effects.csv` | `content` model (main threshold and measure) × subreddit | `deviation` from the narrativity slope, `deviation_se`, `n_posts`, `n_stories` |
| `outputs/tables/*.tex` | table | `modelsummary` regression tables: `main_<slug>_<outcome>` (columns = main models) and `<model>_<slug>` (columns = outcomes) |

R² comes from `performance::r2_nakagawa` and variance components from `insight::get_variance`; `r2_status` notes
models where R² could not be computed (e.g. singular fits). `var_narrativity` is the variance of the narrativity term
alone (β² · var(x)), for the main models.
