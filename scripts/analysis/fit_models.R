# Mixed-effects models for the narrativity analysis.
#
# Run from the project root (renv is activated by .Rprofile):
#   Rscript scripts/analysis/fit_models.R       # reuse models saved in <model_fits_dir>
#   Rscript scripts/analysis/fit_models.R --refit   # refit everything
#
# Inputs: the processed T2 data and matched-pairs files (global and within-subreddit) written by
# notebooks/02_preprocess.ipynb.
# Settings: the `analysis` section of config.yaml. Outputs: tidy CSVs and LaTeX tables (see README.md),
# read by notebooks/03_analyze.ipynb.

suppressPackageStartupMessages({
  library(lmerTest)       # lme4::lmer with Satterthwaite degrees of freedom
  library(arrow)
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(parameters)     # coefficient tables
  library(performance)    # R2
  library(broom.mixed)    # per-subreddit random effects
  library(modelsummary)   # LaTeX regression tables
})

cfg <- yaml::read_yaml("config.yaml")$analysis
REFIT <- "--refit" %in% commandArgs(trailingOnly = TRUE)
dirs <- cfg[c("results_dir", "tables_dir", "model_fits_dir")]
for (d in dirs) dir.create(d, recursive = TRUE, showWarnings = FALSE)
MAIN_MODELS <- c("basic", "content", "content_intent")
MAIN_MEASURE <- "p_storyseekerProb"   # the paper's narrativity measure; the other three are robustness checks
options(modelsummary_format_numeric_latex = "plain")   # plain numbers in LaTeX tables (no siunitx)


# ── data ──────────────────────────────────────────────────────────────────────
features <- unique(c(cfg$outcomes, cfg$participation_outcomes, names(cfg$narrativity), "p_length", cfg$intents,
                     cfg$engagement_features))
# Story label per narrativity definition (p_storyseekerProb -> _storyseekerProb_bin), written by 02_preprocess:
# 1 story, 0 non-story, -1 no score or a story not told in the first person (left out of every model of that definition)
story_col <- \(narrativity) paste0("_", sub("^p_", "", narrativity), "_bin")

read_data <- function(path) {
  read_parquet(path, col_select = any_of(c(features, "subreddit", "pair_id", "is_story", "cosine_similarity",
                                           "ancestor_ids", "n_children", story_col(names(cfg$narrativity))))) |>
    mutate(p_is_submission = as.integer(lengths(ancestor_ids) == 0),   # top-level submission vs nested reply
           c_logReplies = log(n_children),                             # every parent has at least one direct reply
           subreddit = factor(subreddit)) |>
    select(-ancestor_ids, -n_children)
}

t2 <- read_data(cfg$processed_t2)   # every sampled parent, unmatched (T2 is the sample's name in config.yaml)
# The content-matched pairs, one data frame per narrativity measure
matched <- map(cfg$narrativity, \(d) read_data(d$matched_pairs) |> mutate(pair_id = factor(pair_id)))

# Pair fixed-effects robustness check (`paired` model): within-subreddit pairs, one row per pair holding story minus
# non-story. The variables keep their names, so c_stance here is the within-pair difference in stance. Differencing
# removes each pair's intercept (pair fixed effects) and, since both posts are in the same subreddit, the subreddit
# intercept; a subreddit slope b_s survives as (beta + b_s) * difference. Each pair has one story and one
# non-story: sorting puts the story first, so x[1] - x[2] is story minus non-story.
paired <- map(cfg$narrativity, \(d) read_data(d$matched_pairs_within_subreddit) |>
                arrange(pair_id, desc(is_story)) |>
                group_by(pair_id, subreddit, cosine_similarity) |>
                summarise(across(all_of(c(cfg$outcomes, names(cfg$narrativity), cfg$post_controls)), \(x) x[1] - x[2]),
                          .groups = "drop"))

model_data <- function(narrativity, model, threshold) {
  if (model == "basic") filter(t2, .data[[story_col(narrativity)]] != -1)   # the matched pairs exclude these too
  else if (model == "paired") filter(paired[[narrativity]], cosine_similarity >= threshold)
  else filter(matched[[narrativity]], cosine_similarity >= threshold)
}


# ── models ────────────────────────────────────────────────────────────────────
plus <- \(x) paste(x, collapse = " + ")   # c("a", "b") -> "a + b"
post_controls <- plus(cfg$post_controls)

model_formula <- function(narrativity, outcome, model) {
  # (cases listed with "=" and no value, like basic and content, share the next case's formula)
  fixed <- switch(model,
    basic = , content = , participation = paste(narrativity, "+", post_controls),
    paired = paste("0 +", narrativity, "+", post_controls),   # no intercept: each pair's intercept is differenced away
    content_intent = paste(narrativity, "+", post_controls, "+", plus(cfg$intents)),
    engagement = paste0(narrativity, " * (", plus(cfg$engagement_features), ") + ", post_controls),
    intent = paste0(narrativity, " * (", plus(cfg$intents), ") + ", post_controls))
  random <- if (model == "basic") paste0("(1 + ", narrativity, " | subreddit)")
            else if (model == "paired") paste0("(0 + ", narrativity, " | subreddit)")   # subreddit intercept differenced away
            else paste0("(1 + ", narrativity, " | subreddit) + (1 | pair_id)")
  paste(outcome, "~", fixed, "+", random)
}

# One row per model, grouped by where the paper reports it (comments give the paper's LaTeX labels). The content
# model at the main cosine threshold doubles as that threshold's sensitivity fit. `participation` is the content
# model with reply participation (count, length) as the outcome.
specs <- bind_rows(
  # every measure: the main-results figures (fig:*_main_results_grouped), tab:agreement-narrativity, and the
  # within-pair check (tab:robustness-pair-fe)
  expand_grid(narrativity = names(cfg$narrativity), outcome = cfg$outcomes, model = c(MAIN_MODELS, "paired"),
              threshold = cfg$cosine_threshold),
  # every measure at the other cosine thresholds: tab:sensitivity-cosine
  expand_grid(narrativity = names(cfg$narrativity), outcome = cfg$outcomes, model = "content",
              threshold = setdiff(cfg$sensitivity_thresholds, cfg$cosine_threshold)),
  # the main measure only: fig:engagement_heatmaps and fig:intent_heatmaps, and app:participation
  expand_grid(narrativity = MAIN_MEASURE, outcome = cfg$outcomes, model = c("engagement", "intent"),
              threshold = cfg$cosine_threshold),
  expand_grid(narrativity = MAIN_MEASURE, outcome = cfg$participation_outcomes, model = "participation",
              threshold = cfg$cosine_threshold)
) |>
  mutate(threshold = if_else(model == "basic", NA_real_, threshold),   # basic uses every parent, not matched pairs
         slug = map_chr(narrativity, \(n) cfg$narrativity[[n]]$slug),
         name = paste(slug, outcome, model, coalesce(as.character(threshold), "all"), sep = "_"),
         formula = pmap_chr(list(narrativity, outcome, model), model_formula))

# Load a saved result, or compute and save it (expr is only evaluated when needed).
cached <- function(file, expr) {
  path <- file.path(dirs$model_fits_dir, file)
  if (!REFIT && file.exists(path)) return(readRDS(path))
  message("computing ", file)
  result <- expr
  saveRDS(result, path)
  result
}

# The best optimizer for a model, as lmerControl settings. A single optimizer can stop early at a worse fit
# without a warning, so the model is refit with every optimizer in lme4::allFit (each from lme4's default starting
# values) and the one with the highest log-likelihood wins.
best_optimizer <- function(m0) {
  fits <- suppressMessages(suppressWarnings(allFit(m0, verbose = FALSE, start_from_mle = FALSE)))
  fits <- fits[!map_lgl(fits, inherits, "error")]                       # drop optimizers that failed
  best <- names(fits)[which.max(map_dbl(fits, logLik))]                  # e.g. "nloptwrap.NLOPT_LN_BOBYQA"
  parts <- strsplit(best, ".", fixed = TRUE)[[1]]                        # the optimizer, and its algorithm if any
  lmerControl(optimizer = parts[1], optCtrl = if (length(parts) == 2) list(algorithm = parts[2]) else list())
}

# ML fit with the best optimizer. The final fit uses lmerTest::lmer, for Satterthwaite inference (allFit's own fits
# can't be converted with as_lmerModLmerTest). Singular fits are allowed; any other convergence problem stops the
# script, since the warnings are suppressed.
fit_model <- function(formula, data) {
  f <- as.formula(formula)
  data <- data[, all.vars(f)]
  # do.call stores the data in the model call, which allFit re-evaluates for each optimizer
  m0 <- suppressMessages(suppressWarnings(do.call(lme4::lmer, list(f, data = data, REML = FALSE))))
  m <- suppressMessages(do.call(lmerTest::lmer, list(f, data = data, REML = FALSE, control = best_optimizer(m0))))
  conv <- m@optinfo$conv$lme4$messages
  conv <- conv[!grepl("singular", conv)]
  if (length(conv)) stop("did not converge: ", formula, "\n  ", paste(conv, collapse = "; "))
  m
}

# pmap calls the function once per row of specs, passing each column as the argument of the same name
fits <- pmap(specs, \(name, formula, narrativity, model, threshold, ...)
               cached(paste0(name, ".rds"), fit_model(formula, model_data(narrativity, model, threshold)))) |>
  set_names(specs$name)


# ── tidy results ──────────────────────────────────────────────────────────────
# Models: sample sizes, singular fits, R2 (performance::r2_nakagawa) and variance components
# (insight::get_variance). r2_status flags models where the library could not compute R2.
r2 <- map(fits, \(m) tryCatch(suppressWarnings(r2_nakagawa(m)), error = \(e) NULL))
variances <- map(fits, \(m) tryCatch(suppressWarnings(insight::get_variance(m, verbose = FALSE)), error = \(e) NULL))
first_or_na <- \(x) if (is.null(x) || length(x) == 0) NA_real_ else as.numeric(x[[1]])

models <- specs |>
  mutate(n_obs = map_int(fits, nobs),
         n_subreddits = map_int(fits, \(m) as.integer(ngrps(m)[["subreddit"]])),
         n_pairs = map2_int(fits, model, \(m, mod) if (mod == "paired") nobs(m)   # one row per pair
                            else if ("pair_id" %in% names(ngrps(m))) as.integer(ngrps(m)[["pair_id"]]) else NA_integer_),
         singular = map_lgl(fits, isSingular),
         r2_conditional = map_dbl(r2, \(r) first_or_na(r$R2_conditional)),
         # without random-effect variances (e.g. singular fits) performance returns an R2m that ignores them: drop it
         r2_marginal = if_else(is.na(r2_conditional), NA_real_, map_dbl(r2, \(r) first_or_na(r$R2_marginal))),
         r2_status = case_when(!is.na(r2_marginal) & !is.na(r2_conditional) ~ "ok",
                               singular ~ "not computed: singular fit",
                               TRUE ~ "not computed"),
         var_fixed = map_dbl(variances, \(v) first_or_na(v$var.fixed)),
         var_random = map_dbl(variances, \(v) first_or_na(v$var.random)),
         var_residual = map_dbl(variances, \(v) first_or_na(v$var.residual)),
         # variance of the narrativity term alone (beta^2 * var(x)); main models only
         var_narrativity = pmap_dbl(list(fits, narrativity, model), \(m, n, mod)
           if (mod %in% MAIN_MODELS) fixef(m)[[n]]^2 * var(model.frame(m)[[n]]) else NA_real_))

fixed_effects <- imap_dfr(fits, \(m, name)
  as_tibble(model_parameters(m, ci_method = "satterthwaite", effects = "fixed")) |>
    transmute(name = name, term = Parameter, estimate = Coefficient, std_error = SE, df = df_error, t, p,
              ci_low = CI_low, ci_high = CI_high))

random_effects <- imap_dfr(fits, \(m, name) as_tibble(as.data.frame(VarCorr(m))) |> mutate(name = name, .before = 1))

# Subreddit variation (content model at the main threshold, main measure; fig:subreddit_effects): 95% profile-likelihood
# CI for the narrativity slope SD, and each subreddit's predicted deviation from the narrativity slope with its
# conditional SE.
content_main <- filter(specs, model == "content", threshold == cfg$cosine_threshold, narrativity == MAIN_MEASURE)

slope_sd <- pmap_dfr(content_main, \(name, narrativity, ...) {
  ci <- cached(paste0(name, "_slope_sd_ci.rds"),   # profiling takes a few minutes per model
               confint(fits[[name]], parm = paste0("sd_", narrativity, "|subreddit"), method = "profile",
                       signames = FALSE, quiet = TRUE))
  tibble(name = name, ci_low = ci[1], ci_high = ci[2])
})

subreddit_effects <- pmap_dfr(content_main, \(name, narrativity, model, threshold, ...) {
  counts <- model_data(narrativity, model, threshold) |>
    group_by(subreddit = as.character(subreddit)) |>
    summarise(n_posts = n(), n_stories = sum(is_story))
  tidy(fits[[name]], effects = "ran_vals") |>
    filter(group == "subreddit", term == narrativity) |>
    transmute(name = name, subreddit = level, deviation = estimate, deviation_se = std.error) |>
    left_join(counts, by = "subreddit")
})

save_result <- \(x, file) write.csv(x, file.path(dirs$results_dir, file), row.names = FALSE, na = "")
save_result(models, "models.csv")
save_result(fixed_effects, "fixed_effects.csv")
save_result(random_effects, "random_effects.csv")
save_result(slope_sd, "slope_sd.csv")
save_result(subreddit_effects, "subreddit_effects.csv")


# ── LaTeX regression tables ───────────────────────────────────────────────────
# Main models: one table per narrativity definition and outcome (columns = models). Other models: one table
# per model type and definition (columns = outcomes).
tables <- specs |>
  filter(model == "basic" | threshold == cfg$cosine_threshold) |>
  mutate(table = if_else(model %in% MAIN_MODELS, paste("main", slug, outcome, sep = "_"), paste(model, slug, sep = "_")),
         column = if_else(model %in% MAIN_MODELS, model, outcome))

for (tab in split(tables, tables$table)) {
  modelsummary(set_names(fits[tab$name], tab$column), output = file.path(dirs$tables_dir, paste0(tab$table[1], ".tex")),
               statistic = "conf.int", stars = c("*" = .05, "**" = .01, "***" = .001), ci_method = "satterthwaite",
               gof_map = c("nobs", "r2.marginal", "r2.conditional"))
}

message("done: ", nrow(specs), " models; results in ", dirs$results_dir, ", tables in ", dirs$tables_dir)
