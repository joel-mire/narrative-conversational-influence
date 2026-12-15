# Human annotations

The human annotations used to validate the LLM measures (the paper's Validation section and appendix). The Reddit
text is removed; `parent_id` and `child_id` let you recover it from the Reddit dumps.

| File | Contents |
|---|---|
| `validation.csv` | the annotation sheet: the sampled parent–reply pairs, built by `notebooks/validation/01_build_annotation_sheet.ipynb` |
| `validation_human_ann1.csv` | the first author's annotations (`ann1_*` columns) |
| `validation_human_{sophie,jocelyn,karina}.csv` | the second annotations (`ann2_*` columns), split by measure across three annotators |
| `validation_human_isFirstPerson_{ann1,sophie}.csv` | first-person annotations of high-narrativity parents |
| `validation_autoic_{raw,processed}.csv` | AutoIC's inputs (IDs only) and its scores |

The model scores for the annotated items (Qwen3.5-9B, and GPT-5.5 in the `__gpt55` columns) are in
`data/features/raw/validation.parquet`. These notebooks run from the shipped files:

| Notebook | Produces |
|---|---|
| `notebooks/validation/02_measure_annotator_agreement.ipynb` | inter-annotator agreement |
| `notebooks/validation/03_compare_models_to_humans.ipynb` | agreement of Qwen3.5-9B, GPT-5.5 and AutoIC with the first author's annotations |
| `notebooks/validation/04_evaluate_event_centricity.ipynb` | event-centricity agreement |

To rescore the annotation sample (the from-scratch inputs in the main README, plus an OpenAI key in
`OPENAI_API_KEY` for GPT-5.5):

```bash
uv run python scripts/build_datasets.py validation   # replays data/sampling/validation_parent_ids.csv
```
