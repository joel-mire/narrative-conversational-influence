from pathlib import Path
import yaml

PROJECT_ROOT_PATH = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT_PATH / "config.yaml"
DATA_DIR = PROJECT_ROOT_PATH / "data"
SUBREDDIT_METADATA_DIR = DATA_DIR / "subreddit_metadata"
# https://academictorrents.com/details/3e3f64dee22dc304cdd2546254ca1f8e8ae542b4
CLEAN_TORRENTED_SUBREDDIT_METADATA_PATH = SUBREDDIT_METADATA_DIR / "clean_metadata.json"
# https://github.com/sTechLab/AIRules/blob/main/rules_subreddit_set/README.md
AI_RULES_SUBREDDIT_METADATA_PATH = SUBREDDIT_METADATA_DIR / "rules_subreddit_set.csv"
TORRENT_DOWNLOAD_DIR = PROJECT_ROOT_PATH.parent / "torrent-downloads" / "reddit" / "subreddits24"
# cache/ holds files that are safe to delete: re-running regenerates them (results stay in outputs/)
CACHE_DIR = PROJECT_ROOT_PATH / "cache"
LLM_CACHE_DIR = CACHE_DIR / "llm"
SSF_CACHE_DIR = CACHE_DIR / "ssf"
PROMPT_TEMPLATES_DIR = PROJECT_ROOT_PATH / "prompt_templates"
SUBMODULES_DIR = PROJECT_ROOT_PATH / "submodules"
SSF_DIR = SUBMODULES_DIR / "social-story-frames"
SSF_SRC_DIR = SSF_DIR / "src"
SSF_TAXONOMY_DIR = SSF_DIR / "data" / "taxonomy"

FEATURES_DIR = DATA_DIR / "features"
FEATURES_DIR_RAW = FEATURES_DIR / "raw"
FEATURES_DIR_PROCESSED = FEATURES_DIR / "processed"
ANNOTATION_DIR = DATA_DIR / "annotation"
VALIDATION_PATH_RAW = FEATURES_DIR_RAW / "validation.parquet"
VALIDATION_PATH_RAW_ANNOTATION = ANNOTATION_DIR / "validation.csv"
VALIDATION_PATH_AUTOIC_RAW = ANNOTATION_DIR / "validation_autoic_raw.csv"
VALIDATION_PATH_AUTOIC_PROCESSED = ANNOTATION_DIR / "validation_autoic_processed.csv"
T2_PATH_RAW = FEATURES_DIR_RAW / "t2.parquet"

# The analysis section of config.yaml. scripts/analysis/fit_models.R reads it too, so the values below are taken
# from it rather than set here, and Python and R share one copy of each.
ANALYSIS_CONFIG = yaml.safe_load(CONFIG_PATH.read_text())["analysis"]
T2_PATH_PROCESSED = PROJECT_ROOT_PATH / ANALYSIS_CONFIG["processed_t2"]
# Matched-pairs files per narrativity definition, keyed by slug (e.g. "storyseekerProb"): matched across the full
# sample (the main models), and matched within subreddits (the pair fixed-effects check)
MATCHED_PAIRS_T2_PATHS = {spec["slug"]: PROJECT_ROOT_PATH / spec["matched_pairs"]
                          for spec in ANALYSIS_CONFIG["narrativity"].values()}
MATCHED_PAIRS_T2_WITHINSUB_PATHS = {spec["slug"]: PROJECT_ROOT_PATH / spec["matched_pairs_within_subreddit"]
                                    for spec in ANALYSIS_CONFIG["narrativity"].values()}
# Story cut per narrativity definition, keyed by score column without the "p_" prefix (e.g. "storyseekerProb"):
# a score at or above it is a story. Shared by the is_first_person node and the analysis prep notebook's binarization
STORY_THRESHOLDS = {col.removeprefix("p_"): spec["threshold"] for col, spec in ANALYSIS_CONFIG["narrativity"].items()}
# Parent intents (SSF overall goals) used in the analysis; 02_preprocess drops parents with none of them
P_INTENT_COLS = ANALYSIS_CONFIG["intents"]

EMBEDDING_KEY = "embedding"

ID_KEY = "id"
TIMESTAMP_KEY = "timestamp"
FUNCTION_KEY = "function"
SUBREDDIT_KEY = "subreddit"
CHILDREN_IDS_KEY = "children_ids"
ANCESTOR_IDS_KEY = "ancestor_ids"
PARENT_ID_KEY = "parent_id"
SPEAKER_ID_KEY = "speaker_id"
SCORE_KEY = "score"
TOPIC_KEY = "topic"
TEXT_KEY = "text"
CONVO_ID_KEY = "convo_id"

FUNCTION_LABEL_PARENT = "parent"
FUNCTION_LABEL_CHILD = "child"
FUNCTION_LABEL_GRANDPARENT = "grandparent"
FUNCTION_LABEL_ANCESTOR = "ancestor"

RANDOM_SEED = 42
TORRENT_ID = 1

DECOMPRESSION_CHUNK_SIZE = 1024 * 1024 * 10  # 10 MB

HANDLER_KEY_LITELLM = "litellm"
HANDLER_KEY_VLLM = "vllm"

STORYSEEKER_KEY = "storyseekerProb"
STANCE_KEY = "stance"
INTEGRATIVE_COMPLEXITY_KEY = "integrativeComplexity"
EMPATHY_KEY = "empathy"
EMPATHY_AFFECTIVE_KEY = "empathy_affective"
EMPATHY_COGNITIVE_KEY = "empathy_cognitive"
IS_FIRST_PERSON_KEY = "isFirstPerson"
EMOTIONAL_INTENSITY_KEY = "emotional_intensity"
SUBJECTIVITY_KEY = "subjectivity"
PERSONAL_STORY_KEY = "personalStory"
LENGTH_KEY = "length"
OVERALL_GOAL_INFERENCE_KEY = "overall_goal_inference"
ARGUS_STORY_KEY = "argusStory"
ARGUS_AGENCY_KEY = "argusAgency"
ARGUS_EVENT_SEQ_KEY = "argusEventSeq"
ARGUS_SURPRISE_KEY = "argusSurprise"
ARGUS_SUSPENSE_KEY = "argusSuspense"
ARGUS_CURIOSITY_KEY = "argusCuriosity"
NARRABERT_FOCALIZATION_KEY = "narrabertFocalization"
NARRABERT_EMOTION_KEY = "narrabertEmotion"
NARRABERT_COGNITION_KEY = "narrabertCognition"
NARRABERT_CHANGE_OF_STATE_KEY = "narrabertChangeOfState"
NARRABERT_CONFLICT_KEY = "narrabertConflict"
NARRABERT_CONCRETENESS_KEY = "narrabertConcreteness"
NARRABERT_TEMPORAL_GROUNDING_KEY = "narrabertTemporalGrounding"
NARRABERT_SPATIAL_GROUNDING_KEY = "narrabertSpatialGrounding"
NARRABERT_SENSORY_KEY = "narrabertSensory"
NARRABERT_AGENCY_KEYS = [NARRABERT_FOCALIZATION_KEY, NARRABERT_EMOTION_KEY, NARRABERT_COGNITION_KEY,
                         NARRABERT_CHANGE_OF_STATE_KEY, NARRABERT_CONFLICT_KEY]
NARRABERT_SETTING_KEYS = [NARRABERT_CONCRETENESS_KEY, NARRABERT_TEMPORAL_GROUNDING_KEY,
                          NARRABERT_SPATIAL_GROUNDING_KEY, NARRABERT_SENSORY_KEY]
# Event centricity: LLM-rated 1-5 Likert scale built on the NarraBERT paper's event definitions,
# forming the events category alongside NarraBERT's agency and setting dimensions
EVENT_CENTRICITY_KEY = "eventCentricity"
# NarraBERT category scores, computed by common_utils.narrabert_category_exprs rather than by a node:
# agency and setting average their dimensions; overall averages agency, setting, and event centricity
NARRABERT_AGENCY_KEY = "narrabertAgency"
NARRABERT_SETTING_KEY = "narrabertSetting"
NARRABERT_OVERALL_KEY = "narrabertOverall"

FORCE_DATASET_KEY = "force_dataset"
FORCE_METRICS_KEY = "force_metrics"
DATASET_SPEC_KEY = "dataset_spec"

GP_ABBREV = 'gp'
P_ABBREV = 'p'
C_ABBREV = 'c'

FUNCTION_ABBREVIATION_DICT = {
    FUNCTION_LABEL_GRANDPARENT: GP_ABBREV,
    FUNCTION_LABEL_PARENT: P_ABBREV,
    FUNCTION_LABEL_CHILD: C_ABBREV
}
