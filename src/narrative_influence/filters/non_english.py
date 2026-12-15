from narrative_influence.filter import Filter
import polars as pl
from constants import *
from fast_langdetect import detect_language
import logging

# Silence fastlangdetect logging
logging.getLogger('fast_langdetect').setLevel(logging.WARNING)

LANG_KEY = "lang"
ENGLISH_CODE = "EN"

class NonEnglish(Filter):
    def apply(self, df: pl.DataFrame) -> pl.DataFrame:
        texts = df[TEXT_KEY].to_list()

        # Sequential language detection
        languages = [detect_language(text) for text in texts]

        df = df.with_columns(pl.Series(LANG_KEY, languages))
        df = df.filter(pl.col(LANG_KEY) == ENGLISH_CODE)
        df = df.drop(LANG_KEY)

        return df