from collections import defaultdict
from constants import *
import common_utils
from csv import DictReader

class SubredditTopicMapper:

  def __init__(self):
    self.subreddit_metadata_dict = common_utils.load_json(CLEAN_TORRENTED_SUBREDDIT_METADATA_PATH)
    self.subreddit_ai_rules_dict = self._load_subreddit_ai_rules_dict()
    self.subreddit_topic_dict = self._load_subreddit_topic_dict()
    self.topic_subreddits_dict = self._load_topic_subreddits_dict()

  def _load_subreddit_ai_rules_dict(self):
    """Load all AI rules metadata for subreddits."""
    subreddit_ai_rules_dict = {}
    with open(AI_RULES_SUBREDDIT_METADATA_PATH, 'r') as f:
      reader = DictReader(f)
      for row in reader:
        subreddit = row['name'].removeprefix('r/')
        if subreddit in self.subreddit_metadata_dict:
          subreddit_ai_rules_dict[subreddit] = row
    return subreddit_ai_rules_dict

  def _load_subreddit_topic_dict(self):
    """Load subreddit to topic mapping, filtered by metadata availability."""
    subreddit_topic_dict = {}
    for subreddit, data in self.subreddit_ai_rules_dict.items():
      subreddit_topic_dict[subreddit] = data['topic_label']
    return subreddit_topic_dict

  def _load_topic_subreddits_dict(self):
    topic_subreddits_dict = defaultdict(list)
    for subreddit, topic in self.subreddit_topic_dict.items():
      topic_subreddits_dict[topic].append(subreddit)
    return topic_subreddits_dict

  def get_available_subreddits(self):
    return set(self.subreddit_topic_dict.keys())

  def get_topic(self, subreddit: str) -> str:
    return self.subreddit_topic_dict[subreddit]

  def get_community_archetypes(self, subreddit: str) -> list[str]:
    """Get list of community archetypes for a subreddit."""
    if subreddit not in self.subreddit_ai_rules_dict:
      return []

    row = self.subreddit_ai_rules_dict[subreddit]
    archetypes = []

    archetype_columns = [
      'is_topical_question_and_answer_ca_label',
      'is_learning_and_perspective_broadening_ca_label',
      'is_social_support_ca_label',
      'is_content_generation_ca_label',
      'is_affiliation_with_an_entity_ca_label'
    ]

    archetype_names = {
      'is_topical_question_and_answer_ca_label': 'topical_qa',
      'is_learning_and_perspective_broadening_ca_label': 'learning_perspective',
      'is_social_support_ca_label': 'social_support',
      'is_content_generation_ca_label': 'content_generation',
      'is_affiliation_with_an_entity_ca_label': 'affiliation'
    }

    for col in archetype_columns:
      if row.get(col) == 'True':
        archetypes.append(archetype_names[col])

    return archetypes

  def get_created_time(self, subreddit: str) -> str:
    """Get the created timestamp (UTC) for a subreddit."""
    if subreddit not in self.subreddit_ai_rules_dict:
      return None
    return self.subreddit_ai_rules_dict[subreddit].get('created_utc')

  def get_public_description(self, subreddit: str) -> str:
    """Get the public description for a subreddit."""
    if subreddit not in self.subreddit_ai_rules_dict:
      return None
    return self.subreddit_ai_rules_dict[subreddit].get('public_description')