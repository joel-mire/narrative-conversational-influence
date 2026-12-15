from llm.handler import Handler
from llm.handlers.litellm import LitellmHandler
from llm.handlers.vllm import VllmHandler
from constants import *

_HANDLER_CLS_DICT = {
  HANDLER_KEY_LITELLM: LitellmHandler,
  HANDLER_KEY_VLLM: VllmHandler
}

def make_handler(strategy: str, **kwargs) -> Handler:
  return _HANDLER_CLS_DICT[strategy](**kwargs)