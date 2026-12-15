from typing import Optional
from llm.handler import Handler
import gc
import torch
from vllm import LLM
from transformers import AutoTokenizer
from vllm import SamplingParams
from constants import *
import logging

logger = logging.getLogger(__name__)

# Set multiprocessing start method to 'spawn' to avoid CUDA re-initialization issues
# This must happen before any CUDA operations
try:
    torch.multiprocessing.set_start_method('spawn', force=True)
except RuntimeError:
    # Already set, ignore
    pass

MAX_TOKENS = 512  # Reduced from 1024 - most tasks need short responses

class VllmHandler(Handler):

  def __init__(self, max_model_len: Optional[int] = None):
    super().__init__()
    self.model_name = None  # Set on first process_chunk call
    self.max_model_len = max_model_len
    self._llm = None
    self._tokenizer = None

  def __enter__(self):
    """Context manager entry."""
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    """Context manager exit - cleanup GPU memory."""
    self.cleanup()
    return False

  def cleanup(self):
    """Free GPU memory by deleting model and tokenizer."""
    if self._llm is not None:
      del self._llm
      self._llm = None
    if self._tokenizer is not None:
      del self._tokenizer
      self._tokenizer = None
    gc.collect()
    if torch.cuda.is_available():
      torch.cuda.empty_cache()

  def _get_llm(self, model_name: str):
    """Lazy-load the VLLM model."""
    if self._llm is None:
      self.model_name = model_name
      logger.info(f"Loading VLLM model: {self.model_name}")
      llm_kwargs = {
          "model": self.model_name,
          "gpu_memory_utilization": 0.8, # 45, # 0.8,  # Reduced from 0.9 to avoid OOM
          "enable_prefix_caching": True,
          "trust_remote_code": True,
          # "enforce_eager": True  # Disable CUDA graphs to avoid OOM during graph capture
      }
      if self.max_model_len is not None:
          llm_kwargs["max_model_len"] = self.max_model_len
          logger.info(f"Using max_model_len: {self.max_model_len}")
      self._llm = LLM(**llm_kwargs)
    elif model_name != self.model_name:
      raise ValueError(f"Cannot switch from {self.model_name} to {model_name} in same handler.")
    return self._llm

  def _get_tokenizer(self, model_name: str):
      """Lazy-load the tokenizer."""
      if self._tokenizer is None:
        self._tokenizer = AutoTokenizer.from_pretrained(model_name,
                                                        trust_remote_code=True)
      return self._tokenizer

  def _format_messages_to_prompt(self,
                                 messages: list[dict],
                                 model_name: str) -> str:
    """
    Convert OpenAI-style messages to prompt using model's chat template.

    Args:
        messages: OpenAI-style messages
        model_name: Model name for tokenizer
    """
    tokenizer = self._get_tokenizer(model_name)

    # Disable thinking mode for Qwen3/Qwen3.5 models
    # These models have thinking enabled by default
    # For offline vLLM API, pass enable_thinking as direct parameter, NOT in chat_template_kwargs
    model_lower = model_name.lower()
    template_kwargs = {}
    if 'qwen3' in model_lower:  # Matches Qwen3, Qwen3.5, etc.
        template_kwargs['enable_thinking'] = False

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **template_kwargs  # Pass enable_thinking as direct kwarg, not in chat_template_kwargs
    )

    # Debug: print first prompt to verify format
    if not hasattr(self, '_debug_printed'):
        logger.info(f"DEBUG: First formatted prompt preview:")
        logger.info(prompt[:300] + "..." if len(prompt) > 300 else prompt)
        logger.info(f"DEBUG: template_kwargs passed = {template_kwargs}")
        self._debug_printed = True

    return prompt

  def _get_stop_tokens(self, model_name: str) -> list[int] | None:
    tokenizer = self._get_tokenizer(model_name)
    stop_token_ids = []
    if tokenizer.eos_token_id is not None:
      if isinstance(tokenizer.eos_token_id, list):
        stop_token_ids.extend(tokenizer.eos_token_id)
      else:
        stop_token_ids.append(tokenizer.eos_token_id)
    return stop_token_ids if stop_token_ids else None

  def _process_batch(self, llm, requests: list[dict], sampling_params, model: str) -> list[dict]:
    """Process a batch of requests and return items with responses."""
    prompts = [self._format_messages_to_prompt(r["params"]["messages"], model) for r in requests]
    outputs = llm.generate(prompts, sampling_params)
    items = []
    for request, output in zip(requests, outputs):
      items.append({**request, "response": output.outputs[0].text})
    return items

  def process_chunk(self, model: str, requests: list[dict]) -> list[dict]:
      llm = self._get_llm(model)

      # get sampling params from first request (assume all have same params)
      params = requests[0]["params"]
      # Remove non-SamplingParams arguments (messages, model, response_format)
      excluded_keys = {"messages", "model", "response_format"}
      sampling_kwargs = {k: v for k, v in params.items() if k not in excluded_keys}
      sampling_kwargs["max_tokens"] = MAX_TOKENS
      # Seed each request's sampling so runs repeat (the Qwen measures sample at temperature 1.0)
      sampling_kwargs.setdefault("seed", RANDOM_SEED)
      sampling_params = SamplingParams(stop_token_ids=self._get_stop_tokens(model),
                                       skip_special_tokens=True,
                                       **sampling_kwargs)
      return self._process_batch(llm, requests, sampling_params, model)
