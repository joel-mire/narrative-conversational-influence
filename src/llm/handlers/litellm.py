from llm.handler import Handler
from litellm import completion
import litellm
from tqdm import tqdm
import logging

# Silence verbose LiteLLM logging
litellm.set_verbose = False
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

MAX_RETRIES = 5

def _build_completion_kwargs(model, request):
  completion_kwargs = {
    "model": model,
    "messages": request["params"]["messages"],
    "num_retries": MAX_RETRIES
  }
  if "response_format" in request["params"]:
    completion_kwargs["response_format"] = request["params"]["response_format"]
  if "temperature" in request["params"]:
    completion_kwargs["temperature"] = request["params"]["temperature"]
  completion_kwargs["reasoning_effort"] = request["params"].get("reasoning_effort", "none")
  return completion_kwargs

class LitellmHandler(Handler):

  def process_chunk(self, model: str, requests: list[dict]) -> list[dict]:
    items = []
    for request in tqdm(requests, desc="Processing requests"):
      response = completion(**_build_completion_kwargs(model, request))
      items.append({
        **request,
        "response": response["choices"][0]["message"]["content"]
      })
    return items