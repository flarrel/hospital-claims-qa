from dataclasses import dataclass
from time import perf_counter

import httpx
from pydantic import BaseModel


class ModelUnavailable(RuntimeError):
    pass


@dataclass
class Usage:
    requests: int = 0
    prompt: int = 0
    completion: int = 0
    cached: int = 0
    model_ms: float = 0.0

    def add(self, response: dict, elapsed: float):
        counts = response.get("usage") or {}
        details = counts.get("prompt_tokens_details") or {}
        self.requests += 1
        self.prompt += counts.get("prompt_tokens", 0)
        self.completion += counts.get("completion_tokens", 0)
        self.cached += details.get("cached_tokens", (response.get("timings") or {}).get("cache_n", 0))
        self.model_ms += elapsed


class Models:
    def __init__(self, small_url: str, large_url: str, key: str):
        self.urls = {"small": small_url, "large": large_url}
        self.client = httpx.Client(
            timeout=35.0, trust_env=False, headers={"Authorization": f"Bearer {key}"}
        )

    def ask(
        self,
        model: str,
        system: str,
        prompt: str,
        schema: type[BaseModel],
        usage: dict[str, Usage],
        *,
        cache: bool = True,
        max_tokens: int = 64,
    ):
        start = perf_counter()
        try:
            response = self.client.post(
                self.urls[model].rstrip("/") + "/v1/chat/completions",
                json={
                    "model": "local",
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    "temperature": 0,
                    "seed": 42,
                    "max_tokens": max_tokens,
                    "cache_prompt": cache,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": schema.__name__, "strict": True, "schema": schema.model_json_schema()},
                    },
                },
            )
            response.raise_for_status()
            body = response.json()
            usage.setdefault(model, Usage()).add(body, (perf_counter() - start) * 1000)
            return schema.model_validate_json(body["choices"][0]["message"]["content"])
        except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError) as exc:
            raise ModelUnavailable("Model lokal belum dapat menjawab.") from exc

    def close(self):
        self.client.close()
