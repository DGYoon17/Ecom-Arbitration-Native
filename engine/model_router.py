from __future__ import annotations

import base64
from contextvars import ContextVar
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import jieba
import numpy as np
from openai import AsyncOpenAI
from pydantic import BaseModel

from domain.pii import mask_messages_pii
from engine.config import settings
from engine.metrics import metrics_registry

TModel = TypeVar("TModel", bound=BaseModel)

# Per-request call recorder capturing model latency, cost, and real-API failure/fallback reasons
_MODEL_CALL_LOG: ContextVar[list[dict[str, Any]] | None] = ContextVar("model_call_log", default=None)

# Approximate reference pricing ($ per 1K tokens) for cost telemetry
_APPROX_COST_PER_1K_TOKENS_USD: dict[str, float] = {
    "FAST": 0.0004,
    "REASONING": 0.0020,
    "VISION": 0.0040,
    "EMBEDDING": 0.0001,
}


def start_model_call_recording() -> list[dict[str, Any]]:
    buf: list[dict[str, Any]] = []
    _MODEL_CALL_LOG.set(buf)
    return buf


def pop_model_call_records() -> list[dict[str, Any]]:
    buf = _MODEL_CALL_LOG.get()
    _MODEL_CALL_LOG.set(None)
    return list(buf or [])


def _record_model_call(
    *,
    capability: str,
    task_tier: str,
    model: str,
    latency_ms: float,
    status: Literal["OK", "MOCK", "FALLBACK", "ERROR"],
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    fallback_reason: str | None = None,
) -> None:
    total_tok = prompt_tokens + completion_tokens
    est_cost = 0.0 if status == "MOCK" else round((total_tok / 1000.0) * _APPROX_COST_PER_1K_TOKENS_USD.get(task_tier, 0.001), 6)
    rec = {
        "capability": capability,
        "task_tier": task_tier,
        "model": model,
        "latency_ms": round(latency_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "estimated_cost_usd": est_cost,
        "status": status,
        "fallback_reason": fallback_reason,
    }
    buf = _MODEL_CALL_LOG.get()
    if buf is not None:
        buf.append(rec)
    metrics_registry.inc("model_calls_total", labels={"capability": capability, "status": status})
    if est_cost > 0:
        metrics_registry.inc("model_estimated_cost_usd_total", value=est_cost)
    metrics_registry.observe_latency(f"model_{capability.lower()}_latency", latency_ms)


def tokenize_chinese(text: str) -> str:
    """Segment Chinese/English text into space-separated search tokens via jieba."""
    if not text:
        return ""
    tokens = [t.strip().lower() for t in jieba.cut_for_search(text) if t.strip() and not re.fullmatch(r"[\W_]+", t)]
    return " ".join(tokens)


def deterministic_hash_embedding(text: str, dim: int = 256) -> list[float]:
    """Deterministic feature-hashing embedding over jieba tokens + char bigrams (for zero-cost local mode)."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize_chinese(text).split()
    cleaned = re.sub(r"\s+", "", text.lower())
    bigrams = [cleaned[i : i + 2] for i in range(max(len(cleaned) - 1, 0))]
    features = [(t, 2.0) for t in tokens] + [(bg, 1.0) for bg in bigrams]
    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest[:4], "little")
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[h % dim] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return [round(float(x), 6) for x in vec]


@dataclass
class MockToolCallFunction:
    name: str
    arguments: str


@dataclass
class MockToolCall:
    id: str
    type: str
    function: MockToolCallFunction


@dataclass
class MockMessage:
    role: str
    content: str | None
    tool_calls: list[MockToolCall] | None = None

    def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role}
        if self.content is not None or not exclude_none:
            out["content"] = self.content
        if self.tool_calls:
            out["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in self.tool_calls
            ]
        return out


@dataclass
class MockUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class MockChoice:
    message: MockMessage


@dataclass
class MockCompletion:
    choices: list[MockChoice]
    usage: MockUsage
    model: str


class ModelRouter:
    """
    Multi-tier & multi-provider OpenAI-compatible router:
    - Supports FAST / REASONING / VISION / EMBEDDING tiers.
    - Allows separate API keys & base URLs for Vision and Embedding (e.g. DeepSeek for text + Qwen-VL/DeepSeek-Flash for vision + DashScope/SiliconFlow for embeddings).
    - Supports MOCK_LLM=true zero-cost deterministic mode.
    """

    def __init__(self) -> None:
        self._clients: dict[tuple[str, str], AsyncOpenAI] = {}

    def _get_client(self, capability: Literal["TEXT", "VISION", "EMBEDDING"] = "TEXT") -> AsyncOpenAI:
        if capability == "VISION":
            api_key = settings.vision_api_key or settings.llm_api_key or "mock-key"
            base_url = settings.vision_base_url or settings.llm_base_url
        elif capability == "EMBEDDING":
            api_key = settings.embedding_api_key or settings.llm_api_key or "mock-key"
            base_url = settings.embedding_base_url or settings.llm_base_url
        else:
            api_key = settings.llm_api_key or "mock-key"
            base_url = settings.llm_base_url

        cache_key = (base_url, api_key)
        if cache_key not in self._clients:
            self._clients[cache_key] = AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=45.0,
            )
        return self._clients[cache_key]

    @staticmethod
    def _has_real_key(api_key: str) -> bool:
        return bool(api_key) and api_key != "your-api-key-here"

    def resolve_model(self, tier: Literal["FAST", "REASONING", "VISION"]) -> str:
        if tier == "FAST":
            return settings.fast_model
        if tier == "VISION":
            return settings.vision_model
        return settings.reasoning_model

    async def embed_text(self, text: str) -> list[float]:
        emb_key = settings.embedding_api_key or settings.llm_api_key
        t0 = time.perf_counter()
        if settings.mock_llm or not self._has_real_key(emb_key):
            vec = deterministic_hash_embedding(text, dim=settings.embedding_dim)
            _record_model_call(
                capability="EMBEDDING",
                task_tier="EMBEDDING",
                model="local-hash-embedding",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                status="MOCK",
                prompt_tokens=max(len(text) // 3, 1),
            )
            return vec
        try:
            client = self._get_client("EMBEDDING")
            resp = await client.embeddings.create(
                model=settings.embedding_model,
                input=text[:4000],
                dimensions=settings.embedding_dim,
            )
            _record_model_call(
                capability="EMBEDDING",
                task_tier="EMBEDDING",
                model=settings.embedding_model,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                status="OK",
                prompt_tokens=max(len(text) // 3, 1),
            )
            return list(resp.data[0].embedding)
        except Exception as exc:
            _record_model_call(
                capability="EMBEDDING",
                task_tier="EMBEDDING",
                model=settings.embedding_model,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                status="FALLBACK",
                fallback_reason=f"embedding_api_error: {type(exc).__name__}: {exc}",
            )
            return deterministic_hash_embedding(text, dim=settings.embedding_dim)

    async def chat_complete(
        self,
        task_tier: Literal["FAST", "REASONING"],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
    ) -> Any:
        model_name = self.resolve_model(task_tier)
        t0 = time.perf_counter()
        if not settings.mock_llm and self._has_real_key(settings.llm_api_key):
            safe_messages, _ = mask_messages_pii(messages) if settings.pii_masking_enabled else (messages, {})
            client = self._get_client("TEXT")
            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": safe_messages,
                "temperature": temperature,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            try:
                resp = await client.chat.completions.create(**kwargs)
                usage = getattr(resp, "usage", None)
                _record_model_call(
                    capability="CHAT",
                    task_tier=task_tier,
                    model=model_name,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    status="OK",
                    prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                )
                return resp
            except Exception as exc:
                _record_model_call(
                    capability="CHAT",
                    task_tier=task_tier,
                    model=model_name,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    status="FALLBACK",
                    fallback_reason=f"chat_api_error: {type(exc).__name__}: {exc}",
                )
                return MockCompletion(
                    choices=[
                        MockChoice(
                            message=MockMessage(
                                role="assistant",
                                content=f"模型调用异常，已触发安全降级转人工复核 ({type(exc).__name__})。",
                                tool_calls=None,
                            )
                        )
                    ],
                    usage=MockUsage(0, 0, 0),
                    model=f"fallback:{model_name}",
                )

        res = self._mock_chat_complete(model_name, messages, tools)
        _record_model_call(
            capability="CHAT",
            task_tier=task_tier,
            model=res.model,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            status="MOCK",
            prompt_tokens=res.usage.prompt_tokens,
            completion_tokens=res.usage.completion_tokens,
        )
        return res

    def _mock_chat_complete(
        self,
        model_name: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> MockCompletion:
        """Deterministic multi-step tool-calling mock for zero-cost end-to-end verification."""
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        user_payload = {}
        for m in messages:
            if m.get("role") == "user":
                try:
                    user_payload = json.loads(m.get("content", "{}"))
                    break
                except Exception:
                    pass

        order_id = user_payload.get("order_id", "")
        avail_tool_names = {t["function"]["name"] for t in (tools or [])}

        # Step 1 in mock investigation: invoke IM search concurrently if not yet called
        if tools and len(tool_msgs) == 0 and order_id:
            calls: list[MockToolCall] = []
            if "search_im_messages" in avail_tool_names:
                calls.append(
                    MockToolCall(
                        id="call_im_01",
                        type="function",
                        function=MockToolCallFunction(
                            name="search_im_messages",
                            arguments=json.dumps({"order_id": order_id, "keywords": "运费"}, ensure_ascii=False),
                        ),
                    )
                )
            if "get_logistics_and_weight" in avail_tool_names:
                calls.append(
                    MockToolCall(
                        id="call_log_01",
                        type="function",
                        function=MockToolCallFunction(
                            name="get_logistics_and_weight",
                            arguments=json.dumps({"order_id": order_id}, ensure_ascii=False),
                        ),
                    )
                )
            if calls:
                prompt_tok = sum(len(str(m.get("content", ""))) for m in messages) // 3
                return MockCompletion(
                    choices=[MockChoice(message=MockMessage(role="assistant", content=None, tool_calls=calls))],
                    usage=MockUsage(prompt_tokens=prompt_tok, completion_tokens=48, total_tokens=prompt_tok + 48),
                    model=f"mock:{model_name}",
                )

        # Final step: ready to synthesize structured ruling
        prompt_tok = sum(len(str(m.get("content", ""))) for m in messages) // 3
        return MockCompletion(
            choices=[
                MockChoice(
                    message=MockMessage(
                        role="assistant",
                        content="已完成跨系统客观证据核验、聊天承诺排查与平台细则比对，准备生成结构化仲裁结论。",
                        tool_calls=None,
                    )
                )
            ],
            usage=MockUsage(prompt_tokens=prompt_tok, completion_tokens=64, total_tokens=prompt_tok + 64),
            model=f"mock:{model_name}",
        )

    async def parse_structured(
        self,
        messages: list[dict[str, Any]],
        response_format: type[TModel],
        task_tier: Literal["FAST", "REASONING"] = "REASONING",
        mock_builder: Any = None,
    ) -> TModel:
        t0 = time.perf_counter()
        model_name = self.resolve_model(task_tier)
        if settings.mock_llm or not self._has_real_key(settings.llm_api_key):
            if mock_builder is not None:
                out = mock_builder()
                _record_model_call(
                    capability="STRUCTURED",
                    task_tier=task_tier,
                    model=f"mock:{model_name}",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    status="MOCK",
                )
                return out
            raise RuntimeError("mock_builder is required in MOCK_LLM mode")

        client = self._get_client("TEXT")
        schema_json = json.dumps(response_format.model_json_schema(), ensure_ascii=False)
        safe_base, _ = mask_messages_pii(messages) if settings.pii_masking_enabled else (messages, {})
        guided_messages = list(safe_base) + [
            {
                "role": "system",
                "content": f"严格仅输出符合以下 JSON Schema 的纯 JSON 对象，不要包含 Markdown 代码块或多余解释：\n{schema_json}",
            }
        ]
        last_err: Exception | None = None
        for _ in range(2):
            try:
                resp = await client.chat.completions.create(
                    model=model_name,
                    messages=guided_messages,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                raw = resp.choices[0].message.content or "{}"
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
                parsed = response_format.model_validate_json(raw)
                usage = getattr(resp, "usage", None)
                _record_model_call(
                    capability="STRUCTURED",
                    task_tier=task_tier,
                    model=model_name,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    status="OK",
                    prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                )
                return parsed
            except Exception as exc:
                last_err = exc
                guided_messages.append({"role": "user", "content": f"上次输出 JSON 校验失败({exc})，请严格按 Schema 修正输出。"})
        _record_model_call(
            capability="STRUCTURED",
            task_tier=task_tier,
            model=model_name,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            status="FALLBACK",
            fallback_reason=f"structured_parse_failed: {type(last_err).__name__ if last_err else 'Error'}: {last_err}",
        )
        if mock_builder is not None:
            return mock_builder()
        raise RuntimeError(f"Structured output parsing failed: {last_err}")

    async def call_vision_json(
        self,
        image_path: Path,
        prompt: str,
        response_format: type[TModel],
        mock_builder: Any = None,
    ) -> TModel:
        t0 = time.perf_counter()
        model_name = self.resolve_model("VISION")
        vis_key = settings.vision_api_key or settings.llm_api_key
        if settings.mock_llm or not self._has_real_key(vis_key):
            if mock_builder is not None:
                out = mock_builder()
                _record_model_call(
                    capability="VISION",
                    task_tier="VISION",
                    model=f"mock:{model_name}",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    status="MOCK",
                )
                return out
            raise RuntimeError("mock_builder is required in MOCK_LLM mode")

        img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        ext = image_path.suffix.lstrip(".").lower() or "png"
        mime = "jpeg" if ext in ("jpg", "jpeg") else ext
        schema_json = json.dumps(response_format.model_json_schema(), ensure_ascii=False)
        client = self._get_client("VISION")
        try:
            resp = await client.chat.completions.create(
                model=model_name,
                temperature=0.0,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"{prompt}\n\n请仅输出符合该 JSON Schema 的 JSON：\n{schema_json}",
                            },
                            {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{img_b64}"}},
                        ],
                    }
                ],
            )
            raw = resp.choices[0].message.content or "{}"
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
            parsed = response_format.model_validate_json(raw)
            usage = getattr(resp, "usage", None)
            _record_model_call(
                capability="VISION",
                task_tier="VISION",
                model=model_name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                status="OK",
                prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            )
            return parsed
        except Exception as exc:
            _record_model_call(
                capability="VISION",
                task_tier="VISION",
                model=model_name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                status="FALLBACK",
                fallback_reason=f"vision_api_error: {type(exc).__name__}: {exc}",
            )
            if mock_builder is not None:
                return mock_builder()
            raise


model_router = ModelRouter()
