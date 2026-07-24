from __future__ import annotations
import json
from typing import Any
import boto3

class BedrockConverseLM:
    """Small Bedrock adapter used by DSPy-facing modules and safe JSON generation."""
    def __init__(self, model_id: str, region_name: str):
        self.model_id = model_id
        self.client = boto3.client("bedrock-runtime", region_name=region_name)

    def complete(self, system: str, user: str, *, max_tokens: int = 1200, temperature: float = 0.0) -> str:
        response = self.client.converse(
            modelId=self.model_id,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
        )
        return "".join(x.get("text", "") for x in response["output"]["message"]["content"])

    def complete_json(self, system: str, payload: dict[str, Any]) -> dict[str, Any]:
        text = self.complete(system + " Return only valid JSON.", json.dumps(payload, default=str))
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start: raise ValueError("Bedrock response did not contain JSON")
        return json.loads(text[start:end+1])
