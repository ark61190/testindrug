"""Offline DSPy compilation example.

Run only in a controlled development/evaluation environment with Bedrock access.
Do not compile prompts during an API request. Persist reviewed compiled programs
and deploy them as versioned artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path

import dspy

from drug_agent.dspy_modules import RequestInterpretationSignature
from drug_agent.llm.dspy_bedrock import create_dspy_bedrock_lm


def metric(example, prediction, trace=None) -> float:
    try:
        expected = json.loads(example.parsed_request_json)
        actual = json.loads(prediction.parsed_request_json)
    except Exception:
        return 0.0
    intent_score = float(expected.get("intent") == actual.get("intent"))
    expected_names = [d.get("name", "").lower() for d in expected.get("drugs", [])]
    actual_names = [d.get("name", "").lower() for d in actual.get("drugs", [])]
    drug_score = float(expected_names == actual_names)
    return 0.4 * intent_score + 0.6 * drug_score


def load_trainset(path: Path):
    examples = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        examples.append(
            dspy.Example(
                latest_message=row["message"],
                active_state_json=json.dumps(row.get("state", {})),
                parsed_request_json=json.dumps(row["expected"]),
            ).with_inputs("latest_message", "active_state_json")
        )
    return examples


def main():
    lm = create_dspy_bedrock_lm(
        "anthropic.claude-3-5-sonnet-20240620-v1:0",
        "us-east-1",
    )
    student = dspy.Predict(RequestInterpretationSignature)
    trainset = load_trainset(Path("optimization/trainset.jsonl"))
    optimizer = dspy.MIPROv2(metric=metric, auto="medium")
    with dspy.context(lm=lm):
        compiled = optimizer.compile(student=student, trainset=trainset)
    Path("artifacts").mkdir(exist_ok=True)
    compiled.save("artifacts/request_interpreter_compiled.json")


if __name__ == "__main__":
    main()
