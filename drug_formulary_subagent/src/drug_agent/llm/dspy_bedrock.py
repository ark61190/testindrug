from __future__ import annotations


def create_dspy_bedrock_lm(model_id: str, region_name: str):
    """Create DSPy's LiteLLM-backed Amazon Bedrock adapter.

    AWS credentials use the normal boto3 credential chain. The `bedrock/`
    provider prefix is the LiteLLM/DSPy model notation.
    """
    import dspy

    return dspy.LM(
        f"bedrock/{model_id}",
        aws_region_name=region_name,
        temperature=0.0,
        max_tokens=1400,
    )
