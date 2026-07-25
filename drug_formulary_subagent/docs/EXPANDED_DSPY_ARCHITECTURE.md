# Expanded DSPy reasoning architecture

The project now uses DSPy across the language/reasoning layer while retaining deterministic execution controls.

## DSPy modules

1. `IntentClassificationSignature` classifies intent and request type.
2. `FormularyEntityExtractionSignature` extracts drugs, strengths, forms, pharmacies, ZIP, radius, and selections.
3. `FollowupResolutionSignature` resolves pronouns, corrections, and references against private session state.
4. `DrugNameRepairSignature` repairs malformed medication candidates.
5. `ToolPlanSignature` proposes a plan from the live `tools/list` catalog.
6. `ClarificationSignature` writes member-facing selection questions using sanitized labels only.
7. `ToolErrorRecoverySignature` proposes one of four allow-listed recovery actions.
8. `ToolResultInterpretationSignature` structures validated Java MCP facts.
9. `GroundedResponseSignature` writes the final answer using only validated facts.

## Deterministic Python controls

DSPy proposals do not execute directly. Python still owns:

- medication candidate normalization and rejection;
- Pydantic schema validation;
- session mutation and invalidation;
- U65/O65 and coverage/pricing policy;
- live MCP tool-name and argument-schema validation;
- plan, drug ID, and pharmacy NPI provenance;
- JSON-RPC execution, timeout, and decoding;
- retries and allow-listed recovery actions;
- suppression of internal identifiers.

## Runtime sequence

```text
message
 -> DSPy intent + entity + follow-up modules
 -> Python merge, normalization, and validation
 -> DSPy advisory tool plan
 -> Python validation against live tools/list
 -> deterministic workflow and Java MCP calls
 -> Python result validation
 -> DSPy result interpretation and response writing
 -> deterministic safe fallback when the LLM fails
```

## DSPy optimization

`optimization/compile_dspy.py` demonstrates offline `MIPROv2` compilation. Compilation must happen outside request handling. Review and version the resulting artifact before deployment.
