# Drug-name extraction verification

The request interpreter now applies the same sanitizer to both DSPy/Bedrock output and the deterministic fallback parser.

## Verified user messages

| User message | Intent | Drug output | Strength | Pharmacy |
|---|---|---|---|---|
| Show me the coverage results for Lipitor? | coverage | Lipitor | — | — |
| Give me coverage details for Jardiance. | coverage | Jardiance | — | — |
| Tell me whether Eliquis is covered. | coverage | Eliquis | — | — |
| Can you look up Ozempic for me? | coverage | Ozempic | — | — |
| Show coverage for Lipitor and Metformin. | coverage | Lipitor; Metformin | — | — |
| Check Jardiance 10 mg and Eliquis 5 mg. | coverage | Jardiance; Eliquis | 10 mg; 5 mg | — |
| Give me details for Jardiance 10 mg. | coverage | Jardiance | 10 mg | — |
| How much is Ozempic 0.5 mg at CVS? | pricing | Ozempic | 0.5 mg | CVS |
| Could you show me formulary information about Lipitor? | coverage | Lipitor | — | — |
| What tier is Lipitor? | tier | Lipitor | — | — |
| Please show me the coverage details for Atorvastatin 20 mg tablet. | coverage | Atorvastatin | 20 mg | — |
| Tell me the price of Eliquis 5 mg at Walgreens. | pricing | Eliquis | 5 mg | Walgreens |

## Verified malformed LLM candidates

| Raw candidate | Sanitized output |
|---|---|
| me the coverage results for Lipitor | Lipitor |
| the details for Jardiance 10 mg | Jardiance |
| coverage information about Eliquis | Eliquis |
| price of Ozempic 0.5 mg injection | Ozempic |
| show me formulary details for Metformin | Metformin |

Candidates that still contain request-language terms after normalization are rejected rather than sent to Java MCP `search_drugs`.
