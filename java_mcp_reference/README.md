# Java MCP Reference Files

These files are reference copies of the Java MCP classes used by the formulary
sub-agent. They are kept here so the Python agent and Java MCP contract can be
reviewed together.

Key MCP improvements in `DrugFormularyMCPServer.java`:

- Tool descriptions are capability-first instead of step-machine instructions.
- `/mcp/tools/list` includes `outputSchema`, `examples`, `x-agent-hints`, and
  `x-display` metadata for LLM/DSPy planning and response rendering.
- `find_pharmacy.radius` is typed as an integer with bounds.
- `check_drug_coverage` declares conditional U65 `pharmacyNpi` requirements.
- O65 default pharmacy NPI is configurable with
  `druglookup.o65-default-pharmacy-npi`.
- U65 fallback pharmacy NPI is optional with
  `druglookup.u65-fallback-pharmacy-npi`; when blank, U65 coverage requires a
  pharmacy selected from `find_pharmacy`.

The Python agent mirrors these expectations in `app/tools/registry.py` through
capability enrichment and conditional schema validation.
