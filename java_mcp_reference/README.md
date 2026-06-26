# Java MCP Reference Files

These files are reference copies of the Java MCP classes used by the formulary
sub-agent. They are kept here so the Python agent and Java MCP contract can be
reviewed together.

Only MCP/tool-contract files belong in this folder. Legacy Java chat
orchestrator/state-machine classes were intentionally removed because this
repository is the Python/DSPy sub-agent and should not preserve deterministic
Java chat workflow behavior.

Key MCP improvements in `DrugFormularyMCPServer.java`:

- Tool descriptions are capability-first instead of step-machine instructions.
- `/mcp/tools/list` includes `outputSchema`, `examples`, `x-agent-hints`, and
  `x-display` metadata for LLM/DSPy planning and response rendering.
- `/mcp/tools/list` supports both GET and POST discovery because the Python
  MCP client uses GET while some MCP clients use POST.
- Drug, plan, and pharmacy tools return all selectable `responseOptions`; the
  agent can still compact context for the LLM, but it must retain every option
  in session memory so later user selections such as "option 28" work.
- `find_pharmacy.radius` is typed as an integer with bounds.
- `check_drug_coverage` declares conditional U65 `pharmacyNpi` requirements.
- O65 default pharmacy NPI is configurable with
  `druglookup.o65-default-pharmacy-npi`.
- U65 fallback pharmacy NPI is optional with
  `druglookup.u65-fallback-pharmacy-npi`; when blank, U65 coverage requires a
  pharmacy selected from `find_pharmacy`.

The Python agent mirrors these expectations through the framework MCP boundary
and compatibility registry in `app/tools/registry.py`.
