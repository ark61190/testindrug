# Java MCP Reference Files

These files are reference copies of the Java MCP classes used by the formulary
sub-agent. They are kept here so the Python agent and Java MCP contract can be
reviewed together.

Only MCP/tool-contract files belong in this folder. Legacy Java chat
orchestrator/state-machine classes were intentionally removed because this
repository is the Python/DSPy sub-agent and should not preserve deterministic
Java chat workflow behavior.

Key MCP improvements in `DrugFormularyMCPServer.java`:

- The files now live under a normal Spring source tree:
  `src/main/java/org/bcbsal/druglookup/...`.
- `DrugFormularyMcpApplication.java` provides a runnable Spring Boot entrypoint
  when this source is used inside the Java druglookup service/module.
- `application.yml` sets `server.servlet.context-path=/prime-drug-rest-api`,
  so the Python agent can use:
  `MCP_BASE_URL=http://localhost:8080/prime-drug-rest-api/mcp`.
- The server exposes a JSON-RPC MCP-style entrypoint at `POST /mcp` for
  `initialize`, `ping`, `tools/list`, and `tools/call`.
- The server also keeps REST-compatible endpoints used by the Python client:
  `GET|POST /mcp/tools/list` and `POST /mcp/tools/call`.
- Tool descriptions are capability-first instead of step-machine instructions.
- `/mcp/tools/list` includes `outputSchema`, `examples`, `x-agent-hints`, and
  `x-display` metadata for LLM/DSPy planning and response rendering.
- `/mcp/tools/list` supports both GET and POST discovery because the Python
  MCP client uses GET while some MCP clients use POST.
- `get_plans` accepts `planName` and `year` without `serviceType`; Java MCP
  resolves the matching plan and returns whether it is U65 or O65.
- Drug, plan, and pharmacy tools return all selectable `responseOptions`; the
  agent can still compact context for the LLM, but it must retain every option
  in session memory so later user selections such as "option 28" work.
- Context-only session helpers and ZIP-guess confirmation helpers are not
  advertised; the Python sub-agent owns conversation/session state and asks for
  a 5-digit ZIP directly when needed.
- `find_pharmacy.radius` is typed as an integer with bounds.
- `check_drug_coverage` declares conditional U65 `pharmacyNpi` requirements.
- O65 default pharmacy NPI is configurable with
  `druglookup.o65-default-pharmacy-npi`.
- U65 fallback pharmacy NPI is optional with
  `druglookup.u65-fallback-pharmacy-npi`; when blank, U65 coverage requires a
  pharmacy selected from `find_pharmacy`.

The Python agent mirrors these expectations through the framework MCP boundary
and compatibility registry in `app/tools/registry.py`.

## Running In The Java Service

This reference controller depends on the real Java service beans:

- `DrugGroupsRepo`
- `DrugCoveragesRepo`
- `DrugPricingRepo`
- `PlansInfoService`
- `PharmacyService`

To run it as the real MCP server, copy or keep the `src/main/java` and
`src/main/resources` files in the Java druglookup Spring Boot service where
those beans already exist, then start Spring Boot normally:

```bash
mvn spring-boot:run
```

Smoke checks:

```bash
curl http://localhost:8080/prime-drug-rest-api/mcp/health
curl http://localhost:8080/prime-drug-rest-api/mcp/tools/list
curl -X POST http://localhost:8080/prime-drug-rest-api/mcp/tools/call \
  -H 'Content-Type: application/json' \
  -d '{"name":"validate_coverage_readiness","arguments":{"serviceType":"U65","drugId":"57844-0105-01","planCode":"EAKTQCCBR","pharmacyNpi":"1596487235"}}'
```

Python agent config:

```bash
MCP_BASE_URL=http://localhost:8080/prime-drug-rest-api/mcp
```
