package org.bcbsal.druglookup.mcp;

import com.fasterxml.jackson.databind.ObjectMapper;
import lombok.extern.log4j.Log4j2;
import org.bcbsal.druglookup.restservice.constant.PlanLookupCriteria;
import org.bcbsal.druglookup.restservice.dto.out.v2.PlanInfo;
import org.bcbsal.druglookup.restservice.dto.out.v2.drugcoveragedto.DrugCoveragesDTO;
import org.bcbsal.druglookup.restservice.dto.out.v2.drugcoveragedto.DrugFormularystatusDTO;
import org.bcbsal.druglookup.restservice.dto.out.v2.drugcoveragedto.PlanDTO;
import org.bcbsal.druglookup.restservice.dto.out.v2.druggroupsdto.DrugGroupsDTO;
import org.bcbsal.druglookup.restservice.dto.out.v2.PharmacyDTO;
import org.bcbsal.druglookup.restservice.services.DrugCoveragesRepo;
import org.bcbsal.druglookup.restservice.services.DrugGroupsRepo;
import org.bcbsal.druglookup.restservice.services.DrugPricingRepo;
import org.bcbsal.druglookup.restservice.services.PharmacyService;
import org.bcbsal.druglookup.restservice.services.PlansInfoService;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.*;

import java.util.*;
import java.util.stream.Collectors;

/**
 * MCP Server — Drug Formulary capabilities.
 *
 * The tools expose compact, structured agent metadata in addition to the raw
 * domain data. The Python/DSPy sub-agent owns orchestration and uses that
 * metadata to decide whether to ask the user, call another capability, or
 * generate a final answer.
 */
@RestController
@RequestMapping("/mcp")
@Log4j2
public class DrugFormularyMCPServer {

    private static final String SERVICE_TYPE_U65 = "U65";
    private static final String SERVICE_TYPE_O65 = "O65";
    private static final String AGENT_CONTRACT_VERSION = "formulary-agent-result-v2";

    @Value("${druglookup.o65-default-pharmacy-npi:0000000000}")
    private String o65DefaultPharmacyNpi = "0000000000";

    @Value("${druglookup.u65-fallback-pharmacy-npi:}")
    private String u65FallbackPharmacyNpi = "";

    private final DrugGroupsRepo<DrugGroupsDTO>       drugGroupsRepo;
    private final DrugCoveragesRepo<DrugCoveragesDTO> drugCoveragesRepo;
    private final DrugPricingRepo<DrugCoveragesDTO>   drugPricingRepo;
    private final PlansInfoService                     plansInfoService;
    private final PharmacyService<PharmacyDTO>         pharmacyService;
    private final ObjectMapper                         mapper = new ObjectMapper();

    public DrugFormularyMCPServer(
            DrugGroupsRepo<DrugGroupsDTO>       drugGroupsRepo,
            DrugCoveragesRepo<DrugCoveragesDTO> drugCoveragesRepo,
            DrugPricingRepo<DrugCoveragesDTO>   drugPricingRepo,
            @Qualifier("experimental") PlansInfoService plansInfoService,
            PharmacyService<PharmacyDTO>         pharmacyService) {

        this.drugGroupsRepo    = drugGroupsRepo;
        this.drugCoveragesRepo = drugCoveragesRepo;
        this.drugPricingRepo   = drugPricingRepo;
        this.plansInfoService  = plansInfoService;
        this.pharmacyService   = pharmacyService;
    }

    // ======================================================================
    //  MCP PROTOCOL — JSON-RPC entrypoint
    // ======================================================================

    @PostMapping(consumes = MediaType.APPLICATION_JSON_VALUE,
                 produces = MediaType.APPLICATION_JSON_VALUE)
    public Map<String, Object> jsonRpc(@RequestBody Map<String, Object> request) {
        Object id = request.get("id");
        String method = stringValue(request.get("method"));

        try {
            Object result = switch (method) {
                case "initialize" -> Map.of(
                        "protocolVersion", "2024-11-05",
                        "serverInfo", Map.of(
                                "name", "prime-drug-formulary-mcp",
                                "version", "1.0.0"
                        ),
                        "capabilities", Map.of(
                                "tools", Map.of("listChanged", false)
                        )
                );
                case "ping" -> Collections.emptyMap();
                case "notifications/initialized" -> Collections.emptyMap();
                case "tools/list" -> listTools();
                case "tools/call" -> callToolEnvelope(asMap(request.get("params")));
                default -> throw new NoSuchElementException("Unsupported MCP method: " + method);
            };
            return jsonRpcResult(id, result);
        } catch (NoSuchElementException e) {
            return jsonRpcError(id, -32601, e.getMessage());
        } catch (IllegalArgumentException e) {
            return jsonRpcError(id, -32602, e.getMessage());
        } catch (Exception e) {
            log.error("MCP JSON-RPC error method={}: {}", method, e.getMessage(), e);
            return jsonRpcError(id, -32603, e.getMessage());
        }
    }

    // ======================================================================
    //  MCP PROTOCOL — tools/list
    // ======================================================================

    @RequestMapping(
            value = "/tools/list",
            method = {RequestMethod.GET, RequestMethod.POST},
            produces = MediaType.APPLICATION_JSON_VALUE)
    public Map<String, Object> listTools() {
        return Map.of("tools", List.of(

                toolDef("start_session",
                        "Initialize or update the formulary session when the member's plan type is known. " +
                        "Use this when the user states Individual/Under-65 (U65) or Medicare/Over-65 (O65), " +
                        "or when the session has no serviceType and the user chooses one. " +
                        "If serviceType is ambiguous, ask a follow-up question instead of calling this tool.",
                        Map.of(
                            "type", "object",
                            "required", List.of("serviceType"),
                            "additionalProperties", false,
                            "properties", Map.of(
                                "serviceType", Map.of(
                                    "type", "string",
                                    "enum", List.of("U65", "O65"),
                                    "description", "U65 = Individual / Under-65 plan. O65 = Medicare / Over-65 plan.")
                            )
                        )),

                toolDef("find_pharmacy",
                        "Find pharmacies by ZIP code and radius for U65 pricing. " +
                        "Use only when serviceType is U65 and a pharmacyNpi is not already known, " +
                        "or when the user asks to change pharmacy. Returns pharmacyNpi values that can be " +
                        "offered as choices and later passed to check_drug_coverage. Do not use for O65.",
                        Map.of(
                            "type", "object",
                            "required", List.of("zipCode", "radius"),
                            "additionalProperties", false,
                            "properties", Map.of(
                                "zipCode", Map.of(
                                    "type", "string",
                                    "pattern", "^\\d{5}$",
                                    "description", "Five-digit member ZIP code, e.g. '35209'"),
                                "radius", Map.of(
                                    "type", "integer",
                                    "minimum", 1,
                                    "maximum", 100,
                                    "description", "Search radius in miles from 1 to 100, e.g. 5. Do not put pharmacyNpi here.")
                            )
                        )),

                toolDef("search_drugs",
                        "Search formulary drugs by name and serviceType. " +
                        "Use for one or more named drugs after serviceType is known. " +
                        "Returns drugId values required by check_drug_coverage. " +
                        "If multiple matches are returned, the agent should use strength/form/generic-brand " +
                        "preferences or present choices to the user.",
                        Map.of(
                            "type", "object",
                            "required", List.of("name", "serviceType"),
                            "additionalProperties", false,
                            "properties", Map.of(
                                "name", Map.of(
                                    "type", "string",
                                    "minLength", 2,
                                    "description", "Drug name or first 3+ letters, e.g. 'add' for Adderall"),
                                "serviceType", Map.of(
                                    "type", "string",
                                    "enum", List.of("U65", "O65"),
                                    "description", "Must match the serviceType chosen in start_session.")
                            )
                        )),

                toolDef("get_plans",
                        "List available plans for a serviceType and plan year. " +
                        "Use when a coverage request needs a planCode and the session lacks one, " +
                        "or when the user asks to compare or change plans. " +
                        "Returns planCode and planDescription values.",
                        Map.of(
                            "type", "object",
                            "required", List.of("year", "serviceType"),
                            "additionalProperties", false,
                            "properties", Map.of(
                                "year", Map.of(
                                    "type", "string",
                                    "pattern", "^20\\d{2}$",
                                    "description", "Plan year, e.g. '2026'"),
                                "serviceType", Map.of(
                                    "type", "string",
                                    "enum", List.of("U65", "O65"),
                                    "description", "Must match the serviceType chosen in start_session.")
                            )
                        )),

                toolDef("check_drug_coverage",
                        "Check formulary coverage for a resolved drugId on a resolved planCode and year. " +
                        "Returns coverage display, tier, restrictions, U65 pricing when pharmacyNpi is supplied, " +
                        "pricing notes, and possible brand/generic equivalents. " +
                        "Use only after drugId and planCode are known.",
                        Map.of(
                            "type", "object",
                            "required", List.of("drugId", "planCode", "year", "serviceType"),
                            "additionalProperties", false,
                            "properties", Map.of(
                                "drugId", Map.of(
                                    "type", "string",
                                    "description", "NDC drug ID from search_drugs result, e.g. '57844-0105-01'"),
                                "planCode", Map.of(
                                    "type", "string",
                                    "description", "Prime formulary plan code from get_plans, e.g. 'EAKTQCCBR'"),
                                "year", Map.of(
                                    "type", "string",
                                    "pattern", "^20\\d{2}$",
                                    "description", "Plan year, e.g. '2026'"),
                                "serviceType", Map.of(
                                    "type", "string",
                                    "enum", List.of("U65", "O65"),
                                    "description", "Must match the serviceType chosen in start_session."),
                                "pharmacyNpi", Map.of(
                                    "type", "string",
                                    "pattern", "^\\d{10}$",
                                    "description", "U65 only — pharmacy NPI from find_pharmacy. " +
                                                   "Do not pass this for O65/Medicare.")
                            ),
                            "allOf", List.of(Map.of(
                                "if", Map.of("properties", Map.of("serviceType", Map.of("const", "U65"))),
                                "then", Map.of("required", List.of("pharmacyNpi"))
                            ))
                        ))
        ));
    }

    // ======================================================================
    //  MCP PROTOCOL — tools/call
    // ======================================================================

    @PostMapping(value = "/tools/call",
                 consumes = MediaType.APPLICATION_JSON_VALUE,
                 produces = MediaType.APPLICATION_JSON_VALUE)
    public Map<String, Object> callTool(@RequestBody Map<String, Object> request) {
        return callToolEnvelope(request);
    }

    private Map<String, Object> callToolEnvelope(Map<String, Object> request) {

        String toolName = request == null ? "" : stringValue(request.get("name"));

        Map<String, Object> args = request != null && request.containsKey("arguments")
                ? asMap(request.get("arguments"))
                : Collections.emptyMap();

        log.debug("MCP tool call: name={} args={}", toolName, args);

        try {
            Object result = switch (toolName == null ? "" : toolName) {
                case "start_session"      -> toolStartSession(args);
                case "search_drugs"       -> toolSearchDrugs(args);
                case "get_plans"          -> toolGetPlans(args);
                case "check_drug_coverage"-> toolCheckDrugCoverage(args);
                case "find_pharmacy"      -> toolFindPharmacy(args);
                default -> throw new IllegalArgumentException(
                        "Unknown tool: '" + toolName + "'. Call tools/list to see available tools.");
            };
            return successResponse(result);

        } catch (IllegalArgumentException e) {
            log.warn("MCP argument error: {}", e.getMessage());
            return errorResponse("INVALID_ARGUMENT", e.getMessage());
        } catch (Exception e) {
            log.error("MCP tool error [{}]: {}", toolName, e.getMessage(), e);
            return errorResponse("TOOL_ERROR", e.getMessage());
        }
    }

    @GetMapping("/health")
    public Map<String, String> health() {
        return Map.of("status", "UP", "service", "Prime Drug Formulary MCP");
    }

    // ======================================================================
    //  TOOL 0 — start_session
    //  Determines the conversation flow based on U65 or O65
    // ======================================================================

    private Object toolStartSession(Map<String, Object> args) {
        String serviceType = require(args, "serviceType");
        boolean isO65 = SERVICE_TYPE_O65.equalsIgnoreCase(serviceType);

        log.debug("start_session: serviceType={}", serviceType);

        Map<String, Object> contextUpdates = new LinkedHashMap<>();
        contextUpdates.put("serviceType", isO65 ? SERVICE_TYPE_O65 : SERVICE_TYPE_U65);

        List<Map<String, Object>> nextActions = isO65
                ? List.of(
                    nextToolAction("search_drugs", "Resolve the requested drug name to drugId.", List.of("name", "serviceType")),
                    nextToolAction("get_plans", "Resolve the member's Medicare plan to planCode.", List.of("year", "serviceType"))
                )
                : List.of(
                    nextToolAction("find_pharmacy", "Resolve selected pharmacy to pharmacyNpi for U65 pricing.", List.of("zipCode", "radius")),
                    nextToolAction("search_drugs", "Resolve the requested drug name to drugId.", List.of("name", "serviceType")),
                    nextToolAction("get_plans", "Resolve the member's individual plan to planCode.", List.of("year", "serviceType"))
                );

        if (isO65) {
            Map<String, Object> response = new LinkedHashMap<>();
            response.put("serviceType", SERVICE_TYPE_O65);
            response.put("planType", "Medicare / Over-65");
            response.put("pricingNote", "Pricing is not available for Medicare plans.");
            response.put("nextStep", "Resolve drugId and planCode, then check coverage.");
            response.put("flow", List.of("search_drugs", "get_plans", "check_drug_coverage"));
            response.put("agent", agentEnvelope(
                    "start_session",
                    "context_ready",
                    "Medicare / Over-65 formulary context is ready.",
                    false,
                    contextUpdates,
                    Collections.emptyList(),
                    nextActions
            ));
            return response;
        } else {
            Map<String, Object> response = new LinkedHashMap<>();
            response.put("serviceType", SERVICE_TYPE_U65);
            response.put("planType", "Individual / Under-65");
            response.put("pricingNote", "Pricing is available for U65 plans. A selected pharmacy NPI is required.");
            response.put("nextStep", "Resolve pharmacyNpi, drugId, and planCode, then check coverage.");
            response.put("flow", List.of("find_pharmacy", "search_drugs", "get_plans", "check_drug_coverage"));
            response.put("agent", agentEnvelope(
                    "start_session",
                    "context_ready",
                    "Individual / Under-65 formulary context is ready.",
                    false,
                    contextUpdates,
                    Collections.emptyList(),
                    nextActions
            ));
            return response;
        }
    }

    // ======================================================================
    //  TOOL 1 — search_drugs
    //  Wraps: GET druglookup/api/v2/drug/search?name=add&serviceType=U65
    // ======================================================================

    private Object toolSearchDrugs(Map<String, Object> args) throws Exception {
        String name        = require(args, "name");
        String serviceType = require(args, "serviceType");

        log.debug("search_drugs: name={} serviceType={}", name, serviceType);

        DrugGroupsDTO dto = drugGroupsRepo.search(name, serviceType);

        if (dto == null || dto.getDrugGroup() == null || dto.getDrugGroup().isEmpty()) {
            Map<String, Object> response = new LinkedHashMap<>();
            response.put("found", false);
            response.put("query", name);
            response.put("serviceType", serviceType);
            response.put("message", "No drugs found matching '" + name + "'. Try a different spelling.");
            response.put("drugs", Collections.emptyList());
            response.put("agent", agentEnvelope(
                    "search_drugs",
                    "not_found",
                    "No matching drugs were found for '" + name + "'.",
                    false,
                    Collections.emptyMap(),
                    Collections.emptyList(),
                    List.of(askUserAction("Ask for the drug spelling, dosage, or an alternate medication name."))
            ));
            return response;
        }

        List<Map<String, Object>> drugs = dto.getDrugGroup().stream()
            .flatMap(group -> group.getDrug().stream().map(drug -> {
                Map<String, Object> d = new LinkedHashMap<>();
                d.put("drugId",          drug.getDrugId());
                d.put("drugName",        drug.getDrugName());
                d.put("drugDescription", drug.getDrugDescription());
                d.put("doseForm",        drug.getDoseForm());
                d.put("isGeneric",       drug.getGeneric());
                d.put("groupName",       group.getDrugGroupName());
                return d;
            }))
            .collect(Collectors.toList());

        boolean selectionRequired = drugs.size() != 1;
        Map<String, Object> contextUpdates = new LinkedHashMap<>();
        contextUpdates.put("serviceType", serviceType);
        if (!selectionRequired) {
            Map<String, Object> onlyDrug = drugs.get(0);
            contextUpdates.put("drugId", onlyDrug.get("drugId"));
            contextUpdates.put("drugName", onlyDrug.get("drugName"));
            contextUpdates.put("drugDescription", onlyDrug.get("drugDescription"));
        }

        List<Map<String, Object>> options = drugs.stream()
                .map(d -> option(
                        String.valueOf(d.get("drugDescription")),
                        String.valueOf(d.get("drugId")),
                        d
                ))
                .collect(Collectors.toList());

        Map<String, Object> response = new LinkedHashMap<>();
        response.put("found", true);
        response.put("query", name);
        response.put("serviceType", serviceType);
        response.put("totalFound", drugs.size());
        response.put("drugs", drugs);
        response.put("responseOptions", options);
        response.put("nextStep", selectionRequired ? "Ask the member to choose a drug option." : "Drug resolved; continue with plan selection or coverage.");
        response.put("agent", agentEnvelope(
                "search_drugs",
                selectionRequired ? "selection_required" : "resolved",
                selectionRequired
                        ? "Multiple drug matches found. Ask the member to choose the exact drug, strength, and form."
                        : "Drug resolved to a single drugId.",
                selectionRequired,
                contextUpdates,
                options,
                selectionRequired
                        ? List.of(askUserAction("Ask which drug option matches the member's medication."))
                        : List.of(nextToolAction("get_plans", "Resolve the member's plan to planCode.", List.of("year", "serviceType")))
        ));
        return response;
    }

    // ======================================================================
    //  TOOL 2 — get_plans
    //  Wraps: GET drugplansinfo/api/plans?year=2026&criteria=SERVICE_TYPE&criteriaValue=U65
    // ======================================================================

    private Object toolGetPlans(Map<String, Object> args) throws Exception {
        String year        = require(args, "year");
        String serviceType = require(args, "serviceType");

        log.debug("get_plans: year={} serviceType={}", year, serviceType);

        Collection<PlanInfo> plans = plansInfoService.lookupPlans(
                year,
                PlanLookupCriteria.SERVICE_TYPE,
                new String[]{ serviceType }
        );

        if (plans == null || plans.isEmpty()) {
            Map<String, Object> response = new LinkedHashMap<>();
            response.put("found", false);
            response.put("year", year);
            response.put("serviceType", serviceType);
            response.put("message", "No plans found for year=" + year + " serviceType=" + serviceType);
            response.put("plans", Collections.emptyList());
            response.put("agent", agentEnvelope(
                    "get_plans",
                    "not_found",
                    "No plans were found for the selected year and service type.",
                    false,
                    Collections.emptyMap(),
                    Collections.emptyList(),
                    List.of(askUserAction("Ask for a different plan year or plan type."))
            ));
            return response;
        }

        List<Map<String, Object>> planList = plans.stream()
            .map(p -> {
                Map<String, Object> m = new LinkedHashMap<>();
                m.put("planCode",        p.getPlanId());
                m.put("planDescription", p.getPlanDescription());
                m.put("productCode",     p.getProductCode());
                m.put("hiosPlanId",      p.getHiosPlanId());
                m.put("serviceType",     p.getServiceType());
                m.put("planYear",        p.getYear());
                m.put("onExchange",      p.isOnExchange());
                return m;
            })
            .collect(Collectors.toList());

        boolean isO65 = SERVICE_TYPE_O65.equalsIgnoreCase(serviceType);
        String nextStep = isO65
                ? "Ask the member to choose their plan, then check coverage with drugId, planCode, year, and serviceType=O65."
                : "Ask the member to choose their plan, then check coverage with drugId, planCode, year, serviceType=U65, and pharmacyNpi.";

        boolean selectionRequired = planList.size() != 1;
        Map<String, Object> contextUpdates = new LinkedHashMap<>();
        contextUpdates.put("year", year);
        contextUpdates.put("serviceType", serviceType);
        if (!selectionRequired) {
            Map<String, Object> onlyPlan = planList.get(0);
            contextUpdates.put("planCode", onlyPlan.get("planCode"));
            contextUpdates.put("planDescription", onlyPlan.get("planDescription"));
        }

        List<Map<String, Object>> options = planList.stream()
                .map(p -> option(
                        String.valueOf(p.get("planDescription")) + " (" + p.get("planCode") + ")",
                        String.valueOf(p.get("planCode")),
                        p
                ))
                .collect(Collectors.toList());

        Map<String, Object> response = new LinkedHashMap<>();
        response.put("found", true);
        response.put("year", year);
        response.put("serviceType", serviceType);
        response.put("totalPlans", planList.size());
        response.put("plans", planList);
        response.put("responseOptions", options);
        response.put("nextStep", selectionRequired ? "Ask the member to choose a plan option." : nextStep);
        response.put("agent", agentEnvelope(
                "get_plans",
                selectionRequired ? "selection_required" : "resolved",
                selectionRequired
                        ? "Multiple plans found. Ask the member to choose the exact plan."
                        : "Plan resolved to a single planCode.",
                selectionRequired,
                contextUpdates,
                options,
                selectionRequired
                        ? List.of(askUserAction("Ask which plan option matches the member's plan."))
                        : List.of(nextToolAction("check_drug_coverage", "Check coverage after drugId and planCode are known.", List.of("drugId", "planCode", "year", "serviceType")))
        ));
        return response;
    }

    // ======================================================================
    //  TOOL 3 — check_drug_coverage   ← THE CORE TOOL
    //  Wraps: GET druglookup/api/v2/drug/formulary/status
    // ======================================================================

    private Object toolCheckDrugCoverage(Map<String, Object> args) throws Exception {

        String drugId      = require(args, "drugId");
        String planCode    = require(args, "planCode");
        String year        = require(args, "year");
        String serviceType = require(args, "serviceType");

        boolean isO65 = SERVICE_TYPE_O65.equalsIgnoreCase(serviceType);

        // ── Resolve pharmacyNpi ──────────────────────────────────────────
        String pharmacyNpi;
        if (isO65) {
            // O65 always uses the default — no pricing for Medicare
            pharmacyNpi = o65DefaultPharmacyNpi;
        } else {
            pharmacyNpi = optional(args, "pharmacyNpi", null);
            if (pharmacyNpi == null || pharmacyNpi.isBlank()) {
                if (u65FallbackPharmacyNpi == null || u65FallbackPharmacyNpi.isBlank()) {
                    throw new IllegalArgumentException(
                            "pharmacyNpi is required for U65 coverage pricing. " +
                            "Call find_pharmacy and pass the selected pharmacyNpi.");
                }
                pharmacyNpi = u65FallbackPharmacyNpi;
                log.debug("toolCheckDrugCoverage: pharmacyNpi not provided, using configured fallback: {}", pharmacyNpi);
            }
        }

        log.debug("check_drug_coverage: drugId={} planCode={} year={} serviceType={} npi={}",
                drugId, planCode, year, serviceType, pharmacyNpi);

        // ── Coverage lookup ──────────────────────────────────────────────
        DrugCoveragesDTO coveragesDTO =
                drugCoveragesRepo.get(drugId, year, List.of(planCode));

        if (coveragesDTO == null
                || coveragesDTO.getPlans() == null
                || coveragesDTO.getPlans().isEmpty()) {
            Map<String, Object> response = new LinkedHashMap<>();
            response.put("found", false);
            response.put("drugId", drugId);
            response.put("planCode", planCode);
            response.put("planYear", year);
            response.put("serviceType", serviceType);
            response.put("coverageDisplay", CoverageDisplayResolver.LABEL_NOT_COVERED);
            response.put("message", "No formulary data found for this drug and plan combination.");
            response.put("coverageSummary", coverageSummary(response));
            response.put("agent", agentEnvelope(
                    "check_drug_coverage",
                    "not_found",
                    "No formulary data was found for this drug and plan combination.",
                    false,
                    Collections.emptyMap(),
                    Collections.emptyList(),
                    List.of(
                            nextToolAction("search_drugs", "Try a different drug selection.", List.of("name", "serviceType")),
                            nextToolAction("get_plans", "Try a different plan selection.", List.of("year", "serviceType"))
                    )
            ));
            return response;
        }

        // ── Pricing enrichment (U65 only) ────────────────────────────────
        DrugCoveragesDTO enriched = coveragesDTO;
        if (!isO65) {
            try {
                enriched = drugPricingRepo.get(year, coveragesDTO, pharmacyNpi);
            } catch (Exception e) {
                log.warn("Pricing lookup failed — returning coverage without pricing. Reason: {}", e.getMessage());
            }
        }

        PlanDTO plan = enriched.getPlans().get(0);

        return buildCoverageResponse(plan, drugId, planCode, year, serviceType, pharmacyNpi);
    }

    // ======================================================================
    //  TOOL 4 — find_pharmacy
    //  Wraps: GET druglookup/api/v2/drug/pharmacy?zipCode=35209&radius=5
    // ======================================================================

    private Object toolFindPharmacy(Map<String, Object> args) throws Exception {
        String zipCode = require(args, "zipCode");
        int radiusMiles = requireInt(args, "radius", 1, 100);
        String radius = String.valueOf(radiusMiles);

        log.debug("find_pharmacy: zipCode={} radius={}", zipCode, radius);

        List<PharmacyDTO> pharmacies = pharmacyService.get(zipCode, radius);

        if (pharmacies == null || pharmacies.isEmpty()) {
            Map<String, Object> response = new LinkedHashMap<>();
            response.put("found", false);
            response.put("zipCode", zipCode);
            response.put("radius", radiusMiles);
            response.put("message", "No pharmacies found near ZIP code " + zipCode
                              + " within " + radius + " miles. Try a larger radius.");
            response.put("pharmacies", Collections.emptyList());
            response.put("agent", agentEnvelope(
                    "find_pharmacy",
                    "not_found",
                    "No pharmacies were found for the selected ZIP code and radius.",
                    false,
                    Collections.emptyMap(),
                    Collections.emptyList(),
                    List.of(askUserAction("Ask for a larger radius or a different ZIP code."))
            ));
            return response;
        }

        List<Map<String, Object>> pharmacyList = pharmacies.stream()
            .map(p -> {
                Map<String, Object> m = new LinkedHashMap<>();
                m.put("pharmacyNpi", p.getPharmacyNpi());
                m.put("name",        p.getPharmacyName());
                m.put("address",     p.getAddress());
                m.put("city",        p.getCity());
                m.put("state",       p.getState());
                m.put("zip",         p.getZipCode());
                m.put("phone",       p.getPhone());
                return m;
            })
            .collect(Collectors.toList());

        boolean selectionRequired = pharmacyList.size() != 1;
        Map<String, Object> contextUpdates = new LinkedHashMap<>();
        contextUpdates.put("zipCode", zipCode);
        contextUpdates.put("radius", radiusMiles);
        if (!selectionRequired) {
            Map<String, Object> onlyPharmacy = pharmacyList.get(0);
            contextUpdates.put("pharmacyNpi", onlyPharmacy.get("pharmacyNpi"));
            contextUpdates.put("pharmacyName", onlyPharmacy.get("name"));
        }

        List<Map<String, Object>> options = pharmacyList.stream()
                .map(p -> option(
                        String.valueOf(p.get("name")) + " - " + p.get("address") + ", " + p.get("city") + ", " + p.get("state"),
                        String.valueOf(p.get("pharmacyNpi")),
                        p
                ))
                .collect(Collectors.toList());

        Map<String, Object> response = new LinkedHashMap<>();
        response.put("found", true);
        response.put("zipCode", zipCode);
        response.put("radius", radiusMiles);
        response.put("totalFound", pharmacyList.size());
        response.put("pharmacies", pharmacyList);
        response.put("responseOptions", options);
        response.put("nextStep", selectionRequired ? "Ask the member to choose a pharmacy option." : "Pharmacy resolved; continue with coverage.");
        response.put("agent", agentEnvelope(
                "find_pharmacy",
                selectionRequired ? "selection_required" : "resolved",
                selectionRequired
                        ? "Multiple pharmacies found. Ask the member to choose one pharmacy."
                        : "Pharmacy resolved to a single pharmacyNpi.",
                selectionRequired,
                contextUpdates,
                options,
                selectionRequired
                        ? List.of(askUserAction("Ask which pharmacy the member wants to use for pricing."))
                        : List.of(nextToolAction("check_drug_coverage", "Use selected pharmacyNpi for U65 coverage pricing.", List.of("drugId", "planCode", "year", "serviceType", "pharmacyNpi")))
        ));
        return response;
    }

    // ======================================================================
    //  COVERAGE RESPONSE BUILDER
    // ======================================================================

    private Map<String, Object> buildCoverageResponse(
            PlanDTO plan,
            String  drugId,
            String  planCode,
            String  year,
            String  serviceType,
            String  pharmacyNpi) {

        Map<String, Object> response = new LinkedHashMap<>();
        boolean isO65 = SERVICE_TYPE_O65.equalsIgnoreCase(serviceType);

        // ── Drug identity ────────────────────────────────────────────────
        if (plan.getDrug() != null) {
            response.put("drugName",        plan.getDrug().getDrugName());
            response.put("drugDescription", plan.getDrug().getDrugDescription());
        }
        response.put("drugId",          drugId);
        response.put("planCode",        planCode);
        response.put("planYear",        year);
        response.put("serviceType",     serviceType);
        if (!isO65) {
            response.put("pharmacyNpi", pharmacyNpi);
        }
        response.put("planDescription", plan.getPlanDescription());

        // ── Coverage details ─────────────────────────────────────────────
        if (plan.getCoverageDetails() == null || plan.getCoverageDetails().isEmpty()) {
            response.put("found",           false);
            response.put("coverageDisplay", CoverageDisplayResolver.LABEL_NOT_COVERED);
            response.put("coverageSummary", coverageSummary(response));
            response.put("agent", agentEnvelope(
                    "check_drug_coverage",
                    "not_found",
                    "No coverage details were found for this drug and plan.",
                    false,
                    coverageContextUpdates(response),
                    Collections.emptyList(),
                    List.of(
                            nextToolAction("search_drugs", "Try a different drug selection.", List.of("name", "serviceType")),
                            nextToolAction("get_plans", "Try a different plan selection.", List.of("year", "serviceType"))
                    )
            ));
            return response;
        }

        DrugFormularystatusDTO details = plan.getCoverageDetails().get(0);

        // Resolve the display label using the coverage table
        String coverageDisplay = CoverageDisplayResolver.resolve(
                details.getTierCode(),
                details.getCovered(),
                details.getOnFormulary(),
                details.getBrandCoveredAsGeneric(),
                details.getGenericCoveredAsBrand(),
                details.getUtilizationManagement() != null
                        && details.getUtilizationManagement().getPriorAuthorization(),
                details.getUtilizationManagement() != null
                        && details.getUtilizationManagement().getStepTherapy(),
                details.getUtilizationManagement() != null
                        && details.getUtilizationManagement().getQuantityLimits()
        );

        response.put("found",           true);
        response.put("covered",         details.getCovered());
        response.put("coverageDisplay", coverageDisplay);
        response.put("formularyCode",   details.getFormularyCode());
        response.put("tierCode",        details.getTierCode());
        response.put("tierDescription", details.getTierDescription());
        response.put("NDC",             details.getNdc());

        // ── Utilization management ───────────────────────────────────────
        if (details.getUtilizationManagement() != null) {
            response.put("utilizationManagement", Map.of(
                "priorAuthorizationRequired", details.getUtilizationManagement().getPriorAuthorization(),
                "stepTherapyRequired",        details.getUtilizationManagement().getStepTherapy(),
                "quantityLimitsApply",        details.getUtilizationManagement().getQuantityLimits(),
                "quantityLimitDetail",        nullSafe(details.getQuantityLimitAmount())
            ));
        }

        // ── Pricing (U65 only — post-deductible totalPatientCost) ────────
        if (!isO65 && details.getPlanPricing() != null) {
            if (details.getPlanPricing().getPostDeductable() != null
                    && Boolean.TRUE.equals(details.getPlanPricing().getPostDeductable().getAvailable())) {

                java.math.BigDecimal patientCost =
                        details.getPlanPricing().getPostDeductable().getTotalPatientCost();

                Map<String, Object> postDeductable = new LinkedHashMap<>();
                postDeductable.put("available",        true);
                postDeductable.put("totalPatientCost", patientCost);
                postDeductable.put("copay",            details.getPlanPricing().getPostDeductable().getCopay());
                postDeductable.put("totalCost",        details.getPlanPricing().getPostDeductable().getTotalCost());

                Map<String, Object> planPricing = new LinkedHashMap<>();
                planPricing.put("postDeductable", postDeductable);

                response.put("planPricing", planPricing);
                response.put("pricingNote",
                        "Pricing shown is an estimate based on your selected pharmacy. " +
                        "Actual cost may vary.");

                log.debug("buildCoverageResponse: planPricing set — totalPatientCost={}", patientCost);
            } else {
                response.put("pricingNote",
                        "Pricing is not available for this drug and plan combination.");
            }
        } else if (isO65) {
            response.put("pricingNote",
                    "Pricing is not available for Medicare (O65) plans. " +
                    "Please contact your plan for cost information.");
        }

        // ── isBrandedDrug flag — read from DrugFormularystatusDTO inside the plan ──
        boolean isBrandedDrug = plan.getCoverageDetails() != null
                && !plan.getCoverageDetails().isEmpty()
                && Boolean.TRUE.equals(plan.getCoverageDetails().get(0).getIsBrandedDrug());
        response.put("isBrandedDrug", isBrandedDrug);

        // ── Generic equivalent (for branded drugs) ───────────────────────
        if (plan.getGenericEquivalentForLMT() != null
                && plan.getGenericEquivalentForLMT().getAvailable()) {
            response.put("genericEquivalent", Map.of(
                "available",       true,
                "drugName",        plan.getGenericEquivalentForLMT().getDrugName(),
                "drugId",          plan.getGenericEquivalentForLMT().getDrugId(),
                "drugDescription", plan.getGenericEquivalentForLMT().getDrugDescription()
            ));
        }

        // ── Brand equivalent (for generic drugs) ─────────────────────────
        if (plan.getBrandCoverageDrugDTO() != null
                && Boolean.TRUE.equals(plan.getBrandCoverageDrugDTO().getAvailable())) {
            response.put("brandEquivalent", Map.of(
                "available",       true,
                "drugName",        plan.getBrandCoverageDrugDTO().getDrugName(),
                "drugId",          plan.getBrandCoverageDrugDTO().getDrugId(),
                "drugDescription", plan.getBrandCoverageDrugDTO().getDrugDescription()
            ));
        }

        response.put("coverageSummary", coverageSummary(response));
        response.put("responseOptions", coverageResponseOptions(response));
        response.put("agent", agentEnvelope(
                "check_drug_coverage",
                "final_answer_ready",
                "Coverage result is ready for response generation.",
                false,
                coverageContextUpdates(response),
                coverageResponseOptions(response),
                coverageNextActions(response)
        ));
        return response;
    }

    // ======================================================================
    //  HELPERS
    // ======================================================================

    private Map<String, Object> agentEnvelope(
            String toolName,
            String status,
            String summary,
            boolean selectionRequired,
            Map<String, Object> contextUpdates,
            List<Map<String, Object>> responseOptions,
            List<Map<String, Object>> nextActions) {

        Map<String, Object> agent = new LinkedHashMap<>();
        agent.put("contractVersion", AGENT_CONTRACT_VERSION);
        agent.put("tool", toolName);
        agent.put("status", status);
        agent.put("summary", summary);
        agent.put("selectionRequired", selectionRequired);
        agent.put("contextUpdates", contextUpdates == null ? Collections.emptyMap() : contextUpdates);
        agent.put("responseOptions", responseOptions == null ? Collections.emptyList() : responseOptions);
        agent.put("nextActions", nextActions == null ? Collections.emptyList() : nextActions);
        return agent;
    }

    private Map<String, Object> nextToolAction(String toolName, String reason, List<String> requiredInputs) {
        Map<String, Object> action = new LinkedHashMap<>();
        action.put("type", "tool_candidate");
        action.put("tool", toolName);
        action.put("reason", reason);
        action.put("requiredInputs", requiredInputs);
        return action;
    }

    private Map<String, Object> askUserAction(String question) {
        Map<String, Object> action = new LinkedHashMap<>();
        action.put("type", "ask_user");
        action.put("question", question);
        return action;
    }

    private Map<String, Object> option(String label, String value, Map<String, Object> metadata) {
        Map<String, Object> option = new LinkedHashMap<>();
        option.put("label", label);
        option.put("value", value);
        option.put("metadata", metadata == null ? Collections.emptyMap() : metadata);
        return option;
    }

    private Map<String, Object> coverageSummary(Map<String, Object> response) {
        Map<String, Object> summary = new LinkedHashMap<>();
        summary.put("drugName", response.get("drugName"));
        summary.put("drugDescription", response.get("drugDescription"));
        summary.put("planDescription", response.get("planDescription"));
        summary.put("covered", response.get("covered"));
        summary.put("coverageDisplay", response.get("coverageDisplay"));
        summary.put("tierDescription", response.get("tierDescription"));
        summary.put("restrictions", restrictionList(asMap(response.get("utilizationManagement"))));

        Map<String, Object> pricing = new LinkedHashMap<>();
        Map<String, Object> planPricing = asMap(response.get("planPricing"));
        Map<String, Object> postDeductable = asMap(planPricing.get("postDeductable"));
        pricing.put("available", Boolean.TRUE.equals(postDeductable.get("available")));
        pricing.put("totalPatientCost", postDeductable.get("totalPatientCost"));
        pricing.put("copay", postDeductable.get("copay"));
        pricing.put("totalCost", postDeductable.get("totalCost"));
        pricing.put("note", response.get("pricingNote"));
        summary.put("pricing", pricing);

        summary.put("genericEquivalent", response.get("genericEquivalent"));
        summary.put("brandEquivalent", response.get("brandEquivalent"));
        return summary;
    }

    private List<String> restrictionList(Map<String, Object> utilizationManagement) {
        List<String> restrictions = new ArrayList<>();
        if (Boolean.TRUE.equals(utilizationManagement.get("priorAuthorizationRequired"))) {
            restrictions.add("Prior authorization required");
        }
        if (Boolean.TRUE.equals(utilizationManagement.get("stepTherapyRequired"))) {
            restrictions.add("Step therapy required");
        }
        if (Boolean.TRUE.equals(utilizationManagement.get("quantityLimitsApply"))) {
            String detail = stringValue(utilizationManagement.get("quantityLimitDetail"));
            restrictions.add(detail.isBlank() ? "Quantity limits apply" : detail);
        }
        return restrictions;
    }

    private List<Map<String, Object>> coverageResponseOptions(Map<String, Object> response) {
        List<Map<String, Object>> options = new ArrayList<>();
        String currentDrugId = stringValue(response.get("drugId"));

        Map<String, Object> generic = asMap(response.get("genericEquivalent"));
        if (Boolean.TRUE.equals(generic.get("available"))
                && generic.get("drugId") != null
                && !currentDrugId.equals(String.valueOf(generic.get("drugId")))) {
            options.add(option(
                    "Check generic equivalent: " + generic.get("drugName"),
                    String.valueOf(generic.get("drugId")),
                    generic
            ));
        }

        Map<String, Object> brand = asMap(response.get("brandEquivalent"));
        if (Boolean.TRUE.equals(brand.get("available"))
                && brand.get("drugId") != null
                && !currentDrugId.equals(String.valueOf(brand.get("drugId")))) {
            options.add(option(
                    "Check brand equivalent: " + brand.get("drugName"),
                    String.valueOf(brand.get("drugId")),
                    brand
            ));
        }
        return options;
    }

    private List<Map<String, Object>> coverageNextActions(Map<String, Object> response) {
        List<Map<String, Object>> actions = new ArrayList<>();
        if (!coverageResponseOptions(response).isEmpty()) {
            actions.add(nextToolAction(
                    "check_drug_coverage",
                    "Optionally check coverage for an equivalent drug using the same plan context.",
                    List.of("drugId", "planCode", "year", "serviceType")
            ));
        }
        actions.add(nextToolAction("get_plans", "Optionally compare this drug on another plan.", List.of("year", "serviceType")));
        actions.add(nextToolAction("search_drugs", "Optionally look up a different drug.", List.of("name", "serviceType")));
        return actions;
    }

    private Map<String, Object> coverageContextUpdates(Map<String, Object> response) {
        Map<String, Object> updates = new LinkedHashMap<>();
        copyIfPresent(response, updates, "serviceType");
        copyIfPresent(response, updates, "drugId");
        copyIfPresent(response, updates, "drugName");
        copyIfPresent(response, updates, "drugDescription");
        copyIfPresent(response, updates, "planCode");
        copyIfPresent(response, updates, "planDescription");
        if (response.get("planYear") != null) {
            updates.put("year", response.get("planYear"));
        }
        copyIfPresent(response, updates, "pharmacyNpi");
        if (response.get("coverageDisplay") != null) {
            updates.put("lastCoverageDisplay", response.get("coverageDisplay"));
        }
        return updates;
    }

    private void copyIfPresent(Map<String, Object> source, Map<String, Object> target, String key) {
        Object value = source.get(key);
        if (value != null && !value.toString().isBlank()) {
            target.put(key, value);
        }
    }

    @SuppressWarnings("unchecked")
    private Map<String, Object> asMap(Object value) {
        return value instanceof Map ? (Map<String, Object>) value : Collections.emptyMap();
    }

    private Map<String, Object> toolDef(String name, String description, Map<String, Object> schema) {
        Map<String, Object> definition = new LinkedHashMap<>();
        definition.put("name", name);
        definition.put("description", description);
        definition.put("inputSchema", schema);
        definition.put("x-agent-contract", Map.of(
                "version", AGENT_CONTRACT_VERSION,
                "resultField", "agent",
                "optionField", "responseOptions",
                "contextUpdateField", "agent.contextUpdates"
        ));
        definition.putAll(toolMetadata(name));
        return definition;
    }

    private Map<String, Object> toolMetadata(String name) {
        Map<String, Object> metadata = new LinkedHashMap<>();

        switch (name) {
            case "start_session" -> {
                metadata.put("outputSchema", Map.of(
                        "type", "object",
                        "properties", Map.of(
                                "serviceType", Map.of("type", "string", "enum", List.of("U65", "O65")),
                                "planType", Map.of("type", "string"),
                                "pricingNote", Map.of("type", "string"),
                                "nextStep", Map.of("type", "string"),
                                "flow", Map.of("type", "array", "items", Map.of("type", "string")),
                                "agent", Map.of("type", "object", "description", "Structured agent contract with status, contextUpdates, responseOptions, and nextActions.")
                        )
                ));
                metadata.put("examples", List.of(
                        Map.of("user", "I have Medicare", "call", Map.of(
                                "tool", "start_session",
                                "args", Map.of("serviceType", "O65")
                        )),
                        Map.of("user", "Under 65 individual plan", "call", Map.of(
                                "tool", "start_session",
                                "args", Map.of("serviceType", "U65")
                        ))
                ));
                metadata.put("x-agent-hints", List.of(
                        "Do not infer serviceType from ambiguous language; ask U65 or O65.",
                        "After this call, continue planning from the returned context and original user request."
                ));
                metadata.put("x-display", Map.of(
                        "responseOptions", List.of(
                                Map.of("label", "Individual / Under-65 (U65)", "value", "U65"),
                                Map.of("label", "Medicare / Over-65 (O65)", "value", "O65")
                        )
                ));
            }
            case "find_pharmacy" -> {
                metadata.put("outputSchema", Map.of(
                        "type", "object",
                        "properties", Map.of(
                                "found", Map.of("type", "boolean"),
                                "zipCode", Map.of("type", "string"),
                                "radius", Map.of("type", "integer"),
                                "totalFound", Map.of("type", "integer"),
                                "responseOptions", Map.of("type", "array", "items", Map.of("type", "object")),
                                "agent", Map.of("type", "object"),
                                "pharmacies", Map.of(
                                        "type", "array",
                                        "items", Map.of("type", "object", "properties", Map.of(
                                                "pharmacyNpi", Map.of("type", "string"),
                                                "name", Map.of("type", "string"),
                                                "address", Map.of("type", "string"),
                                                "city", Map.of("type", "string"),
                                                "state", Map.of("type", "string"),
                                                "zip", Map.of("type", "string"),
                                                "phone", Map.of("type", "string")
                                        ))
                                )
                        )
                ));
                metadata.put("examples", List.of(
                        Map.of("user", "near 35209 within 5 miles", "call", Map.of(
                                "tool", "find_pharmacy",
                                "args", Map.of("zipCode", "35209", "radius", 5)
                        ))
                ));
                metadata.put("x-agent-hints", List.of(
                        "If the user gives only ZIP or only radius, ask for the missing field.",
                        "Never call this tool for O65."
                ));
                metadata.put("x-display", Map.of(
                        "optionSource", "result.pharmacies",
                        "optionLabel", "name + address",
                        "optionValue", "pharmacyNpi"
                ));
            }
            case "search_drugs" -> {
                metadata.put("outputSchema", Map.of(
                        "type", "object",
                        "properties", Map.of(
                                "found", Map.of("type", "boolean"),
                                "query", Map.of("type", "string"),
                                "serviceType", Map.of("type", "string", "enum", List.of("U65", "O65")),
                                "totalFound", Map.of("type", "integer"),
                                "responseOptions", Map.of("type", "array", "items", Map.of("type", "object")),
                                "agent", Map.of("type", "object"),
                                "drugs", Map.of(
                                        "type", "array",
                                        "items", Map.of("type", "object", "properties", Map.of(
                                                "drugId", Map.of("type", "string"),
                                                "drugName", Map.of("type", "string"),
                                                "drugDescription", Map.of("type", "string"),
                                                "doseForm", Map.of("type", "string"),
                                                "isGeneric", Map.of("type", "boolean"),
                                                "groupName", Map.of("type", "string")
                                        ))
                                )
                        )
                ));
                metadata.put("examples", List.of(
                        Map.of("user", "Is Eliquis covered?", "call", Map.of(
                                "tool", "search_drugs",
                                "args", Map.of("name", "Eliquis", "serviceType", "O65")
                        )),
                        Map.of("user", "Ozempic and Wegovy", "call", Map.of(
                                "tool", "search_drugs",
                                "args", Map.of("name", "Ozempic", "serviceType", "U65")
                        ))
                ));
                metadata.put("x-agent-hints", List.of(
                        "For multi-drug requests, call once per drug name.",
                        "If serviceType is unknown, ask for U65 or O65 before searching."
                ));
                metadata.put("x-display", Map.of(
                        "optionSource", "result.drugs",
                        "optionLabel", "drugName + drugDescription",
                        "optionValue", "drugId|drugName"
                ));
            }
            case "get_plans" -> {
                metadata.put("outputSchema", Map.of(
                        "type", "object",
                        "properties", Map.of(
                                "found", Map.of("type", "boolean"),
                                "year", Map.of("type", "string"),
                                "serviceType", Map.of("type", "string", "enum", List.of("U65", "O65")),
                                "totalPlans", Map.of("type", "integer"),
                                "responseOptions", Map.of("type", "array", "items", Map.of("type", "object")),
                                "agent", Map.of("type", "object"),
                                "plans", Map.of(
                                        "type", "array",
                                        "items", Map.of("type", "object", "properties", Map.of(
                                                "planCode", Map.of("type", "string"),
                                                "planDescription", Map.of("type", "string"),
                                                "productCode", Map.of("type", "string"),
                                                "hiosPlanId", Map.of("type", "string"),
                                                "serviceType", Map.of("type", "string"),
                                                "planYear", Map.of("type", "string"),
                                                "onExchange", Map.of("type", "boolean")
                                        ))
                                )
                        )
                ));
                metadata.put("examples", List.of(
                        Map.of("user", "2026 Medicare plans", "call", Map.of(
                                "tool", "get_plans",
                                "args", Map.of("year", "2026", "serviceType", "O65")
                        ))
                ));
                metadata.put("x-agent-hints", List.of(
                        "Use a configured default coverage year when the user does not specify a year."
                ));
                metadata.put("x-display", Map.of(
                        "optionSource", "result.plans",
                        "optionLabel", "planDescription",
                        "optionValue", "planCode|planDescription"
                ));
            }
            case "check_drug_coverage" -> {
                Map<String, Object> coverageProperties = new LinkedHashMap<>();
                coverageProperties.put("found", Map.of("type", "boolean"));
                coverageProperties.put("drugName", Map.of("type", "string"));
                coverageProperties.put("drugDescription", Map.of("type", "string"));
                coverageProperties.put("coverageDisplay", Map.of("type", "string"));
                coverageProperties.put("tierCode", Map.of("type", "string"));
                coverageProperties.put("tierDescription", Map.of("type", "string"));
                coverageProperties.put("utilizationManagement", Map.of("type", "object"));
                coverageProperties.put("planPricing", Map.of("type", "object"));
                coverageProperties.put("pricingNote", Map.of("type", "string"));
                coverageProperties.put("isBrandedDrug", Map.of("type", "boolean"));
                coverageProperties.put("genericEquivalent", Map.of("type", "object"));
                coverageProperties.put("brandEquivalent", Map.of("type", "object"));
                coverageProperties.put("coverageSummary", Map.of("type", "object"));
                coverageProperties.put("responseOptions", Map.of("type", "array", "items", Map.of("type", "object")));
                coverageProperties.put("agent", Map.of("type", "object"));

                metadata.put("outputSchema", Map.of(
                        "type", "object",
                        "properties", coverageProperties
                ));
                metadata.put("examples", List.of(
                        Map.of("user", "Check coverage after drug and plan selection", "call", Map.of(
                                "tool", "check_drug_coverage",
                                "args", Map.of(
                                        "drugId", "57844-0105-01",
                                        "planCode", "EAKTQCCBR",
                                        "year", "2026",
                                        "serviceType", "U65",
                                        "pharmacyNpi", "1596487235"
                                )
                        ))
                ));
                metadata.put("x-agent-hints", List.of(
                        "Never call this with a drug name; use search_drugs first to resolve drugId.",
                        "Never call this with a plan name; use get_plans first to resolve planCode.",
                        "For U65, pass pharmacyNpi from find_pharmacy or an explicitly configured fallback.",
                        "For O65, pricing is unavailable; the tool uses the configured O65 default NPI internally."
                ));
                metadata.put("x-display", Map.of(
                        "coverageFields", List.of(
                                "coverageDisplay",
                                "tierDescription",
                                "utilizationManagement",
                                "planPricing",
                                "pricingNote",
                                "genericEquivalent",
                                "brandEquivalent"
                        )
                ));
            }
            default -> {
                // No additional metadata.
            }
        }
        return metadata;
    }

    private Map<String, Object> successResponse(Object result) {
        try {
            return Map.of(
                "isError", false,
                "content", List.of(Map.of(
                    "type", "text",
                    "text", mapper.writerWithDefaultPrettyPrinter().writeValueAsString(result)
                ))
            );
        } catch (Exception e) {
            return errorResponse("SERIALIZATION_ERROR", e.getMessage());
        }
    }

    private Map<String, Object> errorResponse(String code, String message) {
        Map<String, Object> error = new LinkedHashMap<>();
        error.put("code", code);
        error.put("message", message);
        error.put("recoverable", "INVALID_ARGUMENT".equals(code));
        error.put("agent", agentEnvelope(
                "error",
                "error",
                message,
                false,
                Collections.emptyMap(),
                Collections.emptyList(),
                List.of(askUserAction(message))
        ));
        try {
            return Map.of(
                "isError", true,
                "content", List.of(Map.of(
                    "type", "text",
                    "text", mapper.writerWithDefaultPrettyPrinter().writeValueAsString(error)
                ))
            );
        } catch (Exception e) {
            return Map.of(
                "isError", true,
                "content", List.of(Map.of(
                    "type", "text",
                    "text", "Error [" + code + "]: " + message
                ))
            );
        }
    }

    private Map<String, Object> jsonRpcResult(Object id, Object result) {
        Map<String, Object> response = new LinkedHashMap<>();
        response.put("jsonrpc", "2.0");
        response.put("id", id);
        response.put("result", result);
        return response;
    }

    private Map<String, Object> jsonRpcError(Object id, int code, String message) {
        Map<String, Object> response = new LinkedHashMap<>();
        response.put("jsonrpc", "2.0");
        response.put("id", id);
        response.put("error", Map.of(
                "code", code,
                "message", message == null || message.isBlank() ? "MCP request failed." : message
        ));
        return response;
    }

    private String require(Map<String, Object> args, String key) {
        Object val = args.get(key);
        if (val == null || val.toString().isBlank()) {
            throw new IllegalArgumentException("Required argument '" + key + "' is missing or blank.");
        }
        return val.toString().trim();
    }

    private int requireInt(Map<String, Object> args, String key, int min, int max) {
        String raw = require(args, key);
        try {
            int value = Integer.parseInt(raw);
            if (value < min || value > max) {
                throw new IllegalArgumentException(
                        "Argument '" + key + "' must be between " + min + " and " + max + ".");
            }
            return value;
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException("Argument '" + key + "' must be an integer.");
        }
    }

    private String optional(Map<String, Object> args, String key, String defaultValue) {
        Object val = args.get(key);
        return (val != null && !val.toString().isBlank()) ? val.toString().trim() : defaultValue;
    }

    private String nullSafe(String value) {
        return value != null ? value : "";
    }

    private String stringValue(Object value) {
        return value == null ? "" : value.toString();
    }
}
