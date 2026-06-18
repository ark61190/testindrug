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
 * MCP Server — Drug Formulary Chatbot
 *
 * Conversation flow enforced via tool descriptions:
 *
 *  ALL USERS:
 *  STEP 1 → start_session         Ask U65 or O65
 *
 *  U65 (Individual) flow:
 *  STEP 2 → find_pharmacy         Search by ZIP + radius → get pharmacyNpi
 *  STEP 3 → search_drugs          Search drug by name
 *  STEP 4 → get_plans             Show U65 plans
 *  STEP 5 → check_drug_coverage   Coverage + pricing (uses pharmacyNpi)
 *
 *  O65 (Medicare) flow:
 *  STEP 2 → search_drugs          Search drug by name
 *  STEP 3 → get_plans             Show O65 plans
 *  STEP 4 → check_drug_coverage   Coverage only (no pricing for Medicare)
 */
@RestController
@RequestMapping("/mcp")
@Log4j2
public class DrugFormularyMCPServer {

    private static final String SERVICE_TYPE_U65 = "U65";
    private static final String SERVICE_TYPE_O65 = "O65";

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
    //  MCP PROTOCOL — tools/list
    // ======================================================================

    @PostMapping(value = "/tools/list", produces = MediaType.APPLICATION_JSON_VALUE)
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
                            "properties", Map.of(
                                "zipCode", Map.of(
                                    "type", "string",
                                    "pattern", "^\\d{5}$",
                                    "description", "Five-digit member ZIP code, e.g. '35209'"),
                                "radius", Map.of(
                                    "type", "integer",
                                    "minimum", 1,
                                    "maximum", 100,
                                    "description", "Search radius in miles, e.g. 5")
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
                            "properties", Map.of(
                                "name", Map.of(
                                    "type", "string",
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
                            "properties", Map.of(
                                "year", Map.of(
                                    "type", "string",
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
                            "properties", Map.of(
                                "drugId", Map.of(
                                    "type", "string",
                                    "description", "NDC drug ID from search_drugs result, e.g. '57844-0105-01'"),
                                "planCode", Map.of(
                                    "type", "string",
                                    "description", "Prime formulary plan code from get_plans, e.g. 'EAKTQCCBR'"),
                                "year", Map.of(
                                    "type", "string",
                                    "description", "Plan year, e.g. '2026'"),
                                "serviceType", Map.of(
                                    "type", "string",
                                    "enum", List.of("U65", "O65"),
                                    "description", "Must match the serviceType chosen in start_session."),
                                "pharmacyNpi", Map.of(
                                    "type", "string",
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

        String toolName = (String) request.get("name");

        @SuppressWarnings("unchecked")
        Map<String, Object> args = request.containsKey("arguments")
                ? (Map<String, Object>) request.get("arguments")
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

        if (isO65) {
            return Map.of(
                "serviceType",   "O65",
                "planType",      "Medicare / Over-65",
                "pricingNote",   "Pricing is not available for Medicare plans.",
                "nextStep",      "STEP 2: Call search_drugs with serviceType=O65 to find the member's drug.",
                "flow", List.of(
                    "STEP 2 → search_drugs (serviceType=O65)",
                    "STEP 3 → get_plans (serviceType=O65, ask member for plan year)",
                    "STEP 4 → check_drug_coverage (drugId, planCode, year, serviceType=O65)"
                )
            );
        } else {
            return Map.of(
                "serviceType",   "U65",
                "planType",      "Individual / Under-65",
                "pricingNote",   "Pricing is available for U65 plans. A pharmacy NPI is required.",
                "nextStep",      "STEP 2: Call find_pharmacy. Ask the member for their ZIP code and preferred search radius in miles.",
                "flow", List.of(
                    "STEP 2 → find_pharmacy (ask member for zipCode and radius)",
                    "STEP 3 → search_drugs (serviceType=U65)",
                    "STEP 4 → get_plans (serviceType=U65, ask member for plan year)",
                    "STEP 5 → check_drug_coverage (drugId, planCode, year, serviceType=U65, pharmacyNpi from find_pharmacy)"
                )
            );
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
            return Map.of(
                "found",   false,
                "message", "No drugs found matching '" + name + "'. Try a different spelling.",
                "drugs",   Collections.emptyList()
            );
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

        return Map.of(
            "found",       true,
            "serviceType", serviceType,
            "totalFound",  drugs.size(),
            "drugs",       drugs,
            "nextStep",    "Ask the member to choose their drug, then call get_plans with serviceType=" + serviceType + "."
        );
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
            return Map.of(
                "found",   false,
                "message", "No plans found for year=" + year + " serviceType=" + serviceType,
                "plans",   Collections.emptyList()
            );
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
                ? "Ask the member to choose their plan, then call check_drug_coverage with drugId, planCode, year, serviceType=O65."
                : "Ask the member to choose their plan, then call check_drug_coverage with drugId, planCode, year, serviceType=U65, and the pharmacyNpi from find_pharmacy.";

        return Map.of(
            "found",       true,
            "year",        year,
            "serviceType", serviceType,
            "totalPlans",  planList.size(),
            "plans",       planList,
            "nextStep",    nextStep
        );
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
            return Map.of(
                "found",           false,
                "drugId",          drugId,
                "planCode",        planCode,
                "coverageDisplay", CoverageDisplayResolver.LABEL_NOT_COVERED,
                "message",         "No formulary data found for this drug and plan combination."
            );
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

        return buildCoverageResponse(plan, drugId, planCode, year, isO65);
    }

    // ======================================================================
    //  TOOL 4 — find_pharmacy
    //  Wraps: GET druglookup/api/v2/drug/pharmacy?zipCode=35209&radius=5
    // ======================================================================

    private Object toolFindPharmacy(Map<String, Object> args) throws Exception {
        String zipCode = require(args, "zipCode");
        String radius  = require(args, "radius");

        log.debug("find_pharmacy: zipCode={} radius={}", zipCode, radius);

        List<PharmacyDTO> pharmacies = pharmacyService.get(zipCode, radius);

        if (pharmacies == null || pharmacies.isEmpty()) {
            return Map.of(
                "found",      false,
                "message",    "No pharmacies found near ZIP code " + zipCode
                              + " within " + radius + " miles. Try a larger radius.",
                "pharmacies", Collections.emptyList()
            );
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

        return Map.of(
            "found",       true,
            "zipCode",     zipCode,
            "radius",      radius,
            "totalFound",  pharmacyList.size(),
            "pharmacies",  pharmacyList,
            "nextStep",    "Show this pharmacy list to the member. " +
                           "Ask them to choose their preferred pharmacy. " +
                           "Save the pharmacyNpi of the chosen pharmacy — " +
                           "it is REQUIRED when calling check_drug_coverage for U65 pricing."
        );
    }

    // ======================================================================
    //  COVERAGE RESPONSE BUILDER
    // ======================================================================

    private Map<String, Object> buildCoverageResponse(
            PlanDTO plan,
            String  drugId,
            String  planCode,
            String  year,
            boolean isO65) {

        Map<String, Object> response = new LinkedHashMap<>();

        // ── Drug identity ────────────────────────────────────────────────
        if (plan.getDrug() != null) {
            response.put("drugName",        plan.getDrug().getDrugName());
            response.put("drugDescription", plan.getDrug().getDrugDescription());
        }
        response.put("drugId",          drugId);
        response.put("planCode",        planCode);
        response.put("planYear",        year);
        response.put("planDescription", plan.getPlanDescription());

        // ── Coverage details ─────────────────────────────────────────────
        if (plan.getCoverageDetails() == null || plan.getCoverageDetails().isEmpty()) {
            response.put("found",           false);
            response.put("coverageDisplay", CoverageDisplayResolver.LABEL_NOT_COVERED);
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

        return response;
    }

    // ======================================================================
    //  HELPERS
    // ======================================================================

    private Map<String, Object> toolDef(String name, String description, Map<String, Object> schema) {
        Map<String, Object> definition = new LinkedHashMap<>();
        definition.put("name", name);
        definition.put("description", description);
        definition.put("inputSchema", schema);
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
                                "flow", Map.of("type", "array", "items", Map.of("type", "string"))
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
                                "radius", Map.of("type", "string"),
                                "totalFound", Map.of("type", "integer"),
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
                                "serviceType", Map.of("type", "string", "enum", List.of("U65", "O65")),
                                "totalFound", Map.of("type", "integer"),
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
        return Map.of(
            "isError", true,
            "content", List.of(Map.of(
                "type", "text",
                "text", "Error [" + code + "]: " + message
            ))
        );
    }

    private String require(Map<String, Object> args, String key) {
        Object val = args.get(key);
        if (val == null || val.toString().isBlank()) {
            throw new IllegalArgumentException("Required argument '" + key + "' is missing or blank.");
        }
        return val.toString().trim();
    }

    private String optional(Map<String, Object> args, String key, String defaultValue) {
        Object val = args.get(key);
        return (val != null && !val.toString().isBlank()) ? val.toString().trim() : defaultValue;
    }

    private String nullSafe(String value) {
        return value != null ? value : "";
    }
}
