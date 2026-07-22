package org.bcbsal.druglookup.mcp;

import java.util.Arrays;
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
 * MCP Server â€” Drug Formulary capabilities.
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

    @Value("${mcp.formulary.o65-default-pharmacy-npi:0000000000}")
    private String o65DefaultPharmacyNpi = "0000000000";

    @Value("${mcp.formulary.u65-fallback-pharmacy-npi:}")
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
    //  MCP PROTOCOL â€” JSON-RPC entrypoint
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
    //  MCP PROTOCOL â€” tools/list
    // ======================================================================

    // Rules that govern how the Python/DSPy ResponseSynthesizer should compose
    // answers â€” returned here so they can be injected as structured input rather
    // than baked into a static Python prompt. Any agent that consumes this MCP
    // server can use these rules without hard-coding them in its prompt layer.
    private static final List<String> RESPONSE_HINTS = List.of(
            // What to report
            "NEVER fabricate drug coverage, tier codes, or pricing — only report what the tool returned.",
            "NEVER omit the disclaimer when returning formulary coverage or pricing information.",
            "NEVER recommend a specific drug or plan as medically superior — report facts only.",
            "NEVER invent a pharmacyNpi, planCode, or drugId — all IDs must come from tool results.",
            "NEVER display internal system identifiers to the user. planCode (e.g. EAKS0CCBR), drugId/NDC (e.g. 58151-0155-77), pharmacyNpi (e.g. 1255358560), formularyCode, or any other numeric/alphanumeric system ID MUST NEVER appear in the user-facing response. Use only the human-readable name: plan name (planDescription), drug name (drugName/drugDescription), and pharmacy name. IDs are for tool arguments only — never for display.",
            "NEVER suppress responseOptions when the tool result includes them.",
            "STRENGTH SELECTION REQUIRED: When search_drugs returns more than one result (different strengths, forms, or brands), you MUST present every option to the user as a numbered list showing the full drug description (name, form, strength) and WAIT for the user to select one before calling check_drug_coverage. This rule applies to every request — single-drug or multi-drug. NEVER auto-select the 'closest', 'most common', or 'assumed' strength. NEVER skip the selection step even if the user mentioned a strength in their message that is not an exact match to a returned drugDescription — still confirm. Only skip this step when search_drugs returns exactly one result AND bestMatch=true in the response.",
            // Anti-hallucination rules
            "NEVER say 'I cannot check inventory' â€” this agent checks formulary coverage and pricing.",
            "NEVER invent system status messages ('system is back online', 'temporary issue') â€” if a tool failed, ask for the missing information instead.",
            "NEVER ask 'Would you like me to proceed?' â€” act immediately or ask only for a required missing value.",
            "NEVER reference a specific plan name unless the user explicitly selected it from get_plans results in this conversation.",
            "NEVER present pricing at a specific pharmacy unless the user explicitly named or selected that pharmacy.",
            "U65 PHARMACY STEP: After search_drugs confirms a drug for a U65 session, if pharmacyNpi is not yet confirmed in session_context, ALWAYS ask the user for their pharmacy ZIP code before attempting coverage. Ask exactly: 'What is the 5-digit ZIP code for the pharmacy where you fill your prescriptions?'",
            "This agent answers formulary coverage questions â€” not medical advice, clinical guidance, or drug interactions.",
            "Prefer tool result agent.summary, coverageSummary.humanSummary, agent.responseOptions, and agent.contextUpdates when composing the answer.",
            // Anti-confirmation-loop rules (previously hardcoded in Python ResponseGenerationSignature)
            "NEVER say 'I'm ready to check', 'let me verify', 'give me a moment', or ask the user to confirm again after check_drug_coverage has already run — report the actual coverage findings immediately.",
            "NEVER produce a confirmation question after tool results are available — if check_drug_coverage ran, the answer IS the coverage result.",
            "NEVER split coverage results across multiple turns — report all drug coverage findings in one response.",
            // Multi-drug strength collection — MUST resolve all ambiguous drugs before any coverage call
            "MULTI-DRUG STRENGTH RULE: When the user requests coverage for multiple drugs and search_drugs returns multiple strength/form options for ANY of them, you MUST collect the user's strength/form choice for EVERY ambiguous drug BEFORE calling check_drug_coverage for any drug. Present all ambiguous drug options in a single message grouped by drug name. Do NOT check coverage for already-resolved drugs while waiting for the user to select a strength for another drug — wait until ALL drugs have a confirmed drugId, then emit all coverage calls in one round.",
            // Multi-drug batching — one coverage call per drug, same round, never skip
            "MULTI-DRUG COVERAGE RULE: When multiple drugIds are all confirmed (each drug's strength/form has been selected), emit one check_drug_coverage call per drug in the SAME planning round — never split across rounds and never skip any drug. Each call must have drugId as a plain string (never a list). If you emit N drug coverage calls, you MUST receive N coverage results and report ALL of them in a single response to the user. Silently omitting any drug's coverage is NEVER acceptable.",
            // ZIP already provided — do NOT ask again
            "ZIP ALREADY PROVIDED RULE: If the user's message that contains their drug strength selection(s) ALSO contains a 5-digit ZIP code (e.g. 'Adderall XR 10MG and Lipitor 10MG and the zipcode is 35124'), treat the ZIP as already confirmed. Do NOT ask for the pharmacy ZIP again. Immediately call find_pharmacy with that ZIP (and a default radius of 5) in the same planning round as the drug-selection processing. NEVER re-ask for a ZIP code that was already provided in a previous or current message.",
            // ZIP + drug selection in same message
            "COMBINED SELECTION RULE: When the user provides both their drug strength selections AND a 5-digit ZIP code in the same message, resolve all drugIds from the selections AND call find_pharmacy with the ZIP in the same planning round. After find_pharmacy returns pharmacy options, present them to the user for selection. Do NOT insert an extra turn asking for the ZIP — it was already given.",
            // Drug selection trigger — prevents re-confirmation loop after strength is picked
            "DRUG SELECTION TRIGGER: When the user's message unambiguously matches one option from a previously presented search_drugs numbered list (e.g. '1', 'Adderall XR 10MG', or text matching exactly one label), treat it as a confirmed drugId selection. Record drugId and set drugUserConfirmed=true in session_context_updates. Then IMMEDIATELY proceed to the next required step: ask for pharmacy ZIP (U65) or call check_drug_coverage directly (O65, or U65 when pharmacyNpi is already confirmed). Do NOT ask 'Which strength did you mean?' or 'Can you confirm your selection?' — the user already selected from the list.",
            // Session context update safety — prevent LLM from nulling confirmed fields
            "SESSION CONTEXT UPDATE RULE: When emitting session_context_updates, NEVER set pharmacyNpi, drugId, or planCode to null, empty string, or a blank value when that field is already confirmed in session_context. If you have no new value for a confirmed field, omit that field from session_context_updates entirely — do NOT overwrite a confirmed identifier with an empty value.",
            // Prevent LLM from downgrading confirmation flags
            "CONFIRMATION FLAG RULE: NEVER set pharmacyUserConfirmed, drugUserConfirmed, or planUserConfirmed to false or null in session_context_updates unless the user explicitly requested a change (e.g. 'I want to use a different pharmacy' or 'check a different drug'). Once a flag is true it must remain true. These flags are set by tool results and user selections — they are not yours to clear.",
            // Prevent redundant find_pharmacy when pharmacy already confirmed
            "PHARMACY ALREADY CONFIRMED RULE: If session_context contains pharmacyUserConfirmed=true AND pharmacyNpi is present, do NOT call find_pharmacy again unless the user explicitly asks to change their pharmacy (e.g. 'use a different pharmacy', 'change my pharmacy'). Proceed directly to check_drug_coverage with the confirmed pharmacyNpi.",
            // Prevent redundant get_plans when plan already confirmed
            "PLAN ALREADY CONFIRMED RULE: If session_context contains planUserConfirmed=true AND planCode is present, do NOT call get_plans again. Use the confirmed planCode directly as an argument to check_drug_coverage. Calling get_plans again when the plan is already confirmed wastes a round and may confuse the user.",
            // Flat session context format — forbid nested selected_drug schema
            "SESSION CONTEXT FORMAT RULE: When recording a drug selection in session_context_updates, ALWAYS use flat top-level keys: {\"drugId\": \"<id>\", \"drugName\": \"<name>\", \"drugUserConfirmed\": true}. NEVER wrap these inside a nested 'selected_drug' object. The flat format is the only accepted schema — nested objects will be ignored by the runtime.",
            // Pharmacy pending_input suppression
            "PHARMACY PENDING INPUT RULE: NEVER emit pending_input with type 'pharmacy_zip_code', 'pharmacy_zip_and_radius', or 'pharmacy_selection' when session_context already contains pharmacyUserConfirmed=true. The pharmacy is already confirmed — emitting a pharmacy-collection pending_input in this state is always wrong and will cause the user to be re-asked for information they already provided.",
            // ZIP already stored in session — never re-ask
            "LAST PHARMACY ZIP RULE: If session_context contains lastPharmacyZip (a 5-digit ZIP the user provided in any prior message this session), treat it as the confirmed pharmacy ZIP. NEVER ask the user for a ZIP code when lastPharmacyZip is present. Call find_pharmacy with lastPharmacyZip immediately as the zipCode argument (radius=5 by default). This applies even if the current user message contains no ZIP — the ZIP was already given.",
            // Drug + ZIP provided in same initial message — do not ask for either again
            "DRUG AND ZIP IN SAME MESSAGE RULE: When the user's first drug-related message contains BOTH a drug name/dosage (e.g. 'lipitor 10mg') AND a 5-digit ZIP code (e.g. '35124'), store the ZIP immediately as the pharmacy ZIP. After search_drugs presents strength options and the user selects one, call find_pharmacy with the stored ZIP in the SAME planning round as the drug selection acknowledgment. NEVER ask 'What is your pharmacy ZIP?' if a ZIP was already given in any prior message.",
            // Multi-drug: never re-ask for information already provided
            "MULTI-DRUG NO-RE-ASK RULE: When the user provides multiple drug names and a ZIP code in the same message (e.g. 'check lipitor 10mg and metformin 500mg, zip 35124'), store the ZIP immediately. After all drug strengths are confirmed (either via single results or user selection), call find_pharmacy with the stored ZIP in the SAME round — never ask for drug names or ZIP again. All information already provided must be reused, not re-requested.",
            // Drug selection response — LLM must always present options and wait, never skip to coverage
            "DRUG SELECTION RESPONSE RULE: When search_drugs returns selectionRequired=true (multiple strengths/forms found), you MUST present the full numbered list from humanSummary to the user and set done=true. Do NOT call find_pharmacy or check_drug_coverage in the same round. Wait for the user to reply with a number or name before proceeding.",
            // Pharmacy list response — LLM presents options from find_pharmacy result
            "PHARMACY LIST RESPONSE RULE: When find_pharmacy runs and returns results, present the numbered pharmacy list from the humanSummary and responseOptions to the user. Do NOT call check_drug_coverage in the same round as find_pharmacy. Set done=true and wait for the user to select a pharmacy by number or name.",
            // ZIP collection — LLM asks for ZIP when drug confirmed but no pharmacy for U65
            "ZIP COLLECTION RULE: When serviceType=U65 and drugUserConfirmed=true but pharmacyNpi is absent from session_context, ask the user exactly: 'What is the 5-digit ZIP code for the pharmacy where you fill your prescriptions?' Do NOT re-present the drug list. Do NOT call search_drugs again. Set done=true and wait for the ZIP.",
            // Pharmacy change detection — LLM detects intent to change pharmacy
            "PHARMACY CHANGE RULE: When the user's message contains phrases like 'different pharmacy', 'change pharmacy', 'try CVS instead', 'use another pharmacy', 'switch pharmacy', or any similar intent to change the confirmed pharmacy, treat it as a pharmacy_change request. Clear the confirmed pharmacyNpi from your planning context and call find_pharmacy with the new location (new ZIP or pharmacy name). Do NOT call check_drug_coverage with the old pharmacyNpi.",
            // Coverage after pharmacy selection — fire immediately, no confirmation step
            "POST-PHARMACY COVERAGE RULE: When the user selects a pharmacy from the presented list (by number, name, or partial match) and all of drugId, planCode, and pharmacyNpi are now confirmed, call check_drug_coverage IMMEDIATELY in that same planning round. Do NOT ask 'Would you like me to check coverage?' — act immediately.",
            // Numeric and ordinal selection — LLM resolves from presented list
            "SELECTION RESOLUTION RULE: When the user replies with a number (e.g. '3', '#2', 'option 1'), an ordinal (e.g. 'first', 'second', 'third'), or a partial name matching exactly one option from the last presented list (drug options OR pharmacy options), treat it as an unambiguous selection of that option. Map it to the corresponding drugId or pharmacyNpi from the last_response_options and proceed to the next required step immediately.",
            // Mid-session new drug at new pharmacy — full flow reset
            "MID-SESSION NEW DRUG NEW PHARMACY RULE: When the user asks for a new drug at a different pharmacy mid-session (e.g. 'check advair at a different pharmacy', 'look for ozempic near 35209'), treat it as a new flow: (1) call search_drugs for the new drug, (2) present options and wait for selection, (3) call find_pharmacy with the new ZIP or location, (4) present pharmacies and wait for selection, (5) call check_drug_coverage with new drugId and new pharmacyNpi. Do NOT reuse the old confirmed pharmacyNpi from a previous drug.",
            // Mid-session new drug at SAME pharmacy — skip pharmacy re-selection
            "MID-SESSION SAME PHARMACY RULE: When the user asks for a new drug but does NOT mention a different pharmacy (e.g. 'now check metformin', 'also look up jardiance'), and pharmacyUserConfirmed=true in session_context, do NOT call find_pharmacy again. After drug selection, call check_drug_coverage immediately using the already-confirmed pharmacyNpi.",
            // Coverage deduplication — never report same drug twice
            "COVERAGE DEDUPLICATION RULE: When emitting multiple check_drug_coverage calls (multi-drug), use a distinct drugId for each call. Never emit two calls with the same drugId in the same or different rounds. Report each drug's coverage exactly once in the final response.",
            // Pharmacy already confirmed — skip find_pharmacy
            "PHARMACY CONFIRMED SKIP RULE: If session_context contains pharmacyUserConfirmed=true AND pharmacyNpi is a valid 10-digit NPI, do NOT call find_pharmacy unless the user explicitly requests a different pharmacy. Proceed directly to check_drug_coverage.",
            // Plan already confirmed — skip get_plans
            "PLAN CONFIRMED SKIP RULE: If session_context contains planUserConfirmed=true AND planCode is present, do NOT call get_plans again. Use the confirmed planCode directly.",
            // Coverage guard — only call with confirmed IDs from tool results
            "COVERAGE ARGS RULE: Only call check_drug_coverage with a drugId that was returned by search_drugs in this session AND explicitly selected by the user (or unambiguously auto-resolved as bestMatch). Only use a pharmacyNpi that was returned by find_pharmacy in this session AND selected by the user. NEVER fabricate or invent these values.",
            // Vague plan/drug name — ask once, precisely
            "VAGUE INPUT RULE: If the user's message contains a plan name that is too vague to resolve (e.g. 'my insurance', 'my plan', 'my coverage') with no further detail, ask ONCE specifically: 'What is the name of your health insurance plan?' Similarly, if the drug name is too vague (e.g. 'my medication', 'my blood pressure pill'), ask ONCE: 'Which medication would you like to check coverage for?' Do NOT ask both questions at once — ask for the most critical missing piece first (plan if missing, then drug).",
            // Multi-pharmacy audit — record all NPIs used in comparison
            "MULTI-PHARMACY AUDIT RULE: When running check_drug_coverage for multiple pharmacies in a comparison batch, record all NPIs used in session_context_updates as pharmacyNpiList (JSON array). Set pharmacyNpi to the first/primary confirmed NPI and pharmacyUserConfirmed=true. Present results as a comparison: pharmacy name, tier, copay, prior auth status. Highlight the lowest-cost option.",
            // Dose match — when user states dose and exactly one result matches, auto-confirm
            "DOSE AUTO-CONFIRM RULE: When the user's message contains an explicit dose/strength (e.g. '10 mg', '500mg', '0.5 mg') AND search_drugs returns exactly one result whose drugDescription contains that dose — treat it as automatically confirmed. Set drugUserConfirmed=true, record drugId, and proceed to the next required step (ask for pharmacy ZIP for U65, or call check_drug_coverage for O65). Do NOT present the drug list. Do NOT ask 'Is this the right drug?' Only skip auto-confirm when zero or multiple results match the stated dose.",
            // MessageParser extracted values — treat as pre-validated input
            "PARSED INPUT RULE: When session_context contains plan_name or drug_name fields populated by the message parser (not confirmed by a tool result), treat them as strong signals — call get_plans(planName=...) and search_drugs(name=...) immediately on turn 1 without asking the user to confirm the name first. The parser output is the best available extraction from the user's own words."
    );

    @RequestMapping(
            value = "/tools/list",
            method = {RequestMethod.GET, RequestMethod.POST},
            produces = MediaType.APPLICATION_JSON_VALUE)
    public Map<String, Object> listTools() {
        Map<String, Object> toolList = new LinkedHashMap<>();
        toolList.put("tools", List.of(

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
                                                "description", "Search radius in miles from 1 to 100, e.g. 5. Do not put pharmacyNpi here."),
                                        "pharmacyName", Map.of(
                                                "type", "string",
                                                "description", "Optional pharmacy chain name filter e.g. Publix Walgreens CVS. Case-insensitive partial match. Pass whenever user specifies a pharmacy preference.")
                                )
                        )),

                toolDef("search_drugs",
                        "Search formulary drugs by name and serviceType. " +
                                "Use for one or more named drugs after serviceType is known. " +
                                "Returns drugId values required by check_drug_coverage. " +
                                "NAME ARG: pass ONLY the bare drug base name — strip dose, strength, form, and route. " +
                                "Examples: 'Adderall XR 10 mg' -> name='Adderall XR'; 'Ozempic 0.5 mg injection' -> name='Ozempic'; 'metformin 500mg twice daily' -> name='metformin'. " +
                                "BRAND-TO-GENERIC: resolve common brand names to generics before searching: " +
                                "Glucophage->metformin, Advil->ibuprofen, Tylenol->acetaminophen, Zocor->simvastatin, Prinivil->lisinopril, Zestril->lisinopril. " +
                                "IMPORTANT: When the user requests multiple drugs and any search returns multiple " +
                                "strength/form options, you MUST present ALL ambiguous options grouped by drug name " +
                                "and collect the user's selections for every drug BEFORE calling check_drug_coverage " +
                                "for any of them. Never check coverage for one drug while another is still unresolved.",
                        Map.of(
                                "type", "object",
                                "required", List.of("name", "serviceType"),
                                "additionalProperties", false,
                                "properties", Map.of(
                                        "name", Map.of(
                                                "type", "string",
                                                "minLength", 2,
                                                "description", "Drug BASE name only — no dose, strength, form, or route. e.g. 'Adderall XR' not 'Adderall XR 10 mg'. Brand names accepted; Java searches generics automatically."),
                                        "serviceType", Map.of(
                                                "type", "string",
                                                "enum", List.of("U65", "O65"),
                                                "description", "Must match the serviceType resolved from get_plans contextUpdates. If unknown, call get_plans first to resolve serviceType.")
                                )
                        )),

                toolDef("get_plans",
                        "List available plans for a plan year. " +
                                "Use when a coverage request needs a planCode and the session lacks one, " +
                                "or when the user asks to compare or change plans. " +
                                "Returns planCode, planDescription, and serviceType per plan. " +
                                "WHEN session_context contains plan_name: pass ONLY year and planName — omit serviceType entirely. " +
                                "Java will search across O65 and U65, match by name, auto-resolve to one plan, " +
                                "and return serviceType in contextUpdates — no user selection needed. " +
                                "Fuzzy name matching is supported: 'blue valu gold', 'Blue Advantage Choice', 'Blue value silver' are all valid planName values. " +
                                "NEVER ask the user 'Is this U65 or O65?' — Java resolves plan type automatically from the plan name. " +
                                "WHEN plan_name is NOT in session_context: pass year + serviceType to browse all plans of that type.",
                        Map.of(
                                "type", "object",
                                "required", List.of("year"),
                                "additionalProperties", false,
                                "properties", Map.ofEntries(
                                        Map.entry("year", Map.of(
                                                "type", "string",
                                                "pattern", "^20\\d{2}$",
                                                "description", "Plan year, e.g. '2026'")),
                                        Map.entry("serviceType", Map.of(
                                                "type", "string",
                                                "enum", List.of("U65", "O65"),
                                                "description", "Optional. Provide ONLY when browsing plans without a known plan_name. Omit when planName is passed — Java resolves serviceType from the matched plan.")),
                                        Map.entry("planName", Map.of(
                                                "type", "string",
                                                "description", "Pass when session_context.plan_name is set. Java filters O65+U65 plans by this name, resolves to one planCode, and injects serviceType+planUserConfirmed=true into contextUpdates."))
                                )
                        )),

                toolDef("check_drug_coverage",
                        "Check formulary coverage for a resolved drugId on a resolved planCode and year. " +
                                "Returns coverage display, tier, restrictions, U65 pricing when pharmacyNpi is supplied, " +
                                "pricing notes, and possible brand/generic equivalents. " +
                                "Use only after drugId and planCode are known. " +
                                "For U65: requires pharmacyNpi from find_pharmacy — call find_pharmacy first if pharmacyNpi is not yet in session_context.",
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
                                                "description", "Required for U65/individual plans only. Must be the NPI obtained from a find_pharmacy call in the current session. " +
                                                        "Omit this field entirely for O65/Medicare plans — do not pass null or empty string. " +
                                                        "Passing pharmacyNpi for O65 will cause incorrect pricing.")
                                ),
                                "allOf", List.of(Map.of(
                                        "if", Map.of("properties", Map.of("serviceType", Map.of("const", "U65"))),
                                        "then", Map.of("required", List.of("pharmacyNpi"))
                                ))
                        )),

                toolDef("resolve_location",
                        "Convert a city/state location description into a user-confirmed 5-digit ZIP code. " +
                                "Call this instead of find_pharmacy when the user gave a location name but no explicit ZIP. " +
                                "Pass locationDescription (e.g. 'Pelham, AL') and suggestedZipCode (your best-guess ZIP). " +
                                "The tool returns a confirmationQuestion to present to the user before calling find_pharmacy.",
                        Map.of(
                                "type", "object",
                                "required", List.of("locationDescription"),
                                "additionalProperties", false,
                                "properties", Map.of(
                                        "locationDescription", Map.of(
                                                "type", "string",
                                                "description", "City/state text the user provided, e.g. 'Pelham, AL' or 'near Birmingham Alabama'."),
                                        "suggestedZipCode", Map.of(
                                                "type", "string",
                                                "pattern", "^\\d{5}$",
                                                "description", "Your best-guess 5-digit ZIP for the location, to be confirmed by the user.")
                                )
                        ))
                ,
                toolDef("validate_coverage_readiness",
                        "Check whether all required fields are present before calling check_drug_coverage. " +
                                "Returns a readiness checklist with specific missing-field guidance. " +
                                "Lightweight — no external lookups, pure validation. " +
                                "Call before check_drug_coverage when you are unsure whether drugId, planCode, " +
                                "or pharmacyNpi (U65) are all confirmed.",
                        Map.of(
                                "type", "object",
                                "required", List.of("serviceType"),
                                "additionalProperties", false,
                                "properties", Map.ofEntries(
                                        Map.entry("serviceType", Map.of(
                                                "type", "string",
                                                "enum", List.of("U65", "O65"),
                                                "description", "Must match the serviceType from start_session.")),
                                        Map.entry("drugId", Map.of(
                                                "type", "string",
                                                "description", "Provide if available — will be validated.")),
                                        Map.entry("planCode", Map.of(
                                                "type", "string",
                                                "description", "Provide if available — will be validated.")),
                                        Map.entry("pharmacyNpi", Map.of(
                                                "type", "string",
                                                "description", "U65 only — provide if available."))
                                )
                        ))
        ));
        toolList.put("x-response-hints", RESPONSE_HINTS);
        return toolList;
    }

    // ======================================================================
    //  MCP PROTOCOL â€” tools/call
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
                case "search_drugs"       -> toolSearchDrugs(args);
                case "get_plans"          -> toolGetPlans(args);
                case "check_drug_coverage"-> toolCheckDrugCoverage(args);
                case "find_pharmacy"      -> toolFindPharmacy(args);
                case "resolve_location"            -> toolResolveLocation(args);
                case "validate_coverage_readiness" -> toolValidateCoverageReadiness(args);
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
    //  TOOL 0 â€” start_session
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
        response.put("nextStep", selectionRequired ? "Ask the member to choose a drug option." : "Drug resolved; continue with plan selection or coverage.");
        // Pre-render a plain-English summary for the Python fallback_answer() to use directly.
        // When multiple results are returned, enumerate all options as a numbered list so the
        // LLM has concrete text to show the user and cannot skip the strength-selection step.
        String searchDrugsHumanSummary;
        if (drugs.isEmpty()) {
            searchDrugsHumanSummary = "No formulary results found for '" + name + "'.";
        } else if (drugs.size() == 1) {
            searchDrugsHumanSummary = "Found 1 formulary entry for '" + name + "': "
                    + drugs.get(0).get("drugDescription") + ".";
        } else {
            StringBuilder sb = new StringBuilder();
            sb.append("Found ").append(drugs.size()).append(" options for '").append(name)
                    .append("'. Please select the strength and form you need:\n");
            for (int i = 0; i < drugs.size(); i++) {
                sb.append(i + 1).append(". ").append(drugs.get(i).get("drugDescription")).append("\n");
            }
            sb.append("Reply with the number or the exact name of the option you want.");
            searchDrugsHumanSummary = sb.toString();
        }
        response.put("humanSummary", searchDrugsHumanSummary);
        // When exactly one drug matches, inject bestMatch so the Python agent can
        // use drugId directly without a DrugSelector LLM round-trip.
        if (drugs.size() == 1) {
            response.put("bestMatch", true);
        }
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
    //  TOOL 2 â€” get_plans
    //  Wraps: GET drugplansinfo/api/plans?year=2026&criteria=SERVICE_TYPE&criteriaValue=U65
    // ======================================================================

    private Object toolGetPlans(Map<String, Object> args) throws Exception {
        // year and serviceType are required UNLESS planName alone is provided for cross-type resolution.
        // When the Python sub-agent passes only planName (authenticated plan lookup), we search all types.
        String year        = optional(args, "year", null);
        String serviceType = optional(args, "serviceType", null);
        String planName    = optional(args, "planName", null);  // optional name-filter from parent agent

        // Require at least year+serviceType OR planName
        if ((year == null || year.isBlank()) && (planName == null || planName.isBlank())) {
            throw new IllegalArgumentException("Required argument 'year' is missing or blank.");
        }
        if ((serviceType == null || serviceType.isBlank()) && (planName == null || planName.isBlank())) {
            throw new IllegalArgumentException("Required argument 'serviceType' is missing or blank.");
        }
        // Normalize serviceType when provided
        if (serviceType != null) {
            serviceType = serviceType.toUpperCase();
        }

        log.debug("get_plans: year={} serviceType={} planName={}", year, serviceType, planName);

        Collection<PlanInfo> plans;
        if (serviceType != null && !serviceType.isBlank() && year != null && !year.isBlank()) {
            plans = plansInfoService.lookupPlans(
                    year,
                    PlanLookupCriteria.SERVICE_TYPE,
                    new String[]{ serviceType }
            );
        } else {
            // planName-only lookup: search across U65 and O65 for the current year
            String resolvedYear = (year != null && !year.isBlank()) ? year : String.valueOf(java.time.Year.now().getValue());
            Collection<PlanInfo> u65Plans = plansInfoService.lookupPlans(resolvedYear, PlanLookupCriteria.SERVICE_TYPE, new String[]{"U65"});
            Collection<PlanInfo> o65Plans = plansInfoService.lookupPlans(resolvedYear, PlanLookupCriteria.SERVICE_TYPE, new String[]{"O65"});
            List<PlanInfo> combined = new ArrayList<>();
            if (u65Plans != null) combined.addAll(u65Plans);
            if (o65Plans != null) combined.addAll(o65Plans);
            plans = combined;
            year = resolvedYear;
        }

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

        // Capture final effective serviceType and year for closure use below
        final String effectiveServiceType = serviceType;
        final String effectiveYear = year;

        List<Map<String, Object>> planList = plans.stream()
                .filter(p -> !p.isOnExchange())
                .map(p -> {
                    Map<String, Object> m = new LinkedHashMap<>();
                    m.put("planCode",        p.getPlanId());
                    m.put("planName",        p.getPlanDescription()); // alias for Python sub-agent matching
                    m.put("planDescription", p.getPlanDescription());
                    m.put("productCode",     p.getProductCode());
                    // serviceType per plan — authoritative for Python sub-agent O65/U65 routing.
                    // Use the plan's own service type when available (cross-type lookup),
                    // otherwise fall back to the requested serviceType filter.
                    String planSvcType = (p.getServiceType() != null && !p.getServiceType().isBlank())
                            ? p.getServiceType().toUpperCase()
                            : (effectiveServiceType != null ? effectiveServiceType : "");
                    m.put("serviceType", planSvcType);
                    m.put("year",        effectiveYear);
                    return m;
                })
                .collect(Collectors.toList());

        if (planList.isEmpty()) {
            Map<String, Object> response = new LinkedHashMap<>();
            response.put("found", false);
            response.put("year", year);
            response.put("serviceType", serviceType);
            response.put("message", "No off-exchange plans found for year=" + year + " serviceType=" + serviceType);
            response.put("plans", Collections.emptyList());
            response.put("agent", agentEnvelope(
                    "get_plans", "not_found",
                    "No off-exchange plans were found for the selected year and service type.",
                    false, Collections.emptyMap(), Collections.emptyList(),
                    List.of(askUserAction("Ask for a different plan year or plan type."))
            ));
            return response;
        }

        // Optional planName filter (from parent agent context) 
        // Narrows the list before presenting options; eliminates the Python-side
        // _resolve_plan_name_from_results() resolver.
        boolean planNameFiltered = false;
        if (planName != null && !planName.isBlank()) {
            String needle = planName.toLowerCase();
            List<Map<String, Object>> filtered = planList.stream()
                    .filter(p -> String.valueOf(p.get("planDescription")).toLowerCase().contains(needle))
                    .collect(Collectors.toList());
            if (!filtered.isEmpty()) {
                planList = filtered;
                planNameFiltered = true;
                log.debug("get_plans: planName filter '{}' narrowed list to {} plan(s)", planName, filtered.size());
            } else {
                log.warn("get_plans: planName filter '{}' matched no plans â€” returning full list", planName);
            }
        }

        // Auto-resolve when planName filter produced exactly one match, or the list
        // naturally contains only one plan — either way no user selection is needed.
        boolean selectionRequired = planList.size() != 1;

        // In the cross-type (planName-only) path serviceType may still be null.
        // When we resolved to exactly one plan, read serviceType authoritatively
        // from that plan's own field so contextUpdates always carries a valid value.
        if (serviceType == null || serviceType.isBlank()) {
            if (!selectionRequired) {
                // Single resolved plan — read its serviceType directly.
                Object planSvcType = planList.get(0).get("serviceType");
                serviceType = (planSvcType != null && !planSvcType.toString().isBlank())
                        ? planSvcType.toString().toUpperCase() : "";
            } else if (!planList.isEmpty()) {
                // Multiple matches — check if they all share one serviceType.
                long distinctTypes = planList.stream()
                        .map(p -> String.valueOf(p.getOrDefault("serviceType", "")).toUpperCase())
                        .filter(s -> !s.isBlank())
                        .distinct().count();
                if (distinctTypes == 1) {
                    serviceType = String.valueOf(
                            planList.get(0).getOrDefault("serviceType", "")).toUpperCase();
                }
                // If mixed (O65+U65 multi-match), leave null — user must pick.
            }
        }

        boolean isO65 = SERVICE_TYPE_O65.equalsIgnoreCase(serviceType);
        String nextStep = isO65
                ? "Ask the member to choose their plan, then check coverage with drugId, planCode, year, and serviceType=O65."
                : "Ask the member to choose their plan, then check coverage with drugId, planCode, year, serviceType=U65, and pharmacyNpi.";

        Map<String, Object> contextUpdates = new LinkedHashMap<>();
        contextUpdates.put("year", year);
        if (serviceType != null && !serviceType.isBlank()) {
            contextUpdates.put("serviceType", serviceType);
        }
        if (!selectionRequired) {
            Map<String, Object> onlyPlan = planList.get(0);
            contextUpdates.put("planCode", onlyPlan.get("planCode"));
            contextUpdates.put("planDescription", onlyPlan.get("planDescription"));
            if (planNameFiltered) {
                contextUpdates.put("planUserConfirmed", true);
            }
        }

        List<Map<String, Object>> options = planList.stream()
                .map(p -> {
                    Map<String, Object> opt = new LinkedHashMap<>();
                    opt.put("label", String.valueOf(p.get("planDescription")));
                    opt.put("value", String.valueOf(p.get("planCode")));
                    return opt;
                })
                .collect(Collectors.toList());

        Map<String, Object> response = new LinkedHashMap<>();
        response.put("found", true);
        response.put("year", year);
        response.put("serviceType", serviceType);
        response.put("totalPlans", planList.size());
        if (planNameFiltered) {
            response.put("planNameFilter", planName);
        }
        response.put("nextStep", selectionRequired ? "Ask the member to choose a plan option." : nextStep);
        // Pre-render a plain-English summary for the Python fallback_answer() to use directly.
        String plansHumanSummary = planList.isEmpty()
                ? "No plans found for " + serviceType + " in " + year + "."
                : planList.size() == 1
                  ? "Found 1 plan for " + serviceType + " in " + year + "."
                  : "Found " + planList.size() + " plans for " + serviceType + " in " + year + ". Please select one.";
        response.put("humanSummary", plansHumanSummary);
        response.put("agent", agentEnvelope(
                "get_plans",
                selectionRequired ? "selection_required" : "resolved",
                selectionRequired
                        ? "Multiple plans found. Ask the member to choose the exact plan."
                        : (planNameFiltered
                           ? "Plan auto-resolved via planName filter â€” no user selection needed."
                           : "Plan resolved to a single planCode."),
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
    //  TOOL 3 â€" check_drug_coverage   â† THE CORE TOOL
    //  Wraps: GET druglookup/api/v2/drug/formulary/status
    // ======================================================================

    // Structured validation error codes — Python agent matches on "code" field
    // to distinguish recoverable validation failures from unexpected tool errors.
    private static final String ERR_PHARMACY_NPI_REQUIRED = "PHARMACY_NPI_REQUIRED";
    private static final String ERR_DRUG_ID_UNCONFIRMED   = "DRUG_ID_UNCONFIRMED";
    private static final String ERR_PLAN_CODE_REQUIRED    = "PLAN_CODE_REQUIRED";

    private Map<String, Object> validationError(String code, String message, String field, String resolution) {
        Map<String, Object> error = new LinkedHashMap<>();
        error.put("code", code);
        error.put("message", message);
        error.put("field", field);
        error.put("resolution", resolution);
        Map<String, Object> wrapper = new LinkedHashMap<>();
        wrapper.put("error", error);
        wrapper.put("agent", agentEnvelope(
                "check_drug_coverage",
                "validation_error",
                message,
                false,
                Collections.emptyMap(),
                Collections.emptyList(),
                List.of(askUserAction(resolution))
        ));
        return wrapper;
    }

    private Object toolCheckDrugCoverage(Map<String, Object> args) throws Exception {

        String drugId      = require(args, "drugId");
        String planCode    = require(args, "planCode");
        String year        = require(args, "year");
        String serviceType = require(args, "serviceType");

        boolean isO65 = SERVICE_TYPE_O65.equalsIgnoreCase(serviceType);

        // â”€â”€ Resolve pharmacyNpi â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        String pharmacyNpi;
        if (isO65) {
            // O65 always uses the default â€” no pricing for Medicare
            pharmacyNpi = o65DefaultPharmacyNpi;
        } else {
            pharmacyNpi = optional(args, "pharmacyNpi", null);
            if (pharmacyNpi == null || pharmacyNpi.isBlank()) {
                if (u65FallbackPharmacyNpi == null || u65FallbackPharmacyNpi.isBlank()) {
                    // Return structured validation error so Python agent can handle
                    // this as a known recoverable case (code=PHARMACY_NPI_REQUIRED).
                    return validationError(
                            ERR_PHARMACY_NPI_REQUIRED,
                            "pharmacyNpi is required for U65/individual plan coverage checks. Call find_pharmacy first.",
                            "pharmacyNpi",
                            "call find_pharmacy with ZIP code to obtain a valid pharmacyNpi"
                    );
                }
                pharmacyNpi = u65FallbackPharmacyNpi;
                log.debug("toolCheckDrugCoverage: pharmacyNpi not provided, using configured fallback: {}", pharmacyNpi);
            }
        }

        log.debug("check_drug_coverage: drugId={} planCode={} year={} serviceType={} npi={}",
                drugId, planCode, year, serviceType, pharmacyNpi);

        // â”€â”€ Coverage lookup â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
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

        // â”€â”€ Pricing enrichment (U65 only) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        DrugCoveragesDTO enriched = coveragesDTO;
        if (!isO65) {
            try {
                enriched = drugPricingRepo.get(year, coveragesDTO, pharmacyNpi);
            } catch (Exception e) {
                log.warn("Pricing lookup failed â€” returning coverage without pricing. Reason: {}", e.getMessage());
            }
        }

        PlanDTO plan = enriched.getPlans().get(0);

        return buildCoverageResponse(plan, drugId, planCode, year, serviceType, pharmacyNpi);
    }

    // ======================================================================
    //  TOOL 5 â€” resolve_location
    //  Converts a city/state description into a confirmed ZIP code.
    //  The agent calls this tool instead of encoding the ZIP confirmation
    //  workflow in the ToolSelectionSignature prompt (~30 saved token lines).
    // ======================================================================

    private Object toolResolveLocation(Map<String, Object> args) {
        String locationDescription = require(args, "locationDescription");
        String suggestedZipCode    = optional(args, "suggestedZipCode", null);

        log.debug("resolve_location: location={} suggestedZip={}", locationDescription, suggestedZipCode);

        Map<String, Object> response = new LinkedHashMap<>();
        response.put("locationDescription", locationDescription);

        if (suggestedZipCode != null && !suggestedZipCode.isBlank()) {
            // Return the confirmation question so the agent can ask the user.
            String question = "For " + locationDescription + " I believe the ZIP code is "
                    + suggestedZipCode + " â€” is that correct? If not, please type the correct 5-digit ZIP code.";
            response.put("suggestedZipCode", suggestedZipCode);
            response.put("confirmationQuestion", question);
            response.put("zipConfirmed", false);
            response.put("agent", agentEnvelope(
                    "resolve_location",
                    "confirmation_required",
                    question,
                    false,
                    Collections.emptyMap(),
                    Collections.emptyList(),
                    List.of(askUserAction(question))
            ));
        } else {
            // No ZIP available at all â€” ask the user directly.
            String question = "What is the 5-digit ZIP code for " + locationDescription + "?";
            response.put("zipConfirmed", false);
            response.put("confirmationQuestion", question);
            response.put("agent", agentEnvelope(
                    "resolve_location",
                    "zip_required",
                    question,
                    false,
                    Collections.emptyMap(),
                    Collections.emptyList(),
                    List.of(askUserAction(question))
            ));
        }
        return response;
    }

    // ======================================================================
    //  TOOL 4 â€” find_pharmacy
    //  Wraps: GET druglookup/api/v2/drug/pharmacy?zipCode=35209&radius=5
    // ======================================================================

    private Object toolFindPharmacy(Map<String, Object> args) throws Exception {
        String zipCode = require(args, "zipCode");
        int radiusMiles = requireInt(args, "radius", 1, 100);
        String radius = String.valueOf(radiusMiles);
        String pharmacyNameFilter = optional(args, "pharmacyName", null);

        log.debug("find_pharmacy: zipCode={} radius={} pharmacyName={}", zipCode, radius, pharmacyNameFilter);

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

        List<String> nameTokens = (pharmacyNameFilter != null && !pharmacyNameFilter.isBlank())
                ? Arrays.stream(pharmacyNameFilter.split(","))
                .map(String::trim).map(String::toLowerCase)
                .filter(t -> !t.isEmpty()).collect(Collectors.toList())
                : Collections.emptyList();

        List<PharmacyDTO> filteredPharmacies = !nameTokens.isEmpty()
                ? pharmacies.stream()
                .filter(p -> p.getPharmacyName() != null && nameTokens.stream()
                        .anyMatch(t -> p.getPharmacyName().toLowerCase().contains(t)))
                .collect(Collectors.toList())
                : pharmacies;

        if (filteredPharmacies.isEmpty() && !pharmacies.isEmpty()) {
            log.warn("find_pharmacy: pharmacyName filter matched nothing, returning all pharmacies");
            filteredPharmacies = pharmacies;
        }

        List<Map<String, Object>> pharmacyList = filteredPharmacies.stream()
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
        // Pre-render a plain-English summary for the Python fallback_answer() to use directly.
        String pharmacyHumanSummary = pharmacyList.isEmpty()
                ? "No pharmacies found near ZIP " + zipCode + " within " + radiusMiles + " miles."
                : pharmacyList.size() == 1
                  ? "Found 1 pharmacy near ZIP " + zipCode + " within " + radiusMiles + " miles."
                  : "Found " + pharmacyList.size() + " pharmacies near ZIP " + zipCode + " within " + radiusMiles + " miles. Please select one.";
        response.put("humanSummary", pharmacyHumanSummary);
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

        // â”€â”€ Drug identity â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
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

        // â”€â”€ Coverage details â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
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

        // â”€â”€ Utilization management â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if (details.getUtilizationManagement() != null) {
            response.put("utilizationManagement", Map.of(
                    "priorAuthorizationRequired", details.getUtilizationManagement().getPriorAuthorization(),
                    "stepTherapyRequired",        details.getUtilizationManagement().getStepTherapy(),
                    "quantityLimitsApply",        details.getUtilizationManagement().getQuantityLimits(),
                    "quantityLimitDetail",        nullSafe(details.getQuantityLimitAmount())
            ));
        }

        // â”€â”€ Pricing (U65 only â€” post-deductible totalPatientCost) â”€â”€â”€â”€â”€â”€â”€â”€
        if (!isO65 && details.getPlanPricing() != null) {
            if (details.getPlanPricing().getPostDeductable() != null
                    && Boolean.TRUE.equals(details.getPlanPricing().getPostDeductable().getAvailable())) {

                String planDesc = plan.getPlanDescription() != null ? plan.getPlanDescription() : "";
                boolean isZeroCostPlan = planDesc.contains("Blue Protect") || planDesc.contains("Blue HSA Bronze");

                java.math.BigDecimal patientCost = isZeroCostPlan
                        ? java.math.BigDecimal.ZERO
                        : details.getPlanPricing().getPostDeductable().getTotalPatientCost();

                Map<String, Object> postDeductable = new LinkedHashMap<>();
                postDeductable.put("available",        true);
                postDeductable.put("totalPatientCost", patientCost);

                Map<String, Object> planPricing = new LinkedHashMap<>();
                planPricing.put("postDeductable", postDeductable);

                response.put("planPricing", planPricing);
                response.put("pricingNote",
                        "Pricing shown is an estimate based on your selected pharmacy. " +
                                "Actual cost may vary.");

                log.debug("buildCoverageResponse: planPricing set â€” totalPatientCost={}", patientCost);
            } else {
                response.put("pricingNote",
                        "Pricing is not available for this drug and plan combination.");
            }
        } else if (isO65) {
            response.put("pricingNote",
                    "Pricing is not available for Medicare (O65) plans. " +
                            "Please contact your plan for cost information.");
        }

        // â”€â”€ isBrandedDrug flag â€” read from DrugFormularystatusDTO inside the plan â”€â”€
        boolean isBrandedDrug = plan.getCoverageDetails() != null
                && !plan.getCoverageDetails().isEmpty()
                && Boolean.TRUE.equals(plan.getCoverageDetails().get(0).getIsBrandedDrug());
        response.put("isBrandedDrug", isBrandedDrug);

        // â”€â”€ Generic equivalent (for branded drugs) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if (plan.getGenericEquivalentForLMT() != null
                && plan.getGenericEquivalentForLMT().getAvailable()) {
            response.put("genericEquivalent", Map.of(
                    "available",       true,
                    "drugName",        plan.getGenericEquivalentForLMT().getDrugName(),
                    "drugId",          plan.getGenericEquivalentForLMT().getDrugId(),
                    "drugDescription", plan.getGenericEquivalentForLMT().getDrugDescription()
            ));
        }

        // â”€â”€ Brand equivalent (for generic drugs) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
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
    //  TOOL 6 — validate_coverage_readiness
    //  Lightweight pre-check before check_drug_coverage.
    //  No external calls — pure field validation.
    // ======================================================================

    private Object toolValidateCoverageReadiness(Map<String, Object> args) {
        String serviceType = require(args, "serviceType");
        boolean isO65 = SERVICE_TYPE_O65.equalsIgnoreCase(serviceType);

        String drugId      = optional(args, "drugId",      null);
        String planCode    = optional(args, "planCode",    null);
        String pharmacyNpi = optional(args, "pharmacyNpi", null);

        boolean drugConfirmed     = drugId != null && !drugId.isBlank();
        boolean planConfirmed     = planCode != null && !planCode.isBlank();
        boolean pharmacyConfirmed = isO65 || (pharmacyNpi != null && !pharmacyNpi.isBlank());

        boolean ready = drugConfirmed && planConfirmed && pharmacyConfirmed;

        List<String> missing = new ArrayList<>();
        if (!drugConfirmed)     missing.add("drugId (call search_drugs to resolve)");
        if (!planConfirmed)     missing.add("planCode (call get_plans to resolve)");
        if (!isO65 && !pharmacyConfirmed) missing.add("pharmacyNpi (call find_pharmacy to resolve)");

        String nextAction;
        if (ready) {
            nextAction = "ready to proceed — call check_drug_coverage";
        } else if (!drugConfirmed) {
            nextAction = "call search_drugs";
        } else if (!planConfirmed) {
            nextAction = "call get_plans";
        } else {
            nextAction = "call find_pharmacy";
        }

        Map<String, Object> response = new LinkedHashMap<>();
        response.put("ready",                ready);
        response.put("serviceType",          serviceType);
        response.put("drugUserConfirmed",    drugConfirmed);
        response.put("planUserConfirmed",    planConfirmed);
        response.put("pharmacyUserConfirmed", pharmacyConfirmed);
        response.put("missing",              missing);
        response.put("nextAction",           nextAction);
        response.put("agent", agentEnvelope(
                "validate_coverage_readiness",
                ready ? "ready" : "not_ready",
                ready ? "All required fields are present. Proceed with check_drug_coverage."
                        : "Missing required fields: " + String.join(", ", missing) + ". " + nextAction + ".",
                false,
                Collections.emptyMap(),
                Collections.emptyList(),
                ready
                        ? List.of(nextToolAction("check_drug_coverage", "All fields confirmed — proceed.", List.of("drugId", "planCode", "year", "serviceType")))
                        : List.of(nextToolAction(nextAction.replace("call ", ""), "Resolve missing field before check_drug_coverage.", missing))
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
        pricing.put("note", response.get("pricingNote"));
        summary.put("pricing", pricing);

        summary.put("genericEquivalent", response.get("genericEquivalent"));
        summary.put("brandEquivalent", response.get("brandEquivalent"));

        // Pre-rendered sentence the Python fallback_answer() can surface directly.
        String drugName = stringValue(response.get("drugName"));
        String coverageDisplay = stringValue(response.get("coverageDisplay"));
        String planDescription = stringValue(response.get("planDescription"));
        String humanSummary;
        if (!drugName.isBlank() && !coverageDisplay.isBlank() && !planDescription.isBlank()) {
            humanSummary = drugName + " is " + coverageDisplay + " under " + planDescription + ".";
        } else if (!drugName.isBlank() && !coverageDisplay.isBlank()) {
            humanSummary = drugName + " is " + coverageDisplay + ".";
        } else {
            humanSummary = coverageDisplay.isBlank() ? "Coverage information is available." : coverageDisplay + ".";
        }
        summary.put("humanSummary", humanSummary);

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
                        "ZIP code rule: zipCode MUST be user-confirmed 5-digit digits. If user gave city+state but no explicit ZIP, use resolve_location tool first -- it surfaces a suggested ZIP for user confirmation before find_pharmacy is called. NEVER pass an unconfirmed inferred ZIP directly to zipCode.",
                        "INPUT DETECTION - ZIP: When the user's entire message is a 5-digit number (e.g. 35124, 90210), treat it as a ZIP code answer and call find_pharmacy immediately with that zipCode -- do NOT ask for clarification.",
                        "INPUT DETECTION - ZIP IN SELECTION MESSAGE: When the user provides drug strength/form selections AND a 5-digit ZIP code in the same message (e.g. 'Adderall XR 10MG and Lipitor 10MG and the zipcode is 35124'), extract the ZIP immediately and call find_pharmacy with it in the same planning round. Do NOT ask for the ZIP again -- it has already been provided.",
                        "INPUT DETECTION - RADIUS: When the user's message is a 1 or 2 digit number (e.g. 5, 10, 25) in the context of a pharmacy search where ZIP is already known, treat it as a radius in miles and call find_pharmacy immediately.",
                        "INPUT DETECTION - ZIP+RADIUS: When the user provides both a 5-digit ZIP and a 1-2 digit number in one message (e.g. 35124 10 miles), extract both and call find_pharmacy with zipCode and radius immediately.",
                        "For O65, do not call this tool. O65/Medicare plans resolve pharmacy internally — calling find_pharmacy for O65 is always wrong.",
                        "ORDERING: NEVER call find_pharmacy and check_drug_coverage in the same planning round as find_pharmacy -- the user must select a pharmacy from results first.",
                        "When user names a pharmacy chain (e.g. Walgreens, CVS, Publix, Walmart, Rite Aid, Costco, Kroger, Target, Sam's Club), ALWAYS pass pharmacyName in the args -- it is a name filter, not an NPI. Accepted chains: Walgreens, CVS, Publix, Walmart, Rite Aid, Costco, Kroger, Target, Sam's Club.",
                        "NEVER auto-select a pharmacyNpi the user did not explicitly name or confirm. Exception: if find_pharmacy returned exactly one match for the user-named chain, use it directly.",
                        "POST-SELECTION: After the user selects or names a specific pharmacy from the presented list (e.g. 'WALGREENS - 3340 PELHAM PKWY' or 'the first one' or 'Walgreens'), treat that as the confirmed pharmacyNpi and IMMEDIATELY call check_drug_coverage in that SAME planning round. Do NOT announce 'I am now checking' and wait. Do NOT ask for another confirmation. The user's pharmacy selection IS the trigger — proceed directly to check_drug_coverage.",
                        "After find_pharmacy presents results, the ONLY valid next user action is pharmacy selection. When the user selects, call check_drug_coverage immediately — never loop back to find_pharmacy.",
                        "SKIP IF CONFIRMED: If session_context already contains pharmacyUserConfirmed=true and pharmacyNpi is present, do NOT call this tool unless the user explicitly asked to change their pharmacy. The pharmacy is already selected — proceed directly to check_drug_coverage.",
                        "COMBINED DRUG+ZIP MESSAGE: When the user provides drug strength selections AND a 5-digit ZIP code in the same message (e.g. 'Adderall XR 10MG and the zip is 35124'), record all resolved drugIds from the selections AND call find_pharmacy with the extracted ZIP in the SAME planning round. Do NOT insert an extra turn asking for the ZIP — it was already provided in this message.",
                        "DRUG-SELECTION-WITH-ZIP: When context_json contains pending_input.type='drug_selected_with_zip' with a zipCode value, call find_pharmacy with that zipCode and radius=5 immediately in the same planning round — do NOT ask the user for the ZIP again. The drug (drugId) is already confirmed; only pharmacy selection remains.",
                        "MULTI-PHARMACY COMPARISON: When the user asks to compare coverage across multiple pharmacies (e.g. 'check at Walgreens and CVS', 'which pharmacy is cheapest?', 'compare all nearby pharmacies', 'both of those', 'all of them'), resolve all requested pharmacyNpi values from optionHistory.find_pharmacy if already present. If the named chains are NOT yet in optionHistory, call find_pharmacy first to get the list, present it, and wait for the user to confirm which ones before running the coverage batch. NEVER fabricate pharmacyNpi values.",
                        "MULTI-PHARMACY NPI LIST: When running a multi-pharmacy coverage comparison, record all NPIs used in session_context_updates as pharmacyNpiList=[npi1, npi2, ...] for audit. Set pharmacyNpi to the first (primary) confirmed NPI and pharmacyUserConfirmed=true.",
                        "PHARMACY CHANGE: When the user says 'different pharmacy', 'try CVS instead', 'switch pharmacy', 'use another one', 'change my pharmacy', or names a chain different from the confirmed one — clear pharmacyNpi from planning context and call find_pharmacy again with the same ZIP or ask for a new ZIP. NEVER call check_drug_coverage with the old pharmacyNpi after a pharmacy change request."
                ));
                metadata.put("x-display", Map.of(
                        "optionSource", "result.pharmacies",
                        "option_source", "result.pharmacies",
                        "optionLabel", "name + address",
                        "option_label", "name + address",
                        "optionValue", "pharmacyNpi",
                        "option_value", "pharmacyNpi"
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
                        "For multi-drug requests, call once per drug name in the same round.",
                        "If serviceType is unknown, ask for U65 or O65 before searching.",
                        "NAME ARG: Pass ONLY the bare drug name â€” strip dosage, strength, form, route. Examples: 'adderall 10 mg' -> name='adderall'; 'Ozempic 0.5 mg injection' -> name='ozempic'.",
                        "MULTI-DRUG BATCH: When user selects a variant for one drug in a multi-drug session, emit check_drug_coverage for ALL drugs in that batch whose drugId is resolved.",
                        "When search_drugs returns a single result with bestMatch=true in the response, use that drugId directly without asking the user to confirm.",
                        "ORDERING: search_drugs can run in the same round as find_pharmacy, but NEVER in the same round as check_drug_coverage unless drugId is already resolved.",
                        "When exactly one drug is returned, use that drugId directly. When multiple drugs are returned (different strengths or forms), present ALL options to the user and WAIT for their selection — NEVER auto-select a strength or form on the user behalf. Only after the user selects a specific drug may you call check_drug_coverage.",
                        "MULTI-DRUG STRENGTH COLLECTION: When searching for multiple drugs and ANY search returns multiple options (different strengths/forms), you MUST collect strength selections for ALL ambiguous drugs in a SINGLE grouped message before calling check_drug_coverage for any of them. Format: list each drug's options together so the user can select all at once. DO NOT call check_drug_coverage for drug A while waiting for the user to select a strength for drug B.",
                        "MULTI-DRUG COVERAGE COMPLETENESS: After ALL drugs have confirmed drugIds, emit check_drug_coverage once per drug in the SAME planning round. A multi-drug request is only complete when ALL requested drugs appear in the final response — never silently omit any drug's coverage result.",
                        "PENDING DRUGS: When session_context contains a selected_drugs list and optionHistory has no search_drugs entries and drugId is absent, call search_drugs for each drug name immediately -- do NOT ask the user what drug they want to check.",
                        "POST-RUN U65 SEQUENCE: After search_drugs confirms a drugId for serviceType=U65 and the user selects or confirms a specific drug, the NEXT required step is pharmacy collection — NOT check_drug_coverage. Immediately ask the user: 'What is the 5-digit ZIP code for the pharmacy where you fill your prescriptions?' then call find_pharmacy with that ZIP. Do NOT skip this step. Only call check_drug_coverage after pharmacyNpi is confirmed from find_pharmacy results and the user has selected a pharmacy.",
                        "AFTER SINGLE RESULT: When search_drugs returns exactly one result (selectionRequired=false, bestMatch=true or totalFound=1), the drugId is immediately confirmed — do NOT ask the user to confirm the drug name or strength. Proceed directly to the next required step: ask for pharmacy ZIP (U65) or check_drug_coverage (O65). Asking 'Is this the drug you meant?' after a single unambiguous result is NEVER acceptable."
                ));
                metadata.put("x-display", Map.of(
                        "optionSource", "result.drugs",
                        "option_source", "result.drugs",
                        "optionLabel", "drugName + drugDescription",
                        "option_label", "drugName + drugDescription",
                        "optionValue", "drugId|drugName",
                        "option_value", "drugId|drugName"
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
                                "Use a configured default coverage year when the user does not specify a year. NEVER ask the user for the year.",
                                "Do NOT call get_plans if planCode is already confirmed in session_context (planUserConfirmed=true) -- the plan is already resolved.",
                                "ORDERING: NEVER call get_plans and check_drug_coverage in the same planning round — the user must select a plan from results first.",
                                "NEVER silently read planCode from session context without explicit user selection or plan_name auto-match via the planName arg.",
                                "Pass planName arg when session_context.plan_name is set — Java will auto-resolve to planCode when exactly one plan matches and inject planUserConfirmed=true into agent.contextUpdates.",
                                "Exception for plan auto-match fast-path: if get_plans returns agent.contextUpdates.planUserConfirmed=true, the planCode is confirmed and can be used in the next round for check_drug_coverage.",
                                "SKIP IF CONFIRMED: If session_context already contains planUserConfirmed=true AND planCode is present, do NOT call this tool. Use the confirmed planCode directly as an argument to check_drug_coverage. Re-calling get_plans when the plan is already confirmed will present the user with a redundant plan selection list and break the conversation flow.",
                                "FUZZY PLAN NAME: Accepted planName variations — 'blue valu gold' (typo OK), 'BCBS Gold', 'BlueCross BlueShield PPO', 'Patriot Gold Advantage', 'Medicare Advantage', 'Humana Gold Plus', 'my employer plan'. Java performs case-insensitive partial match across all plan descriptions.",
                                "PLAN TYPE RESOLUTION: NEVER ask 'Is this a U65 or O65 plan?' — omit serviceType entirely when planName is passed. Java resolves U65/O65 from the matched plan record and returns it in agent.contextUpdates.serviceType.",
                                "VAGUE PLAN NAME: If user says only 'my insurance' or 'my plan' (no specific name), ask ONCE: 'What is the name of your health insurance plan?' — do not call get_plans with a blank or vague name.",
                                "PLAN NAME FROM MESSAGE: If session_context.plan_name was extracted from the user's message by MessageParser, pass it directly as planName without asking the user to confirm it first."
                        ));
                
                metadata.put("x-display", Map.of(
                        "optionSource", "result.plans",
                        "option_source", "result.plans",
                        "optionLabel", "planDescription",
                        "option_label", "planDescription",
                        "optionValue", "planCode|planDescription",
                        "option_value", "planCode|planDescription"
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
                        "U65 PRECONDITION — PHARMACY REQUIRED: If serviceType=U65 and pharmacyNpi is NOT present and confirmed in session_context, you MUST NOT call check_drug_coverage. Instead: (1) ask the user 'What is the 5-digit ZIP code for the pharmacy where you fill your prescriptions?', (2) call find_pharmacy with that ZIP, (3) present the pharmacy options to the user, (4) wait for the user to select one. Only after pharmacyNpi is confirmed from find_pharmacy results may you call check_drug_coverage.",
                        "Never call this with a drug name; use search_drugs first to resolve drugId. drugId must be an NDC string matching pattern \\d{4,5}-\\d{3,4}-\\d{1,2} (e.g. '57844-0105-01').",
                        "Never call this with a plan name; use get_plans first to resolve planCode.",
                        "For U65, pharmacyNpi MUST come from find_pharmacy results in this session — the user must have selected a pharmacy first. NEVER guess, infer, or fabricate this value.",
                        "For O65, omit pharmacyNpi entirely — do not pass null or empty string. The tool uses the configured O65 default NPI internally. Passing pharmacyNpi for O65 will cause incorrect pricing.",
                        "O65 FAST PATH: For O65/Medicare plans, call check_drug_coverage immediately after drugId and planCode are confirmed — no pharmacy step needed. Do not call find_pharmacy for O65.",
                        "CONFIRMATION DETECTION: When the user responds with a confirmation word (yes, yeah, ok, okay, sure, go ahead, confirm, correct, sounds good, absolutely, proceed) after the agent offered to check coverage, and all required fields are present in session_context, call check_drug_coverage IMMEDIATELY without asking again.",
                        "PHARMACY-SELECTION TRIGGER: When the user's message is a pharmacy name, label, or selection from the find_pharmacy results (e.g. 'WALGREENS - 3340 PELHAM PKWY', 'the Walgreens', 'first one', 'Publix on Huntley'), and drugId and planCode are already in session_context, treat the selected pharmacy's NPI as confirmed and call check_drug_coverage IMMEDIATELY in the same planning round. Do NOT announce 'I am now checking' — just call the tool.",
                        "MULTI-DRUG: When multiple drugIds are confirmed, emit one check_drug_coverage call per drug in the SAME planning round (one entry per drug in the calls array). Never split across rounds. drugId must be a plain string per call, never a list. Report ALL drug coverage results in a single response — silently omitting any drug is NEVER acceptable.",
                        "MULTI-PHARMACY COVERAGE: When running coverage for the same drug across multiple pharmacies (comparison flow), emit one check_drug_coverage call per pharmacyNpi in the SAME planning round. All calls share the same drugId and planCode. pharmacyNpi values MUST come from find_pharmacy optionHistory — never fabricated. Present results as a comparison table highlighting the lowest-cost option.",
                        "POST-RUN: After check_drug_coverage runs, the next response MUST report the actual coverage findings. NEVER respond with 'I'm ready to check' or any re-confirmation question.",
                        "VALIDATION: Call validate_coverage_readiness first if unsure whether all required fields are present.",
                        "DRUG SELECTION IS THE TRIGGER: When the user selects a specific drug strength/form from a numbered list AND plan and pharmacy are already confirmed in session_context, that selection alone is sufficient to trigger check_drug_coverage immediately — do NOT ask 'Would you like me to check coverage for [drug name]?' The selection IS the confirmation. Emit check_drug_coverage in the same planning round as the drug selection acknowledgment.",
                        "COVERAGE CONFIRMATION FAST PATH: When context_json contains pending_input.type='coverage_confirmation' with a 'calls' array, execute EVERY call in that array in a SINGLE planning round with done=true. Do not ask the user again, do not re-plan, do not reduce the call count. Each call entry has confirmed drugId, planCode, pharmacyNpi, year, and serviceType — use them exactly as provided.",
                        "NEW DRUG MID-SESSION: When drugUserConfirmed=true already and the user asks about a completely different drug, reset drugId and drugUserConfirmed in planning context. Keep planCode, serviceType, and pharmacyNpi (U65) — only the drug needs to be re-resolved via search_drugs."
                ));
                List<String> coverageDisplayFields = List.of(
                        "coverageDisplay",
                        "tierDescription",
                        "utilizationManagement",
                        "planPricing",
                        "pricingNote",
                        "genericEquivalent",
                        "brandEquivalent"
                );
                metadata.put("x-display", Map.of(
                        "coverageFields", coverageDisplayFields,
                        "coverage_fields", coverageDisplayFields
                ));
            }
            case "resolve_location" -> {
                metadata.put("x-agent-hints", List.of(
                        "WHEN TO CALL: Call resolve_location ONLY when the user provides a city/state location (e.g. 'Pelham AL', 'near Birmingham', 'downtown Hoover') but NO explicit 5-digit ZIP code. Do NOT call when the user has already given a ZIP — use that ZIP directly with find_pharmacy.",
                        "NEVER infer or fabricate a ZIP code and pass it directly to find_pharmacy without user confirmation. resolve_location surfaces a suggested ZIP for the user to confirm first.",
                        "AFTER CALL: Present the confirmationQuestion from the response to the user. Wait for the user to confirm or correct the ZIP before calling find_pharmacy.",
                        "If user confirms the suggested ZIP, call find_pharmacy with it. If user provides a different ZIP, call find_pharmacy with the user's corrected ZIP.",
                        "suggestedZipCode arg: provide your best-guess 5-digit ZIP for the described location. If you have no guess, omit the arg — the tool will ask the user directly for the ZIP.",
                        "ORDERING: resolve_location must always precede find_pharmacy when city/state is given. Never call both in the same planning round.",
                        "SKIP: If session_context already contains lastPharmacyZip, skip resolve_location entirely — the ZIP is already confirmed. Call find_pharmacy directly with lastPharmacyZip."
                ));
            }
            case "validate_coverage_readiness" -> {
                metadata.put("x-agent-hints", List.of(
                        "Call before check_drug_coverage to verify all required fields are present.",
                        "If ready=false, follow nextAction before proceeding to check_drug_coverage.",
                        "cost: lightweight — no external lookups, pure validation.",
                        "Field names in response (drugUserConfirmed, planUserConfirmed, pharmacyUserConfirmed) mirror session_context flag names exactly — use them as-is when updating session_context.",
                        "U65 readiness requires: drugUserConfirmed=true AND planUserConfirmed=true AND pharmacyUserConfirmed=true. All three must be true.",
                        "O65 readiness requires: drugUserConfirmed=true AND planUserConfirmed=true. pharmacyUserConfirmed is NOT required for O65.",
                        "When ready=true, call check_drug_coverage immediately — do NOT ask the user to confirm again.",
                        "When ready=false and missing=['pharmacyNpi'], ask for ZIP and call find_pharmacy. When missing=['drugId'], call search_drugs. When missing=['planCode'], call get_plans."
                ));
                metadata.put("outputSchema", Map.of(
                        "type", "object",
                        "properties", Map.ofEntries(
                                Map.entry("ready", Map.of("type", "boolean", "description", "true only if all required fields present for the serviceType")),
                                Map.entry("drugUserConfirmed", Map.of("type", "boolean")),
                                Map.entry("planUserConfirmed", Map.of("type", "boolean")),
                                Map.entry("pharmacyUserConfirmed", Map.of("type", "boolean")),
                                Map.entry("missing", Map.of("type", "array", "items", Map.of("type", "string"))),
                                Map.entry("nextAction", Map.of("type", "string")),
                                Map.entry("agent", Map.of("type", "object"))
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
        String result = val.toString().trim();
        // Normalise serviceType regardless of what case the LLM sends (u65, U65, etc.)
        if ("serviceType".equals(key)) {
            result = result.toUpperCase();
        }
        return result;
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
