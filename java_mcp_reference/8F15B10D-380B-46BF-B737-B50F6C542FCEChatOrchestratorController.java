package org.bcbsal.druglookup.mcp.chat;

import com.fasterxml.jackson.databind.JsonNode;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.*;

import javax.servlet.http.HttpSession;
import java.util.*;

/**
 * Stateful chat endpoint that drives the drug coverage lookup flow.
 *
 * Endpoints:
 *   POST   /druglookup/chat          — send a message, get a reply
 *   GET    /druglookup/chat/history  — full conversation history
 *   DELETE /druglookup/chat/reset    — clear session state
 *
 * Flow:
 *   PLAN_TYPE_SELECTION → DRUG_SEARCH → DRUG_SELECTED
 *   → PLAN_SELECTED → COVERAGE_SHOWN → (follow-up)
 */
@RestController
@RequestMapping("/druglookup/chat")
public class ChatOrchestratorController {

    private static final Logger log         = LogManager.getLogger(ChatOrchestratorController.class);
    private static final String SESSION_KEY = "drugChatState";

    private final MCPToolClient mcpClient;

    public ChatOrchestratorController(MCPToolClient mcpClient) {
        this.mcpClient = mcpClient;
    }

    // ======================================================================
    //  POST /druglookup/chat
    // ======================================================================

    @PostMapping(
        consumes = MediaType.APPLICATION_JSON_VALUE,
        produces = MediaType.APPLICATION_JSON_VALUE
    )
    public Map<String, Object> chat(
            @RequestBody Map<String, String> body,
            HttpSession session) {

        String userMessage = body.getOrDefault("message", "").trim();
        ConversationState state = getOrCreateState(session);

        log.debug("chat: step={} message='{}'", state.getCurrentStep(), userMessage);

        if (isResetIntent(userMessage)) {
            state.reset();
            state.addMessage("user", userMessage);
            String reply = "Sure! Let's start over. Are you looking for **Under-65 (U65/Individual)** or **Over-65 (O65/Medicare)** coverage?";
            state.addMessage("assistant", reply);
            return buildResponse(reply, List.of(
                Map.of("label", "Under-65 / Individual", "value", "U65"),
                Map.of("label", "Over-65 / Medicare",    "value", "O65")
            ), state);
        }

        state.addMessage("user", userMessage);

        return switch (state.getCurrentStep()) {
            case START            -> handleStart(userMessage, state);
            case PHARMACY_SEARCH  -> handlePharmacySelection(userMessage, state);
            case DRUG_SELECTED    -> handlePlanSelection(userMessage, state);
            case PLAN_SELECTED    -> handleCoverageCheck(userMessage, state);
            case COVERAGE_SHOWN,
                 AWAITING_GENERIC -> handleFollowUp(userMessage, state);
        };
    }

    // ======================================================================
    //  GET /druglookup/chat/history
    // ======================================================================

    @GetMapping(value = "/history", produces = MediaType.APPLICATION_JSON_VALUE)
    public Map<String, Object> history(HttpSession session) {
        ConversationState state = getOrCreateState(session);
        return Map.of(
                "history", state.getHistory(),
                "step",    state.getCurrentStep()
        );
    }

    // ======================================================================
    //  DELETE /druglookup/chat/reset
    // ======================================================================

    @DeleteMapping("/reset")
    public Map<String, String> reset(HttpSession session) {
        session.removeAttribute(SESSION_KEY);
        return Map.of("status", "reset");
    }

    // ======================================================================
    //  GET /druglookup/chat/start  — initialize a fresh session
    // ======================================================================

    @GetMapping(
        value    = "/start",
        produces = MediaType.APPLICATION_JSON_VALUE
    )
    public Map<String, Object> start(HttpSession session) {

        // Always start fresh
        session.removeAttribute(SESSION_KEY);
        ConversationState state = getOrCreateState(session);

        String reply = "👋 Welcome! I can help you look up drug coverage.\n\n" +
                       "First, **what type of plan do you have?**";

        state.addMessage("assistant", reply);

        return buildResponse(reply, buildPlanTypeOptions(), state);
    }

    // ======================================================================
    //  STEP 1 — Member picks U65 or O65
    // ======================================================================

    private Map<String, Object> handleStart(String userMessage, ConversationState state) {

        // Detect service type
        String serviceType;
        String upper = userMessage.toUpperCase();
        if (upper.contains("O65") || upper.contains("MEDICARE") || upper.contains("OVER")) {
            serviceType = "O65";
        } else {
            serviceType = "U65"; // default
        }
        state.setServiceType(serviceType);

        // Call start_session to get the flow
        JsonNode data = mcpClient.callTool("start_session", Map.of("serviceType", serviceType));

        if ("U65".equals(serviceType)) {
            // U65 flow: ask for pharmacy first
            state.setCurrentStep(ConversationState.Step.PHARMACY_SEARCH);
            String reply = "Great! You're looking for **Under-65 / Individual** coverage.\n\n" +
                           "To get accurate pricing, I need to find a pharmacy near you. " +
                           "Please enter your **ZIP code** and preferred **search radius** (in miles).\n\n" +
                           "For example: `35209, 5`";
            state.addMessage("assistant", reply);
            return buildResponse(reply, List.of(
                Map.of("label", "ZIP 35209, radius 5 miles",  "value", "35209, 5"),
                Map.of("label", "ZIP 35203, radius 10 miles", "value", "35203, 10")
            ), state);
        } else {
            // O65 flow: go straight to drug search — set step and null drugId
            state.setDrugId(null);
            state.setCurrentStep(ConversationState.Step.DRUG_SELECTED);
            String reply = "Got it! You're looking for **Over-65 / Medicare** coverage.\n\n" +
                           "Please enter the **name of the drug** you'd like to look up.";
            state.addMessage("assistant", reply);
            return buildResponse(reply, Collections.emptyList(), state);
        }
    }

    // ======================================================================
    //  STEP 2 (U65 only) — Member enters ZIP + radius → show pharmacy list
    //                       then member picks a pharmacy
    // ======================================================================

    private Map<String, Object> handlePharmacySelection(String userMessage, ConversationState state) {

        // If pharmacyNpi is already set, the member is choosing from the list
        // Member selected a pharmacy NPI from the options
        if ("PENDING".equals(state.getPharmacyNpi()) || 
            (state.getPharmacyNpi() != null && !state.getPharmacyNpi().equals("PENDING") 
             && userMessage.matches("\\d{10}"))) {
            state.setPharmacyNpi(userMessage.trim());
            state.setDrugId(null); // ensure drug search is triggered next
            state.setCurrentStep(ConversationState.Step.DRUG_SELECTED);

            String reply = "✅ Pharmacy saved! Now, what **drug** would you like to look up?";
            state.addMessage("assistant", reply);
            return buildResponse(reply, Collections.emptyList(), state);
        }

        // Parse "zipCode, radius" or "zipCode radius"
        String zipCode;
        String radius;
        try {
            String cleaned = userMessage.replaceAll("[^0-9,. ]", "").trim();
            String[] parts = cleaned.contains(",") ? cleaned.split(",", 2) : cleaned.split("\\s+", 2);
            zipCode = parts[0].trim();
            radius  = parts.length > 1 ? parts[1].trim() : "5";
            if (zipCode.isEmpty()) throw new IllegalArgumentException("ZIP code missing");
        } catch (Exception e) {
            String reply = "I couldn't parse that. Please enter your ZIP code and radius like this: `35209, 5`";
            state.addMessage("assistant", reply);
            return buildResponse(reply, Collections.emptyList(), state);
        }

        Map<String, Object> args = new HashMap<>();
        args.put("zipCode", zipCode);
        args.put("radius",  radius);

        JsonNode data = mcpClient.callTool("find_pharmacy", args);

        if (data == null || !data.path("found").asBoolean()) {
            String msg = data != null ? data.path("message").asText() :
                         "No pharmacies found near ZIP " + zipCode + " within " + radius + " miles.";
            String reply = msg + "\n\nPlease try a different ZIP code or larger radius.";
            state.addMessage("assistant", reply);
            return buildResponse(reply, Collections.emptyList(), state);
        }

        // Build pharmacy options for the member to choose from
        JsonNode pharmacies = data.path("pharmacies");
        List<Map<String, String>> options = new ArrayList<>();
        StringBuilder sb = new StringBuilder();
        sb.append("Here are pharmacies near **").append(zipCode).append("** within **")
          .append(radius).append(" miles**:\n\n");

        int count = 0;
        for (JsonNode p : pharmacies) {
            if (count >= 8) break; // limit display
            String npi  = p.path("pharmacyNpi").asText();
            String name = p.path("name").asText();
            String addr = p.path("address").asText();
            String city = p.path("city").asText();
            String phone = p.path("phone").asText("");

            sb.append("**").append(count + 1).append(". ").append(name).append("**\n")
              .append("   ").append(addr).append(", ").append(city).append("\n")
              .append("   Phone: ").append(phone).append("\n\n");

            options.add(Map.of(
                "label", (count + 1) + ". " + name + " — " + addr,
                "value", npi
            ));
            count++;
        }
        sb.append("Please **select your preferred pharmacy** from the options below.");

        // Mark that we're now waiting for pharmacy NPI selection
        // Use a sentinel so next message is treated as NPI selection
        state.setPharmacyNpi("PENDING");

        String reply = sb.toString();
        state.addMessage("assistant", reply);
        return buildResponse(reply, options, state);
    }

    // ======================================================================
    //  STEP 3 (U65) / STEP 2 (O65) — Member types a drug name
    // ======================================================================

    private Map<String, Object> handleDrugSearch(String userMessage, ConversationState state) {

        String drugName    = extractDrugName(userMessage);
        String serviceType = state.getServiceType();

        Map<String, Object> args = new HashMap<>();
        args.put("name",        drugName);
        args.put("serviceType", serviceType);

        JsonNode data = mcpClient.callTool("search_drugs", args);

        if (data == null || !data.path("found").asBoolean()) {
            String reply = "I couldn't find any drugs matching **" + drugName + "**. " +
                           "Please check the spelling and try again.";
            state.addMessage("assistant", reply);
            // Stay on DRUG_SELECTED so member can try again
            return buildResponse(reply, Collections.emptyList(), state);
        }

        JsonNode drugs = data.path("drugs");
        List<Map<String, String>> options = new ArrayList<>();
        StringBuilder sb = new StringBuilder();
        sb.append("I found the following drugs matching **").append(drugName).append("**:\n\n");

        int count = 0;
        for (JsonNode d : drugs) {
            if (count >= 10) break;
            String drugId   = d.path("drugId").asText();
            String name     = d.path("drugName").asText();
            String desc     = d.path("drugDescription").asText();
            boolean generic = d.path("isGeneric").asBoolean();

            sb.append("**").append(count + 1).append(". ").append(name).append("**")
              .append(generic ? " *(Generic)*" : "").append("\n")
              .append("   ").append(desc).append("\n\n");

            options.add(Map.of(
                "label", (count + 1) + ". " + name + (generic ? " (Generic)" : "") + " — " + desc,
                "value", drugId + "|" + name
            ));
            count++;
        }
        sb.append("Please **select your drug** from the options below.");

        // ✅ Stay on DRUG_SELECTED — next click (drugId|drugName) will trigger plan fetch
        // Do NOT advance to PLAN_SELECTED here; handlePlanSelection does that after drug is chosen
        // state stays as DRUG_SELECTED so the switch routes back to handlePlanSelection
        // which will detect the "|" and proceed to fetch plans

        String reply = sb.toString();
        state.addMessage("assistant", reply);
        return buildResponse(reply, options, state);
    }

    // ======================================================================
    //  STEP 3 (U65) / STEP 2 (O65) — routed from DRUG_SELECTED step
    //  Member either typed a drug name OR selected a drug from the list
    // ======================================================================

    private Map<String, Object> handlePlanSelection(String userMessage, ConversationState state) {

        // If message contains "|" it is always a drug selection click — handle it first
        if (userMessage.contains("|")) {
            String[] parts = userMessage.split("\\|", 2);
            String selectedDrugId   = parts[0].trim();
            String selectedDrugName = parts[1].trim();

            // Guard: if this looks like a plan selection (already on PLAN_SELECTED step),
            // it should not reach here — but defensively check
            if (state.getCurrentStep() == ConversationState.Step.PLAN_SELECTED) {
                // Re-route to coverage check
                return handleCoverageCheck(userMessage, state);
            }

            state.setDrugId(selectedDrugId);
            state.setDrugName(selectedDrugName);
            // Fall through to plan fetching below
        } else if (state.getDrugId() == null) {
            // No drugId and no "|" — this is a free-text drug name search
            return handleDrugSearch(userMessage, state);
        } else {
            // drugId is set but message has no "|" — treat as a new drug name search
            state.setDrugId(null);
            state.setDrugName(null);
            return handleDrugSearch(userMessage, state);
        }

        // ── Drug is confirmed — fetch available plans ──────────────────────
        String serviceType = state.getServiceType();
        String year        = state.getYear();

        Map<String, Object> args = new HashMap<>();
        args.put("year",        year);
        args.put("serviceType", serviceType);

        JsonNode data = mcpClient.callTool("get_plans", args);

        if (data == null || !data.path("found").asBoolean()) {
            String reply = "I couldn't find any plans for **" + serviceType + "** in **" + year + "**. " +
                           "Please contact Member Services for assistance.";
            state.addMessage("assistant", reply);
            return buildResponse(reply, Collections.emptyList(), state);
        }

        JsonNode plans = data.path("plans");
        List<Map<String, String>> options = new ArrayList<>();
        StringBuilder sb = new StringBuilder();
        sb.append("Here are the available **").append(serviceType).append("** plans for **")
          .append(year).append("**:\n\n");

        int count = 0;
        for (JsonNode p : plans) {
            if (count >= 12) break;
            String planCode = p.path("planCode").asText();
            String planDesc = p.path("planDescription").asText();

            sb.append("**").append(count + 1).append(". ").append(planDesc).append("**\n\n");

            options.add(Map.of(
                "label", (count + 1) + ". " + planDesc,
                "value", planCode + "|" + planDesc
            ));
            count++;
        }
        sb.append("Please **select your plan** from the options below.");

        // Advance to PLAN_SELECTED — next click triggers handleCoverageCheck
        state.setCurrentStep(ConversationState.Step.PLAN_SELECTED);

        String reply = sb.toString();
        state.addMessage("assistant", reply);
        return buildResponse(reply, options, state);
    }

    // ======================================================================
    //  STEP 4 (U65) / STEP 3 (O65) — Member selected a plan; show coverage
    // ======================================================================

    private Map<String, Object> handleCoverageCheck(String userMessage, ConversationState state) {

        // Parse selected plan
        if (userMessage.contains("|")) {
            String[] parts = userMessage.split("\\|", 2);
            state.setPlanCode(parts[0].trim());
            state.setPlanDescription(parts[1].trim());
        } else {
            state.setPlanCode(userMessage.trim());
            state.setPlanDescription(userMessage.trim());
        }

        String serviceType = state.getServiceType();
        if (serviceType == null || serviceType.isBlank()) {
            serviceType = "U65";
        }

        // Resolve pharmacyNpi — use saved one for U65, default for O65
        String pharmacyNpi;
        if ("O65".equalsIgnoreCase(serviceType)) {
            pharmacyNpi = "0000000000";
        } else {
            pharmacyNpi = state.getPharmacyNpi();
            if (pharmacyNpi == null || pharmacyNpi.isBlank() || "PENDING".equals(pharmacyNpi)) {
                pharmacyNpi = "1596487235"; // fallback retail NPI
            }
        }

        Map<String, Object> args = new HashMap<>();
        args.put("drugId",      state.getDrugId());
        args.put("planCode",    state.getPlanCode());
        args.put("year",        state.getYear());
        args.put("serviceType", serviceType);
        args.put("pharmacyNpi", pharmacyNpi);

        JsonNode data = mcpClient.callTool("check_drug_coverage", args);

        if (data == null || !data.path("found").asBoolean()) {
            String reply = "I wasn't able to find coverage information for **"
                    + state.getDrugName() + "** on **" + state.getPlanDescription()
                    + "**.\n\nPlease contact Member Services for assistance.";
            state.addMessage("assistant", reply);
            return buildResponse(reply, buildFollowUpOptions(state), state);
        }

        String reply = buildCoverageReply(data, state);

        state.setLastCoverageDisplay(data.path("coverageDisplay").asText());
        state.setLastTierCode(data.path("tierCode").asText());

        // Read isBrandedDrug from the coverage response body
        boolean isBranded = data.path("isBrandedDrug").asBoolean(false);
        state.setOriginalDrugIsBranded(isBranded);

        // Only save the relevant equivalent based on drug type — prevents a generic drug
        // from incorrectly populating genericEquivalent (which may point back to itself)
        if (isBranded) {
            JsonNode gen = data.path("genericEquivalent");
            if (!gen.isMissingNode() && gen.path("available").asBoolean()) {
                state.setGenericEquivalentDrugId(gen.path("drugId").asText());
                state.setGenericEquivalentDrugName(gen.path("drugName").asText());
            } else {
                state.setGenericEquivalentDrugId(null);
                state.setGenericEquivalentDrugName(null);
            }
            state.setBrandEquivalentDrugId(null);
            state.setBrandEquivalentDrugName(null);
        } else {
            JsonNode brand = data.path("brandEquivalent");
            if (!brand.isMissingNode() && brand.path("available").asBoolean()) {
                state.setBrandEquivalentDrugId(brand.path("drugId").asText());
                state.setBrandEquivalentDrugName(brand.path("drugName").asText());
            } else {
                state.setBrandEquivalentDrugId(null);
                state.setBrandEquivalentDrugName(null);
            }
            state.setGenericEquivalentDrugId(null);
            state.setGenericEquivalentDrugName(null);
        }

        state.setCurrentStep(ConversationState.Step.COVERAGE_SHOWN);
        state.addMessage("assistant", reply);
        return buildResponse(reply, buildFollowUpOptions(state), state);
    }

    // ======================================================================
    //  STEP 5 — Follow-up after coverage is shown
    // ======================================================================

    private Map<String, Object> handleFollowUp(String userMessage,
                                               ConversationState state) {
        String lower = userMessage.toLowerCase();

        // ── Generic equivalent (branded drug searched) ───────────────────
        if ((lower.contains("generic") || lower.contains("check generic"))
                && state.getGenericEquivalentDrugId() != null) {
            state.setCurrentStep(ConversationState.Step.AWAITING_GENERIC);
            return handleGenericCheck(userMessage, state);
        }

        // ── Brand equivalent (generic drug searched) ─────────────────────
        if ((lower.contains("brand") || lower.contains("check brand"))
                && state.getBrandEquivalentDrugId() != null) {
            state.setCurrentStep(ConversationState.Step.AWAITING_GENERIC);
            return handleGenericCheck(userMessage, state);
        }

        // ── Different plan ───────────────────────────────────────────────
        if (lower.contains("different plan") || lower.contains("another plan")
                || lower.contains("other plan")) {
            state.setPlanCode(null);
            state.setPlanDescription(null);
            // Reset alternative state so the new plan result shows generic/brand option fresh
            state.setGenericEquivalentDrugId(null);
            state.setGenericEquivalentDrugName(null);
            state.setBrandEquivalentDrugId(null);
            state.setBrandEquivalentDrugName(null);
            state.setAlternativeAlreadyChecked(false);
            state.setOriginalDrugIsBranded(false);
            state.setCurrentStep(ConversationState.Step.DRUG_SELECTED);
            return handlePlanSelection(
                    state.getDrugId() + "|" + state.getDrugName(), state);
        }

        // ── Different drug ───────────────────────────────────────────────
        if (lower.contains("different drug") || lower.contains("another drug")
                || lower.contains("something else") || lower.contains("other drug")) {
            state.setDrugId(null);
            state.setDrugName(null);
            state.setPlanCode(null);
            state.setPlanDescription(null);
            // Reset all alternative state so fresh drug lookup shows correct options
            state.setGenericEquivalentDrugId(null);
            state.setGenericEquivalentDrugName(null);
            state.setBrandEquivalentDrugId(null);
            state.setBrandEquivalentDrugName(null);
            state.setAlternativeAlreadyChecked(false);
            state.setOriginalDrugIsBranded(false);
            // ✅ Stay on DRUG_SELECTED (not START) — service type is already known
            state.setCurrentStep(ConversationState.Step.DRUG_SELECTED);
            String reply = "Sure! What other **drug** would you like to look up?";
            state.addMessage("assistant", reply);
            return buildResponse(reply, Collections.emptyList(), state);
        }

        // ── Change plan type ─────────────────────────────────────────────
        if (lower.contains("change plan type") || lower.contains("switch to")
                || lower.contains("u65") || lower.contains("o65")) {
            state.reset();
            String reply = "No problem! **What type of plan do you have?**";
            state.addMessage("assistant", reply);
            return buildResponse(reply, buildPlanTypeOptions(), state);
        }

        // ── Default — re-offer options ───────────────────────────────────
        String reply = "Is there anything else I can help you with?";
        state.addMessage("assistant", reply);
        return buildResponse(reply, buildFollowUpOptions(state), state);
    }

    // ======================================================================
    //  STEP 5b — Check generic equivalent on the same plan
    // ======================================================================

    private Map<String, Object> handleGenericCheck(String userMessage,
                                                   ConversationState state) {

        // Pick whichever alternative is available — generic takes priority
        String altDrugId   = state.getGenericEquivalentDrugId() != null
                ? state.getGenericEquivalentDrugId()
                : state.getBrandEquivalentDrugId();
        String altDrugName = state.getGenericEquivalentDrugId() != null
                ? state.getGenericEquivalentDrugName()
                : state.getBrandEquivalentDrugName();

        if (altDrugId == null) {
            // Clear equivalents BEFORE falling back to handleFollowUp
            // to prevent infinite recursion (handleFollowUp → handleGenericCheck → loop)
            state.setGenericEquivalentDrugId(null);
            state.setGenericEquivalentDrugName(null);
            state.setBrandEquivalentDrugId(null);
            state.setBrandEquivalentDrugName(null);
            state.setAlternativeAlreadyChecked(true);
            return handleFollowUp(userMessage, state);
        }

        String originalDrugId   = state.getDrugId();
        String originalDrugName = state.getDrugName();

        state.setDrugId(altDrugId);
        state.setDrugName(altDrugName);
        state.setCurrentStep(ConversationState.Step.PLAN_SELECTED);

        // Mark alternative as checked — no further suggestion after this result
        state.setAlternativeAlreadyChecked(true);
        state.setGenericEquivalentDrugId(null);
        state.setGenericEquivalentDrugName(null);
        state.setBrandEquivalentDrugId(null);
        state.setBrandEquivalentDrugName(null);

        Map<String, Object> result = handleCoverageCheck(
                state.getPlanCode() + "|" + state.getPlanDescription(), state);

        state.setDrugId(originalDrugId);
        state.setDrugName(originalDrugName);

        return result;
    }

    // ======================================================================
    //  REPLY BUILDERS
    // ======================================================================

    private String buildCoverageReply(JsonNode data, ConversationState state) {
        StringBuilder sb = new StringBuilder();

        sb.append("Here's the coverage for **").append(state.getDrugName())
                .append("** on **").append(state.getPlanDescription()).append("**:\n\n");

        sb.append("**Coverage:** ")
                .append(data.path("coverageDisplay").asText("Not available"))
                .append("\n");

        JsonNode um = data.path("utilizationManagement");
        if (!um.isMissingNode()) {
            if (um.path("priorAuthorizationRequired").asBoolean()) {
                sb.append("⚠️ **Prior Authorization Required**\n");
            }
            if (um.path("stepTherapyRequired").asBoolean()) {
                sb.append("⚠️ **Step Therapy Required**\n");
            }
            if (um.path("quantityLimitsApply").asBoolean()) {
                String detail = um.path("quantityLimitDetail").asText("");
                sb.append("📦 **Quantity Limits:** ")
                        .append(detail.isBlank() ? "Yes" : detail)
                        .append("\n");
            }
        }

        // Pricing (U65 only)
        JsonNode pricing = data.path("planPricing");
        if (!pricing.isMissingNode()) {
            sb.append("\n**Estimated Cost (30-day supply):**\n");

            JsonNode post = pricing.path("postDeductable");
            if (!post.isMissingNode() && post.path("available").asBoolean()) {
                double cost = post.path("totalPatientCost").asDouble();
                sb.append("• After deductible: **$")
                        .append(String.format("%.2f", cost))
                        .append("**\n");
            }

            String pricingNote = data.path("pricingNote").asText("");
            if (!pricingNote.isBlank()) {
                sb.append("_").append(pricingNote).append("_\n");
            }
        }

        // Alternative drug tip — only shown on the FIRST result, not after alternative is checked.
        // Use isBrandedDrug to explicitly pick the correct tip — prevents a generic drug from
        // accidentally matching genericEquivalent (which may point back to itself).
        if (!state.isAlternativeAlreadyChecked()) {
            boolean isDrugBranded = data.path("isBrandedDrug").asBoolean(false);
            if (isDrugBranded) {
                JsonNode gen = data.path("genericEquivalent");
                if (!gen.isMissingNode() && gen.path("available").asBoolean()) {
                    sb.append("\n💊 A lower-cost generic may be available: **")
                            .append(gen.path("drugName").asText())
                            .append("**. Would you like me to check its coverage?");
                }
            } else {
                JsonNode brand = data.path("brandEquivalent");
                if (!brand.isMissingNode() && brand.path("available").asBoolean()) {
                    sb.append("\n💊 A brand-name version may be available: **")
                            .append(brand.path("drugName").asText())
                            .append("**. Would you like me to check its coverage?");
                }
            }
        }

        return sb.toString();
    }

    private List<Map<String, String>> buildPlanTypeOptions() {
        return List.of(
                Map.of("label", "Individual / Under-65 (U65)", "value", "U65"),
                Map.of("label", "Medicare / Over-65 (O65)",    "value", "O65")
        );
    }

    private List<Map<String, String>> buildFollowUpOptions(ConversationState state) {
        List<Map<String, String>> options = new ArrayList<>();

        // Only offer the alternative button on the first coverage result.
        // Check equivalent IDs directly — no need for isOriginalDrugIsBranded().
        if (!state.isAlternativeAlreadyChecked()) {
            if (state.getGenericEquivalentDrugId() != null) {
                options.add(Map.of(
                        "label", "Check generic: " + state.getGenericEquivalentDrugName(),
                        "value", "check generic"
                ));
            } else if (state.getBrandEquivalentDrugId() != null) {
                options.add(Map.of(
                        "label", "Check brand: " + state.getBrandEquivalentDrugName(),
                        "value", "check brand"
                ));
            }
        }

        options.add(Map.of("label", "Check a different plan",  "value", "different plan"));
        options.add(Map.of("label", "Look up a different drug", "value", "different drug"));
        options.add(Map.of("label", "Start over",               "value", "start over"));

        return options;
    }

    // ======================================================================
    //  UTILITIES
    // ======================================================================

    private String extractDrugName(String message) {
        return message
                .replaceAll("(?i)\\b(is|check|look up|find|search for|covered|"
                        + "coverage|my|plan|the|drug|medication|medicine|"
                        + "please|can you|i need|i want|what|about|on)\\b", "")
                .replaceAll("[^a-zA-Z0-9\\s\\-]", "")
                .trim();
    }

    private boolean isResetIntent(String message) {
        String lower = message.toLowerCase().trim();
        return lower.equals("start over") || lower.equals("reset")
                || lower.equals("restart") || lower.contains("start over");
    }

    private ConversationState getOrCreateState(HttpSession session) {
        ConversationState state =
                (ConversationState) session.getAttribute(SESSION_KEY);
        if (state == null) {
            state = new ConversationState();
            session.setAttribute(SESSION_KEY, state);
        }
        return state;
    }

    private Map<String, Object> buildResponse(String reply,
                                              List<Map<String, String>> options,
                                              ConversationState state) {
        Map<String, Object> r = new LinkedHashMap<>();
        r.put("reply",   reply);
        r.put("options", options);
        r.put("step",    state.getCurrentStep().name());
        return r;
    }
}