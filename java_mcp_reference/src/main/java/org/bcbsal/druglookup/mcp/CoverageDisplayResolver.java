package org.bcbsal.druglookup.mcp;

/**
 * Resolves a human-readable coverage display label from Prime FHIR
 * formulary response fields (tierCode, coverageDescription, onFormulary,
 * covered, brandCoveredAsGeneric, genericCoveredAsBrand).
 *
 * Mirrors the coverage description table agreed upon by the business.
 *
 * Usage:
 *   String label = CoverageDisplayResolver.resolve(formularyStatus);
 */
public class CoverageDisplayResolver {

    // ------------------------------------------------------------------
    // Tier codes as they come from Prime FHIR
    // ------------------------------------------------------------------
    public static final String TIER_1 = "TIER_1";
    public static final String TIER_2 = "TIER_2";
    public static final String TIER_3 = "TIER_3";
    public static final String TIER_4 = "TIER_4";
    public static final String TIER_5 = "TIER_5";
    public static final String NON_FORMULARY = "NON_FORMULARY";

    // ------------------------------------------------------------------
    // Display labels shown in chat / UI
    // ------------------------------------------------------------------
    public static final String LABEL_TIER1_GENERIC          = "Covered – Tier 1 (Low Cost Generic)";
    public static final String LABEL_TIER2_GENERIC          = "Covered – Tier 2 (High Cost Generic)";
    public static final String LABEL_TIER3_PREFERRED_BRAND  = "Covered – Tier 3 (Preferred Brand)";
    public static final String LABEL_TIER4_NON_PREF_BRAND   = "Covered – Tier 4 (Non-Preferred Brand)";
    public static final String LABEL_TIER5_SPECIALTY        = "Covered – Tier 5 (Specialty Drug)";
    public static final String LABEL_COVERED_AS_GENERIC     = "Covered as Generic (Brand dispensed as Generic)";
    public static final String LABEL_COVERED_AS_BRAND       = "Covered as Brand (Generic dispensed as Brand)";
    public static final String LABEL_NOT_COVERED            = "Not Covered";
    public static final String LABEL_NON_FORMULARY          = "Not on Drug List (Non-Formulary)";
    public static final String LABEL_PRIOR_AUTH             = " – Prior Authorization Required";
    public static final String LABEL_STEP_THERAPY           = " – Step Therapy Required";
    public static final String LABEL_QUANTITY_LIMIT         = " – Quantity Limits Apply";

    private CoverageDisplayResolver() { /* utility class */ }

    /**
     * Primary entry point.
     *
     * @param tierCode              e.g. "TIER_1:Low Cost Generic" or "NON_FORMULARY"
     * @param covered               from coverageDetails.covered
     * @param onFormulary           from coverageDetails.onFormulary
     * @param brandCoveredAsGeneric from coverageDetails.brandCoveredAsGeneric
     * @param genericCoveredAsBrand from coverageDetails.genericCoveredAsBrand
     * @param priorAuth             from utilizationManagement.priorAuthorization
     * @param stepTherapy           from utilizationManagement.stepTherapy
     * @param quantityLimits        from utilizationManagement.quantityLimits
     * @return display-ready coverage label
     */
    public static String resolve(
            String  tierCode,
            boolean covered,
            boolean onFormulary,
            boolean brandCoveredAsGeneric,
            boolean genericCoveredAsBrand,
            boolean priorAuth,
            boolean stepTherapy,
            boolean quantityLimits) {

        // ── Not covered at all ──────────────────────────────────────────
        if (!covered) {
            if (tierCode != null && tierCode.startsWith(NON_FORMULARY)) {
                return LABEL_NON_FORMULARY;
            }
            return LABEL_NOT_COVERED;
        }

        // ── Brand / generic substitution overrides ──────────────────────
        if (brandCoveredAsGeneric) {
            return appendUtilization(LABEL_COVERED_AS_GENERIC, priorAuth, stepTherapy, quantityLimits);
        }
        if (genericCoveredAsBrand) {
            return appendUtilization(LABEL_COVERED_AS_BRAND, priorAuth, stepTherapy, quantityLimits);
        }

        // ── Tier-based label ────────────────────────────────────────────
        String baseLabel = resolveTierLabel(tierCode);
        return appendUtilization(baseLabel, priorAuth, stepTherapy, quantityLimits);
    }

    // ------------------------------------------------------------------
    // Tier label resolution
    // ------------------------------------------------------------------

    /**
     * Resolves the base tier label.
     * tierCode from Prime looks like "TIER_4:Non-Preferred Brand"
     * so we only need to check the prefix.
     */
    public static String resolveTierLabel(String tierCode) {
        if (tierCode == null || tierCode.isBlank()) {
            return LABEL_NOT_COVERED;
        }
        if (tierCode.startsWith(TIER_1)) return LABEL_TIER1_GENERIC;
        if (tierCode.startsWith(TIER_2)) return LABEL_TIER2_GENERIC;
        if (tierCode.startsWith(TIER_3)) return LABEL_TIER3_PREFERRED_BRAND;
        if (tierCode.startsWith(TIER_4)) return LABEL_TIER4_NON_PREF_BRAND;
        if (tierCode.startsWith(TIER_5)) return LABEL_TIER5_SPECIALTY;
        if (tierCode.startsWith(NON_FORMULARY)) return LABEL_NON_FORMULARY;
        return LABEL_NOT_COVERED;
    }

    // ------------------------------------------------------------------
    // Utilization management suffixes
    // ------------------------------------------------------------------

    private static String appendUtilization(
            String base,
            boolean priorAuth,
            boolean stepTherapy,
            boolean quantityLimits) {

        StringBuilder sb = new StringBuilder(base);
        if (priorAuth)     sb.append(LABEL_PRIOR_AUTH);
        if (stepTherapy)   sb.append(LABEL_STEP_THERAPY);
        if (quantityLimits) sb.append(LABEL_QUANTITY_LIMIT);
        return sb.toString();
    }
}