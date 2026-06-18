package org.bcbsal.druglookup.mcp.chat;

import java.io.Serializable;
import java.time.Year;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public class ConversationState implements Serializable {

    private static final long serialVersionUID = 1L;

    public enum Step {
        START,             // nothing collected yet
        PHARMACY_SEARCH,   // U65 only — waiting for member to choose a pharmacy
        DRUG_SELECTED,     // member picked a drug  → drugId is known
        PLAN_SELECTED,     // member picked a plan  → planCode is known
        COVERAGE_SHOWN,    // final answer displayed
        AWAITING_GENERIC   // member asked about generic equivalent
    }

    // ── State fields ──────────────────────────────────────────────────────
    private Step   currentStep  = Step.START;
    private String serviceType  = "U65";
    private String drugId;
    private String drugName;
    private String planCode;
    private String planDescription;
    private String pharmacyNpi;
    private String lastCoverageDisplay;
    private String lastTierCode;
    private String genericEquivalentDrugId;
    private String genericEquivalentDrugName;
    private String brandEquivalentDrugId;
    private String brandEquivalentDrugName;
    /** true = original searched drug was a brand; false = it was a generic */
    private boolean originalDrugIsBranded;
    /** true after the user has already checked the brand/generic alternative once */
    private boolean alternativeAlreadyChecked;
    private String year         = String.valueOf(Year.now().getValue());

    private final List<Map<String, String>> history = new ArrayList<>();

    // ── Reset ─────────────────────────────────────────────────────────────
    public void reset() {
        currentStep              = Step.START;
        drugId                   = null;
        drugName                 = null;
        planCode                 = null;
        planDescription          = null;
        pharmacyNpi              = null;   // ← ADD THIS
        year                     = String.valueOf(Year.now().getValue());
        serviceType              = "U65";
        lastCoverageDisplay      = null;
        lastTierCode             = null;
        genericEquivalentDrugId   = null;
        genericEquivalentDrugName  = null;
        brandEquivalentDrugId     = null;
        brandEquivalentDrugName    = null;
        originalDrugIsBranded     = false;
        alternativeAlreadyChecked = false;
    }

    // ── History ───────────────────────────────────────────────────────────
    public void addMessage(String role, String content) {
        history.add(java.util.Map.of("role", role, "content", content));
    }

    public List<Map<String, String>> getHistory() { return history; }

    // ── Getters & Setters ─────────────────────────────────────────────────
    public Step   getCurrentStep()   { return currentStep;   }
    public String getServiceType()   { return serviceType;   }
    public String getDrugId()        { return drugId;        }
    public String getDrugName()      { return drugName;      }
    public String getPlanCode()      { return planCode;      }
    public String getPlanDescription(){ return planDescription; }
    public String getPharmacyNpi()              { return pharmacyNpi;               }
    public String getLastCoverageDisplay() { return lastCoverageDisplay; }
    public String getLastTierCode()  { return lastTierCode;  }
    public String getGenericEquivalentDrugId()   { return genericEquivalentDrugId;   }
    public String getGenericEquivalentDrugName() { return genericEquivalentDrugName; }
    public String getBrandEquivalentDrugId()     { return brandEquivalentDrugId;     }
    public String getBrandEquivalentDrugName()   { return brandEquivalentDrugName;   }
    public boolean isOriginalDrugIsBranded()     { return originalDrugIsBranded;     }
    public boolean isAlternativeAlreadyChecked() { return alternativeAlreadyChecked; }
    public String getYear()          { return year;          }

    public void setCurrentStep(Step currentStep)     { this.currentStep   = currentStep;   }
    public void setServiceType(String serviceType)   { this.serviceType   = serviceType;   }
    public void setDrugId(String drugId)             { this.drugId        = drugId;        }
    public void setDrugName(String drugName)         { this.drugName      = drugName;      }
    public void setPlanCode(String planCode)         { this.planCode      = planCode;      }
    public void setPlanDescription(String planDescription) { this.planDescription = planDescription; }
    public void   setPharmacyNpi(String v)      { this.pharmacyNpi = v;             }
    public void setLastCoverageDisplay(String v)     { this.lastCoverageDisplay  = v; }
    public void setLastTierCode(String v)            { this.lastTierCode         = v; }
    public void setGenericEquivalentDrugId(String v)   { this.genericEquivalentDrugId   = v; }
    public void setGenericEquivalentDrugName(String v) { this.genericEquivalentDrugName = v; }
    public void setBrandEquivalentDrugId(String v)   { this.brandEquivalentDrugId   = v; }
    public void setBrandEquivalentDrugName(String v) { this.brandEquivalentDrugName = v; }
    public void setOriginalDrugIsBranded(boolean v)  { this.originalDrugIsBranded   = v; }
    public void setAlternativeAlreadyChecked(boolean v) { this.alternativeAlreadyChecked = v; }
    public void setYear(String year)                 { this.year = year; }
}