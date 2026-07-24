from __future__ import annotations
from typing import Any, Literal
from pydantic import AliasChoices, BaseModel, Field, field_validator

Intent = Literal["coverage", "tier", "pricing", "coverage_and_pricing", "prior_authorization", "step_therapy", "quantity_limit", "restrictions", "explain_term"]
RequestType = Literal["new_request", "modify_existing_request", "extend_existing_request", "correction", "clarification_answer", "related_general_question", "unrelated_request"]

class DrugMention(BaseModel):
    name: str
    strength: str | None = None
    form: str | None = None

class ParsedRequest(BaseModel):
    request_type: RequestType = "new_request"
    intent: Intent = "coverage"
    drugs: list[DrugMention] = Field(default_factory=list)
    pharmacy_names: list[str] = Field(default_factory=list)
    zip_code: str | None = None
    radius: int | None = None
    location_description: str | None = None
    selected_option_numbers: list[int] = Field(default_factory=list)
    remove_drugs: list[str] = Field(default_factory=list)
    asks_for_all_pharmacies: bool = False
    changed_fields: dict[str, Any] = Field(default_factory=dict)
    resolved_references: dict[str, Any] = Field(default_factory=dict)

    @field_validator("zip_code")
    @classmethod
    def valid_zip(cls, v):
        if v is not None and (len(v) != 5 or not v.isdigit()):
            raise ValueError("zip_code must be five digits")
        return v

class ToolOption(BaseModel):
    label: str
    value: str
    metadata: dict[str, Any] = Field(default_factory=dict)

class ResolvedDrug(BaseModel):
    query_name: str
    drug_id: str
    drug_name: str
    description: str
    user_confirmed: bool = True

class ResolvedPharmacy(BaseModel):
    pharmacy_npi: str
    name: str
    address: str = ""
    city: str = ""
    state: str = ""
    zip: str = ""
    user_confirmed: bool = True

class PlanContext(BaseModel):
    plan_code: str
    plan_description: str
    service_type: Literal["U65", "O65"]
    year: str
    user_confirmed: bool = True

class PendingSelection(BaseModel):
    kind: Literal["drug", "pharmacy", "plan", "zip", "location_confirmation"]
    prompt: str
    groups: dict[str, list[ToolOption]] = Field(default_factory=dict)

class QueryRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    user_id: str | None = None
    message: str = Field(validation_alias=AliasChoices("message", "user_message"), min_length=1)
    plan_name: str | None = None
    year: str = "2026"


class QueryResponse(BaseModel):
    status: Literal["completed", "needs_input", "error"]
    answer: str
    request_type: str | None = None
    intent: str | None = None
    service_type: str | None = None
    requires_user_input: bool = False
    error_code: str | None = None
    trace_id: str

    # Internal-only fields used by unit tests and service composition. Pydantic
    # excludes them from FastAPI/FastMCP serialization, so the parent
    # orchestrator never receives Java payloads, IDs, pending selections, or
    # private session state.
    pending_selection: PendingSelection | None = Field(default=None, exclude=True)
    results: list[dict[str, Any]] = Field(default_factory=list, exclude=True)
    session_context: dict[str, Any] = Field(default_factory=dict, exclude=True)
