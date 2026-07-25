from __future__ import annotations

import asyncio
import re
import uuid
from typing import Any

from .dspy_modules import (
    ClarificationGenerator,
    ErrorRecoveryAdvisor,
    RequestInterpreter,
    ResponseSynthesizer,
    ToolPlanAdvisor,
)
from .mcp.provenance import ProvenanceRegistry
from .models import (
    PendingSelection,
    PlanContext,
    QueryRequest,
    QueryResponse,
    ResolvedDrug,
    ResolvedPharmacy,
    ToolOption,
)
from .session import InMemorySessionStore


PRICE_INTENTS = {"pricing", "coverage_and_pricing"}
CACHED_DETAIL_INTENTS = {
    "coverage",
    "tier",
    "prior_authorization",
    "step_therapy",
    "quantity_limit",
    "restrictions",
}


class DrugAgentService:
    """Stateful drug-formulary subagent.

    Important routing rules:
    * Coverage-only U65 requests use ``default_u65_pharmacy_npi`` and never call
      ``find_pharmacy``.
    * Price/cost requests are the only requests that collect ZIP/pharmacy.
    * Full coverage details are cached per drug and reused for mid-session
      questions such as tier, PA, step therapy, and quantity limits.
    * Active drug/pharmacy fields are invalidated deterministically while the
      historical per-drug context remains available for reference.
    """

    def __init__(
        self,
        mcp,
        *,
        interpreter=None,
        synthesizer=None,
        planner=None,
        clarification_generator=None,
        error_recovery=None,
        sessions=None,
        default_radius: int = 5,
        default_u65_pharmacy_npi: str = "1234567890",
    ):
        self.mcp = mcp
        self.interpreter = interpreter or RequestInterpreter()
        self.synthesizer = synthesizer or ResponseSynthesizer()
        self.planner = planner or ToolPlanAdvisor()
        self.clarification_generator = clarification_generator or ClarificationGenerator()
        self.error_recovery = error_recovery or ErrorRecoveryAdvisor()
        self.sessions = sessions or InMemorySessionStore()
        self.default_radius = default_radius
        self.default_u65_pharmacy_npi = default_u65_pharmacy_npi

    async def handle(self, request: QueryRequest) -> QueryResponse:
        trace_id = str(uuid.uuid4())
        state = await self.sessions.load(request.session_id)
        state.update(
            {
                "session_id": request.session_id,
                "user_id": request.user_id,
                "trace_id": trace_id,
                "latest_message": request.message,
                "year": request.year,
            }
        )
        state.setdefault("drug_contexts", {})
        state.setdefault("coverage_results", [])
        state.setdefault("pricing_results", [])

        if request.plan_name:
            previous_plan_name = state.get("plan_name")
            if previous_plan_name and previous_plan_name.lower() != request.plan_name.lower():
                self._invalidate_for_plan_change(state)
            state["plan_name"] = request.plan_name
            if (state.get("pending_selection") or {}).get("kind") == "plan":
                state["pending_selection"] = None

        try:
            tools = await self.mcp.list_tools()
            state["response_hints"] = tools.get("x-response-hints", [])
            parsed = self.interpreter(request.message, state)
            state["parsed"] = parsed.model_dump()
            # DSPy may propose a plan, but Python validates it against the live
            # tools/list catalog. The deterministic workflow remains authoritative.
            state["dspy_tool_plan"] = self.planner.propose(parsed, state, tools)

            if parsed.intent == "explain_term":
                answer = self._explain_term(request.message)
                state.update(status="completed", answer=answer)
                await self.sessions.save(request.session_id, state)
                return QueryResponse(
                    status="completed",
                    answer=answer,
                    request_type=parsed.request_type,
                    intent=parsed.intent,
                    results=[],
                    trace_id=trace_id,
                    session_context=self._session_context(state),
                )

            # Resolve pending numbered options before merging new entities.
            if state.get("pending_selection") and parsed.selected_option_numbers:
                self._apply_numeric_selections(state, parsed.selected_option_numbers)
                state["pending_selection"] = None

            if (state.get("pending_selection") or {}).get("kind") == "zip" and parsed.zip_code:
                state["zip_code"] = parsed.zip_code
                state["last_pharmacy_zip"] = parsed.zip_code
                state["pending_selection"] = None

            self._merge_request(state, parsed)

            plan = await self._ensure_plan(state)
            if not plan:
                return await self._needs_input(state, trace_id)

            # Reuse stored facts for a follow-up with no newly named drug.
            cached = self._cached_followup_results(state, parsed.intent)
            if cached is not None and parsed.intent not in PRICE_INTENTS:
                answer = self._answer_for_intent(
                    parsed.intent,
                    cached,
                    message=request.message,
                    hints=state.get("response_hints", []),
                )
                state.update(status="completed", answer=answer, coverage_results=cached)
                await self.sessions.save(request.session_id, state)
                return QueryResponse(
                    status="completed",
                    answer=answer,
                    request_type=parsed.request_type,
                    intent=parsed.intent,
                    service_type=plan["service_type"],
                    results=cached,
                    trace_id=trace_id,
                    session_context=self._session_context(state),
                )

            await self._ensure_drugs(state)
            if state.get("pending_selection"):
                return await self._needs_input(state, trace_id)

            if parsed.intent in PRICE_INTENTS:
                if plan["service_type"] == "U65":
                    await self._ensure_pharmacies(state)
                    if state.get("pending_selection"):
                        return await self._needs_input(state, trace_id)
                    await self._coverage_batch(state, pricing=True)
                    results = state["pricing_results"]
                else:
                    # O65 pricing is unavailable; run coverage without pharmacy so
                    # the response can include the authoritative pricing note.
                    await self._coverage_batch(state, pricing=False)
                    results = state["coverage_results"]
            else:
                await self._coverage_batch(state, pricing=False)
                results = state["coverage_results"]

            answer = self._answer_for_intent(
                parsed.intent,
                results,
                message=request.message,
                hints=state.get("response_hints", []),
            )
            state.update(status="completed", answer=answer)
            await self.sessions.save(request.session_id, state)
            return QueryResponse(
                status="completed",
                answer=answer,
                request_type=parsed.request_type,
                intent=parsed.intent,
                service_type=plan["service_type"],
                results=results,
                trace_id=trace_id,
                session_context=self._session_context(state),
            )
        except Exception as exc:
            recovery = self.error_recovery.advise(
                "formulary_workflow",
                {"code": "SUBAGENT_ERROR", "message": str(exc), "recoverable": False},
            )
            safe_answer = recovery.get("user_message") if recovery.get("action") == "ask_clarification" else None
            safe_answer = safe_answer or "I could not complete the formulary lookup because a required service call failed."
            state.update(status="error", error_code="SUBAGENT_ERROR", error_message=str(exc), recovery_action=recovery.get("action"))
            await self.sessions.save(request.session_id, state)
            return QueryResponse(
                status="error",
                answer=safe_answer,
                error_code="SUBAGENT_ERROR",
                trace_id=trace_id,
                session_context=self._session_context(state),
            )

    def _merge_request(self, state: dict[str, Any], parsed) -> None:
        if parsed.zip_code:
            state["zip_code"] = parsed.zip_code
            state["last_pharmacy_zip"] = parsed.zip_code
        if parsed.radius:
            state["radius"] = parsed.radius

        explicit_pharmacy_change = bool(parsed.pharmacy_names) or parsed.request_type == "modify_existing_request" and any(
            phrase in state.get("latest_message", "").lower()
            for phrase in ("different pharmacy", "change pharmacy", "switch pharmacy", "another pharmacy")
        )
        if explicit_pharmacy_change:
            state["requested_pharmacy_names"] = parsed.pharmacy_names
            self._invalidate_for_pharmacy_change(state)

        if parsed.remove_drugs:
            remove = {name.lower() for name in parsed.remove_drugs}
            state["requested_drugs"] = [
                d for d in state.get("requested_drugs", []) if d["name"].lower() not in remove
            ]
            state["drugs"] = [
                d for d in state.get("drugs", []) if d["query_name"].lower() not in remove
            ]
            state["active_drug_ids"] = [
                d["drug_id"] for d in state.get("drugs", [])
            ]
            state["coverage_results"] = []
            state["pricing_results"] = []

        if parsed.drugs:
            old_requested = state.get("requested_drugs", [])
            new_names = {d.name.lower() for d in parsed.drugs}
            old_names = {d["name"].lower() for d in old_requested}
            is_new_drug_request = bool(new_names - old_names) or parsed.request_type in {
                "new_request",
                "correction",
            }

            if parsed.request_type == "extend_existing_request":
                existing = old_requested
            else:
                existing = []

            by_name = {d["name"].lower(): d for d in existing}
            for drug in parsed.drugs:
                by_name[drug.name.lower()] = drug.model_dump()
            state["requested_drugs"] = list(by_name.values())

            if is_new_drug_request:
                # Preserve plan and historical drug_contexts, but clear active drug
                # selection/results. A same-pharmacy pricing follow-up may reuse the
                # selected pharmacy unless the user explicitly changed it.
                state["drugs"] = []
                state["active_drug_ids"] = []
                state["coverage_results"] = []
                state["pricing_results"] = []

        state["intent"] = parsed.intent

    async def _ensure_plan(self, state: dict[str, Any]):
        if state.get("plan"):
            return state["plan"]
        plan_name = state.get("plan_name")
        if not plan_name:
            state["pending_selection"] = {
                "kind": "plan",
                "prompt": "What is the name of your health insurance plan?",
                "groups": {},
            }
            return None

        result = await self.mcp.call_tool(
            "get_plans", {"year": state["year"], "planName": plan_name}
        )
        plans = result.get("plans") or []
        updates = (result.get("agent") or {}).get("contextUpdates") or {}
        if len(plans) == 1:
            selected = plans[0]
        elif updates.get("planCode"):
            selected = next(x for x in plans if x.get("planCode") == updates["planCode"])
        else:
            options = [
                ToolOption(
                    label=x.get("planDescription", x.get("planName", "Plan")),
                    value=x["planCode"],
                    metadata=x,
                )
                for x in plans
            ]
            prompt = "Please select your plan:\n" + "\n".join(
                f"{i + 1}. {o.label}" for i, o in enumerate(options)
            )
            state["pending_selection"] = {
                "kind": "plan",
                "prompt": prompt,
                "groups": {"plans": [o.model_dump() for o in options]},
            }
            return None

        state["plan"] = PlanContext(
            plan_code=selected["planCode"],
            plan_description=selected.get("planDescription")
            or selected.get("planName", "Plan"),
            service_type=selected["serviceType"],
            year=str(selected.get("year") or state["year"]),
        ).model_dump()
        state["plan_code"] = state["plan"]["plan_code"]
        state["service_type"] = state["plan"]["service_type"]
        state["plan_user_confirmed"] = True
        return state["plan"]

    async def _ensure_drugs(self, state: dict[str, Any]) -> None:
        if state.get("drugs"):
            return
        requested = state.get("requested_drugs") or []
        if not requested:
            # Restore active selected drugs from session when the latest turn is a
            # follow-up such as "what tier is it?" or "how much does it cost?".
            active_ids = state.get("active_drug_ids") or []
            contexts = state.get("drug_contexts") or {}
            restored = [contexts[x]["drug"] for x in active_ids if x in contexts]
            if restored:
                state["drugs"] = restored
                return
            state["pending_selection"] = {
                "kind": "drug",
                "prompt": "Which medication would you like to check coverage for?",
                "groups": {},
            }
            return

        service_type = state["plan"]["service_type"]
        results = await asyncio.gather(
            *[
                self.mcp.call_tool(
                    "search_drugs",
                    {"name": self._base_name(d["name"]), "serviceType": service_type},
                )
                for d in requested
            ]
        )
        resolved: list[dict[str, Any]] = []
        groups: dict[str, list[dict[str, Any]]] = {}
        for req, result in zip(requested, results):
            drugs = result.get("drugs") or []
            exact = self._dose_matches(req, drugs)
            if len(drugs) == 1 or len(exact) == 1:
                drug = (exact or drugs)[0]
                resolved.append(
                    ResolvedDrug(
                        query_name=req["name"],
                        drug_id=drug["drugId"],
                        drug_name=drug.get("drugName", req["name"]),
                        description=drug.get(
                            "drugDescription", drug.get("drugName", req["name"])
                        ),
                    ).model_dump()
                )
            else:
                options = [
                    ToolOption(
                        label=d.get("drugDescription", d.get("drugName", "Drug")),
                        value=d["drugId"],
                        metadata={**d, "queryName": req["name"]},
                    )
                    for d in drugs
                ]
                groups[req["name"]] = [o.model_dump() for o in options]

        if groups:
            prompt = "Please select one option for each medication:\n"
            for name, options in groups.items():
                prompt += f"\n{name}:\n" + "\n".join(
                    f"{i + 1}. {option['label']}" for i, option in enumerate(options)
                ) + "\n"
            state["drugs"] = resolved
            state["pending_selection"] = {
                "kind": "drug",
                "prompt": prompt.strip(),
                "groups": groups,
            }
        else:
            state["drugs"] = resolved
            state["active_drug_ids"] = [d["drug_id"] for d in resolved]

    async def _ensure_pharmacies(self, state: dict[str, Any]) -> None:
        # Only called for pricing intents.
        if state.get("pharmacies") and not state.get("requested_pharmacy_names"):
            return
        zip_code = state.get("zip_code") or state.get("last_pharmacy_zip")
        if not zip_code:
            state["pending_selection"] = {
                "kind": "zip",
                "prompt": "What is the 5-digit ZIP code for the pharmacy where you fill your prescriptions?",
                "groups": {},
            }
            return

        names = state.get("requested_pharmacy_names") or []
        args: dict[str, Any] = {
            "zipCode": zip_code,
            "radius": state.get("radius", self.default_radius),
        }
        if names:
            args["pharmacyName"] = ", ".join(names)
        result = await self.mcp.call_tool("find_pharmacy", args)
        pharmacies = result.get("pharmacies") or []

        if len(names) > 1 or state.get("parsed", {}).get("asks_for_all_pharmacies"):
            state["pharmacies"] = [self._resolved_pharmacy(p) for p in pharmacies]
            state["requested_pharmacy_names"] = []
            return
        if len(pharmacies) == 1:
            state["pharmacies"] = [self._resolved_pharmacy(pharmacies[0])]
            state["requested_pharmacy_names"] = []
            return

        options = [
            ToolOption(
                label=f"{p.get('name')} - {p.get('address')}, {p.get('city')}, {p.get('state')}",
                value=p["pharmacyNpi"],
                metadata=p,
            )
            for p in pharmacies
        ]
        prompt = "Please select a pharmacy:\n" + "\n".join(
            f"{i + 1}. {o.label}" for i, o in enumerate(options)
        )
        state["pending_selection"] = {
            "kind": "pharmacy",
            "prompt": prompt,
            "groups": {"pharmacies": [o.model_dump() for o in options]},
        }

    async def _coverage_batch(self, state: dict[str, Any], *, pricing: bool) -> None:
        registry = ProvenanceRegistry()
        registry.record_plan(state["plan"]["plan_code"])
        for drug in state.get("drugs", []):
            registry.record_drug(drug["drug_id"])
        for pharmacy in state.get("pharmacies", []):
            registry.record_pharmacy(pharmacy["pharmacy_npi"])
        if not pricing and state["plan"]["service_type"] == "U65":
            registry.record_pharmacy(self.default_u65_pharmacy_npi)

        calls: list[tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]] = []
        if pricing:
            pharmacies = state.get("pharmacies", [])
        elif state["plan"]["service_type"] == "U65":
            pharmacies = [
                {
                    "pharmacy_npi": self.default_u65_pharmacy_npi,
                    "name": "Default formulary pharmacy",
                    "is_default": True,
                }
            ]
        else:
            pharmacies = [None]

        for drug in state.get("drugs", []):
            for pharmacy in pharmacies:
                npi = pharmacy["pharmacy_npi"] if pharmacy else None
                registry.assert_coverage_args(
                    drug_id=drug["drug_id"],
                    plan_code=state["plan"]["plan_code"],
                    service_type=state["plan"]["service_type"],
                    pharmacy_npi=npi,
                )
                args = {
                    "drugId": drug["drug_id"],
                    "planCode": state["plan"]["plan_code"],
                    "year": state["year"],
                    "serviceType": state["plan"]["service_type"],
                }
                if npi:
                    args["pharmacyNpi"] = npi
                calls.append((drug, pharmacy, args))

        raw = await asyncio.gather(
            *[self.mcp.call_tool("check_drug_coverage", args) for _, _, args in calls]
        )
        output: list[dict[str, Any]] = []
        for (drug, pharmacy, _), result in zip(calls, raw):
            item = dict(result)
            item["requestedDrugName"] = drug["query_name"]
            if pricing and pharmacy:
                item["pharmacyName"] = pharmacy["name"]
            else:
                # A default NPI is a technical prerequisite for U65 coverage,
                # not a member-selected pharmacy. Never expose or reuse its
                # price as a member-specific cost estimate.
                item.pop("planPricing", None)
                item.pop("pharmacyNpi", None)
                if item.get("pricingNote") and state["plan"]["service_type"] == "U65":
                    item.pop("pricingNote", None)
            output.append(item)
            self._store_drug_context(state, drug, item, pharmacy, pricing=pricing)

        state["active_drug_ids"] = [d["drug_id"] for d in state.get("drugs", [])]
        if pricing:
            state["pricing_results"] = output
        else:
            state["coverage_results"] = output

    def _store_drug_context(
        self,
        state: dict[str, Any],
        drug: dict[str, Any],
        result: dict[str, Any],
        pharmacy: dict[str, Any] | None,
        *,
        pricing: bool,
    ) -> None:
        contexts = state.setdefault("drug_contexts", {})
        context = contexts.setdefault(
            drug["drug_id"],
            {
                "drug": drug,
                "drug_id": drug["drug_id"],
                "drug_name": drug["drug_name"],
                "drug_description": drug["description"],
                "plan_code": state["plan"]["plan_code"],
                "service_type": state["plan"]["service_type"],
                "year": state["year"],
                "coverage": None,
                "pricing_by_pharmacy": {},
            },
        )
        context["plan_code"] = state["plan"]["plan_code"]
        context["service_type"] = state["plan"]["service_type"]
        context["year"] = state["year"]
        if pricing and pharmacy:
            context["pricing_by_pharmacy"][pharmacy["pharmacy_npi"]] = {
                "pharmacy": pharmacy,
                "result": result,
            }
        else:
            # Store the complete authoritative response: coverage, tier, PA,
            # step therapy, quantity limits, equivalents, and any other fields.
            context["coverage"] = result

    def _cached_followup_results(
        self, state: dict[str, Any], intent: str
    ) -> list[dict[str, Any]] | None:
        if intent not in CACHED_DETAIL_INTENTS:
            return None
        # A newly parsed drug must go through search/selection rather than reuse.
        if (state.get("parsed") or {}).get("drugs"):
            return None
        active_ids = state.get("active_drug_ids") or []
        contexts = state.get("drug_contexts") or {}
        cached = [contexts[x].get("coverage") for x in active_ids if contexts.get(x, {}).get("coverage")]
        return cached or None

    def _answer_for_intent(
        self,
        intent: str,
        results: list[dict[str, Any]],
        *,
        message: str = "",
        hints: list[str] | None = None,
    ) -> str:
        if intent == "tier":
            return "\n".join(
                f"{self._display_drug(r)}: {r.get('tierDescription') or r.get('tierCode') or 'Tier information is not available'}."
                for r in results
            ) + self._disclaimer()
        if intent == "prior_authorization":
            return "\n".join(
                f"{self._display_drug(r)}: prior authorization {'is required' if (r.get('utilizationManagement') or {}).get('priorAuthorizationRequired') else 'is not required'}."
                for r in results
            ) + self._disclaimer()
        if intent == "step_therapy":
            return "\n".join(
                f"{self._display_drug(r)}: step therapy {'is required' if (r.get('utilizationManagement') or {}).get('stepTherapyRequired') else 'is not required'}."
                for r in results
            ) + self._disclaimer()
        if intent == "quantity_limit":
            lines = []
            for r in results:
                um = r.get("utilizationManagement") or {}
                if um.get("quantityLimitsApply"):
                    detail = um.get("quantityLimitDetail") or "A quantity limit applies"
                    lines.append(f"{self._display_drug(r)}: {detail}.")
                else:
                    lines.append(f"{self._display_drug(r)}: no quantity limit is shown.")
            return "\n".join(lines) + self._disclaimer()
        if intent == "restrictions":
            lines = []
            for r in results:
                um = r.get("utilizationManagement") or {}
                restrictions = []
                if um.get("priorAuthorizationRequired"):
                    restrictions.append("prior authorization")
                if um.get("stepTherapyRequired"):
                    restrictions.append("step therapy")
                if um.get("quantityLimitsApply"):
                    restrictions.append(um.get("quantityLimitDetail") or "quantity limits")
                lines.append(
                    f"{self._display_drug(r)}: "
                    + (", ".join(restrictions) if restrictions else "no listed utilization-management restrictions")
                    + "."
                )
            return "\n".join(lines) + self._disclaimer()
        return self.synthesizer(message, results, list(hints or []))

    def _apply_numeric_selections(self, state: dict[str, Any], numbers: list[int]) -> None:
        pending = state["pending_selection"]
        groups = pending.get("groups", {})
        if pending["kind"] == "drug":
            resolved = state.get("drugs", [])
            if len(numbers) < len(groups):
                raise ValueError("A selection is required for every ambiguous drug.")
            for (name, options), number in zip(groups.items(), numbers):
                option = options[number - 1]
                metadata = option["metadata"]
                resolved.append(
                    ResolvedDrug(
                        query_name=name,
                        drug_id=option["value"],
                        drug_name=metadata.get("drugName", name),
                        description=metadata.get("drugDescription", option["label"]),
                    ).model_dump()
                )
            state["drugs"] = resolved
            state["active_drug_ids"] = [d["drug_id"] for d in resolved]
        elif pending["kind"] == "pharmacy":
            options = next(iter(groups.values()))
            selected = [options[number - 1] for number in numbers]
            state["pharmacies"] = [
                self._resolved_pharmacy(option["metadata"]) for option in selected
            ]
            state["requested_pharmacy_names"] = []
        elif pending["kind"] == "plan":
            option = groups["plans"][numbers[0] - 1]
            plan = option["metadata"]
            state["plan"] = PlanContext(
                plan_code=option["value"],
                plan_description=option["label"],
                service_type=plan["serviceType"],
                year=str(plan.get("year") or state["year"]),
            ).model_dump()
            state["plan_code"] = option["value"]
            state["service_type"] = plan["serviceType"]
            state["plan_user_confirmed"] = True

    async def _needs_input(self, state: dict[str, Any], trace_id: str) -> QueryResponse:
        await self.sessions.save(state["session_id"], state)
        pending = PendingSelection.model_validate(state["pending_selection"])
        answer = self.clarification_generator(
            state.get("latest_message", ""),
            state["pending_selection"],
            pending.prompt,
        )
        return QueryResponse(
            status="needs_input",
            answer=answer,
            request_type=state.get("parsed", {}).get("request_type"),
            intent=state.get("intent"),
            service_type=(state.get("plan") or {}).get("service_type"),
            requires_user_input=True,
            pending_selection=pending,
            trace_id=trace_id,
            session_context=self._session_context(state),
        )


    @staticmethod
    def _session_context(state: dict[str, Any]) -> dict[str, Any]:
        """Return the structured context intended for the parent orchestrator.

        Internal identifiers are intentionally included here because the parent
        agent needs them for subsequent MCP calls. They are never rendered in
        the member-facing ``answer``.
        """
        return {
            "session_id": state.get("session_id"),
            "year": state.get("year"),
            "plan": state.get("plan"),
            "plan_name": state.get("plan_name"),
            "plan_code": state.get("plan_code"),
            "service_type": state.get("service_type"),
            "plan_user_confirmed": state.get("plan_user_confirmed", False),
            "requested_drugs": state.get("requested_drugs", []),
            "active_drug_ids": state.get("active_drug_ids", []),
            "drugs": state.get("drugs", []),
            "drug_contexts": state.get("drug_contexts", {}),
            "zip_code": state.get("zip_code"),
            "last_pharmacy_zip": state.get("last_pharmacy_zip"),
            "radius": state.get("radius"),
            "pharmacies": state.get("pharmacies", []),
            "pending_selection": state.get("pending_selection"),
            "intent": state.get("intent"),
        }

    def _invalidate_for_plan_change(self, state: dict[str, Any]) -> None:
        for key in (
            "plan",
            "plan_code",
            "service_type",
            "plan_user_confirmed",
            "drugs",
            "active_drug_ids",
            "coverage_results",
            "pricing_results",
            "pharmacies",
            "requested_pharmacy_names",
        ):
            state.pop(key, None)
        state["drug_contexts"] = {}

    @staticmethod
    def _invalidate_for_pharmacy_change(state: dict[str, Any]) -> None:
        state["pharmacies"] = []
        state["pricing_results"] = []
        for context in (state.get("drug_contexts") or {}).values():
            context["pricing_by_pharmacy"] = {}

    @staticmethod
    def _resolved_pharmacy(p: dict[str, Any]) -> dict[str, Any]:
        return ResolvedPharmacy(
            pharmacy_npi=p["pharmacyNpi"],
            name=p.get("name", "Pharmacy"),
            address=p.get("address", ""),
            city=p.get("city", ""),
            state=p.get("state", ""),
            zip=p.get("zip", ""),
        ).model_dump()

    @staticmethod
    def _display_drug(result: dict[str, Any]) -> str:
        return result.get("drugDescription") or result.get("drugName") or "The drug"

    @staticmethod
    def _disclaimer() -> str:
        return "\n\nFormulary information is based on the plan data returned by the coverage service and is not medical advice."

    @staticmethod
    def _explain_term(message: str) -> str:
        low = message.lower()
        if "prior authorization" in low:
            return "Prior authorization means your prescriber may need approval from the health plan before the medication is covered."
        if "step therapy" in low:
            return "Step therapy means the plan may require trying another covered medication before it covers the requested medication."
        if "quantity limit" in low:
            return "A quantity limit is a plan rule that limits how much medication is covered within a specific time period."
        if "tier" in low:
            return "A drug tier is the formulary cost-sharing level assigned to a medication; the exact cost depends on the plan and pharmacy."
        return "A formulary is the list of medications covered by a health plan, including tiers and coverage restrictions."

    @staticmethod
    def _base_name(name: str) -> str:
        return re.sub(
            r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml)\b.*$", "", name, flags=re.I
        ).strip()

    @staticmethod
    def _dose_matches(req: dict[str, Any], drugs: list[dict[str, Any]]):
        requested = (req.get("strength") or "").strip().lower()
        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml)", requested)
        if not match:
            return []
        requested_value = float(match.group(1))
        requested_unit = match.group(2)
        matched = []
        for drug in drugs:
            description = (drug.get("drugDescription") or "").lower()
            strengths = re.findall(
                r"(?<![\d.])(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml)\b", description
            )
            if any(
                float(value) == requested_value and unit == requested_unit
                for value, unit in strengths
            ):
                matched.append(drug)
        return matched
