from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class ProvenanceRegistry:
    plan_codes: set[str] = field(default_factory=set)
    drug_ids: set[str] = field(default_factory=set)
    pharmacy_npis: set[str] = field(default_factory=set)

    def record_plan(self, code: str): self.plan_codes.add(code)
    def record_drug(self, drug_id: str): self.drug_ids.add(drug_id)
    def record_pharmacy(self, npi: str): self.pharmacy_npis.add(npi)

    def assert_coverage_args(self, *, drug_id: str, plan_code: str, service_type: str, pharmacy_npi: str | None):
        if drug_id not in self.drug_ids: raise ValueError("drugId was not returned by search_drugs in this session")
        if plan_code not in self.plan_codes: raise ValueError("planCode was not returned by get_plans in this session")
        if service_type == "U65":
            if not pharmacy_npi or pharmacy_npi not in self.pharmacy_npis:
                raise ValueError("U65 pharmacyNpi was not returned by find_pharmacy in this session")
        elif pharmacy_npi is not None:
            raise ValueError("pharmacyNpi must be omitted for O65")
