"""Transparent cost-based recommendation rule."""
from dataclasses import dataclass

@dataclass(frozen=True)
class CostAssumptions:
    repair: float = 25_000.0
    failure_loss: float = 60_000.0
    new_product: float = 200_000.0
    design_life_years: int = 20
    risk_threshold: float = 0.36

def recommend(probability: float, age: float, costs: CostAssumptions = CostAssumptions()) -> dict:
    if not 0 <= probability <= 1:
        raise ValueError("probability must be between 0 and 1")
    if age < 0:
        raise ValueError("age cannot be negative")
    if probability < costs.risk_threshold:
        return {"recommendation": "CONTINUE USE", "risk": probability,
                "repair_cost_per_year": None, "replace_cost_per_year": costs.new_product / costs.design_life_years}
    remaining_life = max(costs.design_life_years - age, 1)
    repair_yearly = (costs.repair + probability * costs.failure_loss) / remaining_life
    replace_yearly = costs.new_product / costs.design_life_years
    action = "REPAIR" if repair_yearly <= replace_yearly else "REPLACE"
    return {"recommendation": action, "risk": probability,
            "repair_cost_per_year": repair_yearly, "replace_cost_per_year": replace_yearly}
