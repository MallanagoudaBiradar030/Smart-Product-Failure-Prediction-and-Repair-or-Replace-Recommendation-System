from smartrepair.recommend import recommend, CostAssumptions

def test_low_risk_continue():
    assert recommend(0.10, 3)["recommendation"] == "CONTINUE USE"

def test_high_risk_returns_cost_based_action():
    result = recommend(0.95, 19)
    assert result["recommendation"] in {"REPAIR", "REPLACE"}

def test_invalid_probability_rejected():
    try:
        recommend(1.2, 2)
    except ValueError:
        return
    assert False, "Expected ValueError"

def test_age_changes_repair_economics():
    costs = CostAssumptions()
    young = recommend(0.8, 1, costs)
    old = recommend(0.8, 19, costs)
    assert young["repair_cost_per_year"] < old["repair_cost_per_year"]
