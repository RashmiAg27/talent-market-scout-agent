from scout.rules import confidence
from scout.salary import yearly_salary
from scout.skills import count_skills, grounded
from scout.stats import pay_stats
from tests.fakes import posting


def pay(low, high=None, currency="USD", **extra):
    return yearly_salary(posting(1, salary_min=low, salary_max=high, **extra), currency)


def test_salary_periods_are_converted_to_yearly():
    assert pay(90_000, 110_000) == (100_000, "ok")
    assert pay(25, 25) == (52_000, "ok")                                  # hourly by size
    assert pay(5_000, 5_000) == (60_000, "ok")                            # monthly by size
    assert pay(400, 400, description="Rate: 400 per day") == (104_000, "ok")
    assert pay(40_000, 40_000, currency="INR", description="per month") == (480_000, "ok")


def test_salary_problems_are_excluded_not_guessed():
    assert pay(None) == (None, "none")
    assert pay(90_000, 90_000, salary_is_predicted=True) == (None, "predicted")
    assert pay(600, 600) == (None, "unusable")          # daily? weekly? unknown
    assert pay(9_000_000, 9_000_000) == (None, "unusable")


def test_quartiles():
    rows = [posting(i, salary_min=v, salary_max=v) for i, v in enumerate([40, 50, 60, 70, 80], 1)]
    for row in rows:
        row["salary_min"] *= 1000
        row["salary_max"] *= 1000
    stats = pay_stats(rows, "USD")
    assert (stats["p25"], stats["median"], stats["p75"]) == (50_000, 60_000, 70_000)


def test_skill_variants_merge_and_count_once_per_posting():
    rows = count_skills({"a": ["Postgres", "PostgreSQL"], "b": ["postgresql", "C++"], "c": ["C#", "C"]})
    assert rows[0]["skill"] == "PostgreSQL" and rows[0]["count"] == 2
    assert {r["skill"] for r in rows[1:]} == {"C++", "C#", "C"}


def test_skills_must_appear_in_the_ad():
    text = "Strong analytical mindset. Postgres and Power BI required."
    assert grounded("PostgreSQL", text) and grounded("Power BI", text) and grounded("Analytics", text)
    assert not grounded("Kafka", text)
    assert not grounded("Java", "We use JavaScript")


def test_confidence_thresholds_and_downgrades():
    assert confidence(30)[0] == "High"
    assert confidence(29)[0] == "Medium"
    assert confidence(9)[0] == "Low"
    assert confidence(100, ["few ads state pay"])[0] == "Medium"
