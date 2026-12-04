"""Part A, Task 4: validate subscriber records against a fixed schema (no normalisation)."""

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def is_missing(value):
    return value is None or str(value).strip() in MISSING_TOKENS


def safe_int(value):
    try:
        f = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if f != int(f):
        return None
    return int(f)


def safe_float(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def validate_record(record, schema=SCHEMA):
    """Return a list of (field, rule) pairs the record breaks."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue
        if rules["type"] == "int":
            v = safe_int(value)
        elif rules["type"] == "float":
            v = safe_float(value)
        else:
            v = str(value)
        if v is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and v < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and v > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and v not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems
