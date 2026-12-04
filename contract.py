"""Part E1, Task 1: the extraction contract, defined once and used both to write the prompt and to check replies."""
import json

ISSUE_TYPES = ["billing", "technical", "cancellation", "other"]
URGENCIES = ["urgent", "normal", "low"]

# The single definition. build_prompt serialises it; check() enforces it.
CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "nullable": False, "allowed": ISSUE_TYPES},
    "urgency": {"type": "string", "nullable": False, "allowed": URGENCIES},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True},
}

INSTRUCTION = "Write only valid JSON following this contract (one object, these keys, no extra text):"


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    lines = [INSTRUCTION, json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)          # always the last line
    return "\n".join(lines)


def parse(raw):
    """Strict: anything that is not exactly one JSON object raises ValueError. No repairing."""
    obj = json.loads(raw)                     # json.JSONDecodeError is a ValueError
    if not isinstance(obj, dict):
        raise ValueError("reply is JSON but not an object")
    return obj


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    raise ValueError("unknown type in contract: %s" % kind)


def check(result):
    """Return a list of problems (missing keys, wrong types, values outside the allowed lists)."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key '%s'" % key)
            continue
        value = result[key]
        if value is None:
            if not rule["nullable"]:
                problems.append("'%s' must not be null" % key)
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("'%s' must be a %s, got %r" % (key, rule["type"], value))
            continue
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append("'%s' must be one of %s, got %r" % (key, rule["allowed"], value))
    for key in result:
        if key not in CONTRACT:
            problems.append("unexpected key '%s'" % key)
    return problems
