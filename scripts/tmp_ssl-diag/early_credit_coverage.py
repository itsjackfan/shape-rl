"""Count eligible spans, the tokens between two selected positions in a sampled response, before its answer.
A span qualifies when its end is at or before the cutoff. pre_answer uses the first written appearance of the
boxed answer, falling back to the box. fraction multiplies that offset by early_fraction. pre_box uses the box
start. The paragraph guard also requires the span to end by the start of the anchor's paragraph. For short
answers, written_min_chars can switch the anchor to the box before either calculation.

Coverage needs only the saved try. Each rule counts it once in all, once by answer type and once by its own outcome.
The 0, 1, 2 and 3_or_more columns count tries by eligible span count, including unboxed tries in the zero column.
"""
import re

COVERAGE_DEFAULTS = dict(early_rule="fraction", early_fraction=0.5, paragraph_guard=True,
                         written_min_chars=None, coverage_written_min_chars=2)


def _anchor(record, cfg):
    answer = record.get("own_first_box")
    limit = cfg["written_min_chars"]
    if cfg["early_rule"] == "pre_box" or (
            limit is not None and answer is not None and len(answer.strip()) <= limit):
        return record["first_box_start"], "box_paragraph_start"
    return record.get("first_written_start", record["first_box_start"]), "answer_paragraph_start"


def early_limit(record, cfg):
    """Return the last eligible offset, -1 for an absent answer, or None if the required paragraph offset is missing."""
    onset, guard = _anchor(record, cfg)
    if onset is None:
        return -1
    limit = onset * cfg["early_fraction"] if cfg["early_rule"] == "fraction" else onset
    if cfg["paragraph_guard"]:
        if guard == "box_paragraph_start" and guard not in record:
            return None
        paragraph = record.get(guard)
        if paragraph is not None:
            limit = min(limit, paragraph)
    return limit


def _candidate_rules(cfg):
    common = {key: cfg[key] for key in COVERAGE_DEFAULTS if key != "coverage_written_min_chars"}
    common["written_min_chars"] = None
    rules = {name: dict(common, early_rule=name) for name in ("fraction", "pre_answer", "pre_box")}
    rules["pre_box_no_guard"] = dict(rules["pre_box"], paragraph_guard=False)
    threshold = cfg["written_min_chars"]
    if threshold is None:
        threshold = cfg["coverage_written_min_chars"]
    for name in ("fraction", "pre_answer"):
        rules[name + "_short_answer_box"] = dict(rules[name], written_min_chars=threshold)
    return rules


def _answer_group(answer):
    if answer is None:
        return "no_box"
    if re.fullmatch(r"[0-9]", answer.strip()):
        return "one_digit_integer"
    if len(answer.strip()) > 2:
        return "answer_longer_than_2"
    return "other_answer"


class EarlyCoverage:
    """Count each response once per cutoff rule, including responses with zero eligible spans."""

    def __init__(self, cfg):
        groups = ("all", "one_digit_integer", "answer_longer_than_2", "other_answer",
                  "no_box", "own_wrong", "own_right", "own_unknown")
        columns = ("tries", "0", "1", "2", "3_or_more")
        self.tables = {}
        for name, rule in _candidate_rules(cfg).items():
            counts = {key: dict.fromkeys(columns, 0) for key in groups}
            self.tables[name] = dict(config=rule, groups=counts)

    def add(self, record):
        answer_group = _answer_group(record.get("own_first_box"))
        outcome = {0: "own_wrong", 1: "own_right"}.get(record.get("own_outcome"), "own_unknown")
        for table in self.tables.values():
            rule = table["config"]
            if "unavailable_reason" in table:
                continue
            limit = early_limit(record, rule)
            if limit is None:
                table.update(groups={}, unavailable_reason="Older records lack box_paragraph_start")
                continue
            count = sum(span["end"] <= limit for span in record["stretches"])
            column = str(count) if count < 3 else "3_or_more"
            for group in ("all", answer_group, outcome):
                table["groups"][group]["tries"] += 1
                table["groups"][group][column] += 1


def print_coverage(tables):
    print("Early-stretch coverage by rule, answer type, and selected try outcome")
    print("rule group tries 0 1 2 3_or_more")
    for rule, table in tables.items():
        if "unavailable_reason" in table:
            print(rule, table["unavailable_reason"])
        for group, counts in table["groups"].items():
            print(rule, group, *(counts[key] for key in ("tries", "0", "1", "2", "3_or_more")))
