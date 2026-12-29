"""Estimate remaining wall time at a completed step boundary from a JSON plan."""
import json
import math
import sys


def duration(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected nonnegative finite seconds")
    return value


def estimate(plan):
    total, done = plan["total_steps"], plan["done_steps"]
    if not (isinstance(total, int) and isinstance(done, int) and 0 <= done <= total):
        raise ValueError("Invalid optimizer step counts")
    remaining = total - done
    result = {"train": remaining * duration(plan["train_step_s"])}
    for phase in ("eval", "save"):
        interval = plan.get(phase + "_every", 0)
        if not isinstance(interval, int) or interval < 0:
            raise ValueError("Use resolved integer step intervals")
        count = total // interval - done // interval if interval else 0
        if phase + "_at" in plan:
            if interval:
                raise ValueError("Choose one schedule per phase")
            steps = set(plan[phase + "_at"])
            if any(not isinstance(step, int) or not 1 <= step <= total for step in steps):
                raise ValueError("Invalid event step")
            count = sum(step > done for step in steps)
        if count:
            cost = duration(plan[phase + "_s"])
            if not cost:
                raise ValueError("Missing phase timing")
            result[phase] = count * cost
    for phase in ("final_eval", "final_save", "other"):
        result[phase] = duration(plan.get(phase + "_s", 0))
    result["remaining_s"] = sum(result.values())
    return result


if __name__ == "__main__":
    print(json.dumps(estimate(json.load(sys.stdin)), indent=2))
