"""Corruption checks for raw properties of the supported +1 cations."""

from collections.abc import Mapping


# The largest finite IEEE 754 binary32 value. Keep this module independent of
# NumPy and PyTorch so cache readers and certification share the same check.
FLOAT32_MAX = float.fromhex("0x1.fffffep+127")

_MULLIKEN_MAX = "xtb_Charge_max"
_MULLIKEN_MIN = "xtb_Charge_min"
_MULLIKEN_HEAD = "xtb_Charge_head_sum"
_MULLIKEN_TAIL = "xtb_Charge_tail_sum"
_MULLIKEN_FIELDS = frozenset({
    _MULLIKEN_MAX, _MULLIKEN_MIN, _MULLIKEN_HEAD, _MULLIKEN_TAIL,
})
# Broad corruption limit in e, not a test of chemical plausibility.
_MULLIKEN_ABS_LIMIT = 100.0
_CHARGE_SUM_TOLERANCE = 0.01


class QuantumPropertyValidationError(ValueError):
    """A calculation returned corrupted raw quantum properties."""


def quantum_property_issue(props: Mapping[str, object]) -> str | None:
    """Return the first failed check, allowing absent or null optional labels."""
    for name, value in props.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            if name in _MULLIKEN_FIELDS:
                return f"{name} must be numeric when present"
            continue
        if not -FLOAT32_MAX <= value <= FLOAT32_MAX:
            return f"{name} is nonfinite or outside the finite float32 range"
        if name in _MULLIKEN_FIELDS and abs(value) > _MULLIKEN_ABS_LIMIT:
            return f"{name} exceeds the {_MULLIKEN_ABS_LIMIT:g} e Mulliken corruption limit"

    max_charge = props.get(_MULLIKEN_MAX)
    min_charge = props.get(_MULLIKEN_MIN)
    if max_charge is not None and min_charge is not None and min_charge > max_charge:
        return f"{_MULLIKEN_MIN} exceeds {_MULLIKEN_MAX}"

    # The saved head and tail are complementary parts of a +1 cation. Only
    # check charge conservation when both partition sums are available.
    head_charge = props.get(_MULLIKEN_HEAD)
    tail_charge = props.get(_MULLIKEN_TAIL)
    if head_charge is not None and tail_charge is not None:
        if abs(head_charge + tail_charge - 1.0) > _CHARGE_SUM_TOLERANCE:
            return (
                f"{_MULLIKEN_HEAD} + {_MULLIKEN_TAIL} differs from +1 e "
                f"by more than {_CHARGE_SUM_TOLERANCE:g} e"
            )
    return None
