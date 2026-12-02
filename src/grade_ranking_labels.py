"""
User-facing wording for grade-level ranking (single source of truth, so it can be tested).

Rules enforced by tests/test_grade_ranking.py:
  * No internal/development terminology (dataset-generation wording, version names, model bundle names,
    phase or day names) appears in any string defined here or produced by the functions here.
  * A share of dataset records is never described as a probability, chance or reliability of real components.
    The words "probability" and "confidence interval" occur ONLY inside the approved disclaimers
    (RECORDS_SHARE_HELP, RESAMPLING_CAPTION) and only in the negated form "not a ...".
  * Resampling is always labelled as experimental dataset-resampling sensitivity.
Complete data-generation disclosure belongs to the PDF reports and technical documentation, not to this module.
"""
from decimal import Decimal


# ----------------------------------------------------------------------------- requirements
REQUIREMENT_LABELS = {
    "min_tensile": "Minimum tensile strength",
    "min_yield": "Minimum yield strength",
    "min_temp_capability": "Minimum service temperature capability",
    "max_cost": "Maximum cost",
    "max_density": "Maximum density",
}

# ----------------------------------------------------------------------------- status
STATUS_MEETS = "Meets requirements"
STATUS_PARTIAL = "Partially meets requirements"
STATUS_FEW = "Not ranked: few records meet requirements"
STATUS_NONE = "Not ranked: no records meet requirements"
STATUS_LABELS = {"meets": STATUS_MEETS, "partial": STATUS_PARTIAL, "few": STATUS_FEW, "none": STATUS_NONE}

# ----------------------------------------------------------------------------- view selector
VIEW_LABEL = "Ranking basis"
VIEW_GRADES = "Material grades (recommended)"
VIEW_RECORDS = "Individual dataset records (advanced)"
RECORDS_VIEW_CAPTION = ("Ranks single dataset records; each grade is represented by its best-ranked record. "
                        "Record rank is the position among all records meeting the requirements, "
                        "not the shortlist position.")

# ----------------------------------------------------------------------------- columns / titles
COL_POSITION = "Position"
COL_GRADE = "Material grade"
COL_CATEGORY = "Category"
COL_CLOSENESS = "Closeness score"
COL_RECORDS = "Records meeting requirements"
COL_STATUS = "Status"
COL_MEAN_OK = "Mean values meet all requirements"
COL_LIMITING = "Limiting requirement(s)"
COL_RANK_RANGE = "Rank range (resampling)"
COL_FIRST_PLACE = "First place (resampling)"
COL_SENSITIVITY = "Sensitivity note"
EXCLUDED_TITLE = "Not ranked"
MEAN_COLUMN_TEMPLATE = "Mean {name} (all records)"

# ----------------------------------------------------------------------------- help / captions (approved wording)
RECORDS_SHARE_HELP = ("Share of this grade's dataset records that meet all selected requirements. "
                      "It describes the dataset only; it is not a probability that a real component made of this "
                      "grade will meet the requirements.")
CLOSENESS_HELP = ("Relative closeness to the best option among the candidates shown (0-1). "
                  "It depends on which candidates are included and is not an absolute performance rating.")
RESAMPLING_TITLE = "Dataset-resampling sensitivity (experimental)"
RESAMPLING_CAPTION_TEMPLATE = ("Re-ranks the grades after resampling each grade's dataset records {n_boot:,} times "
                               "(seed {seed}). It shows how sensitive the order is to the records in the dataset. "
                               "It is not a confidence interval and has not been validated against real-world data.")
RESAMPLING_TIE_RULE = ("Ties within a resample are broken by the main ranking order: position, then the higher share "
                       "of records meeting requirements, then grade name A-Z.")
RESAMPLING_SCOPE_NOTE = ("Only variation among each grade's dataset records is resampled; weight uncertainty, "
                         "measurement error, batch or supplier variation and real-world property scatter are not covered.")

RESAMPLING_RANK_FOOTNOTE = ("Resampling uses strict ordinal ranks to produce a complete ordering. When scores tie, the "
                            "displayed ranking order determines their resampling order. Therefore, tied grades may have "
                            "different ordinal rank ranges.")

# ----------------------------------------------------------------------------- not-applicable closeness
NA_SINGLE = "n/a (single candidate)"
NA_IDENTICAL = "n/a (no difference between candidates)"
NA_REASONS = {"single": NA_SINGLE, "identical": NA_IDENTICAL}

# ----------------------------------------------------------------------------- sensitivity display notes (70% / 90%)
SENS_STABLE = "Stable under resampling"
SENS_SOME = "Some sensitivity to resampling"
SENS_CLOSE = "Close call"
SENS_NOT_APPLICABLE = "n/a (single candidate)"
SENS_STABLE_MIN = 90      # percent of resamples ranked first, inclusive
SENS_SOME_MIN = 70        # percent, inclusive; below this -> close call

# ----------------------------------------------------------------------------- messages
NO_RECORDS_MESSAGE = "No dataset record meets these requirements."
NO_LIMITING = "none"

# strings that may contain the negated disclaimers (see module docstring)
DISCLAIMER_STRINGS = ("RECORDS_SHARE_HELP", "RESAMPLING_CAPTION_TEMPLATE")


def records_text(n_pass, n_records):
    """'62% (23 of 37 records)'. The percentage is rounded DOWN (integer arithmetic) so a displayed value
    never reaches a threshold the grade has not reached (e.g. 89.7% shows as 89%, not 90%)."""
    return f"{(int(n_pass) * 100) // int(n_records)}% ({int(n_pass)} of {int(n_records)} records)"


def limiting_text(keys, counts, n_records):
    """All tied limiting requirements are listed (never just one), each with its OWN individual share, e.g.
    'Maximum cost: 59% (26 of 44 records)'. `counts` = {requirement key: records meeting that requirement}.
    The individual share can be higher than the combined share of records meeting every requirement."""
    keys = list(keys)
    if not keys:
        return NO_LIMITING
    parts = [f"{REQUIREMENT_LABELS[k]}: {records_text(counts[k], n_records)}" for k in keys]
    if len(parts) == 1:
        return parts[0]
    return "; ".join(parts) + " - tied at the same share"


def closeness_display(value, na_reason=None):
    """3 d.p. on screen. 'n/a (...)' for one candidate or identical candidates - never 0."""
    if na_reason is not None:
        return NA_REASONS[na_reason]
    return f"{float(value):.3f}"


def resampling_caption(n_boot, seed):
    return RESAMPLING_CAPTION_TEMPLATE.format(n_boot=int(n_boot), seed=int(seed))


def sensitivity_note(first_place_count, n_boot):
    """Display note for the top-ranked grade from integer counts (no floating-point drift at 70% / 90%)."""
    c, n = int(first_place_count), int(n_boot)
    if c * 100 >= SENS_STABLE_MIN * n:
        return SENS_STABLE
    if c * 100 >= SENS_SOME_MIN * n:
        return SENS_SOME
    return SENS_CLOSE


def percent_text(fraction):
    """Exact percentage text for a threshold given as a fraction (0.5 -> '50%', 0.505 -> '50.5%', 0.75 -> '75%').
    Whole percentages have no decimals; fractional ones are shown in full without trailing zeros. Uses decimal
    arithmetic on the number's shortest text form, so there is no binary floating-point artefact (0.07 -> '7%')."""
    d = Decimal(repr(float(fraction)))
    if not d.is_finite():
        raise ValueError(f"Cannot format a non-finite percentage ({fraction!r}).")
    return format((d * 100).normalize(), "f") + "%"


def no_feasible_message(theta_partial, closest):
    """Message when no grade reaches the partial threshold. `closest` = non-empty list (one entry per closest grade;
    several entries mean the grades are tied at the same share) of dicts with the keys 'name', 'records_text' and
    'limiting_text'. Every tied grade is shown with its OWN percentage and record counts."""
    pct = percent_text(theta_partial)
    lead = "Closest" if len(closest) == 1 else "Closest (tied at the same share)"
    items = "; ".join(f"{c['name']} - {c['records_text']}" for c in closest)
    out = (f"No material grade has at least {pct} of its dataset records meeting these requirements. "
           f"{lead}: {items}.")
    for c in closest:
        if c.get("limiting_text") and c["limiting_text"] != NO_LIMITING:
            out += f" Limiting requirement(s) for {c['name']}: {c['limiting_text']}."
    return out


def all_static_strings():
    """Every constant string defined in this module (used by the label-restriction tests)."""
    out = {}
    for name, val in globals().items():
        if name.startswith("_") or not name.isupper():
            continue
        if isinstance(val, str):
            out[name] = val
        elif isinstance(val, dict):
            for k, v in val.items():
                if isinstance(v, str):
                    out[f"{name}[{k}]"] = v
    return out
