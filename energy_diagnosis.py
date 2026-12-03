"""
Building Energy Diagnosis and Action Plan.

Rule-based decision support built on the meter columns already in buildings.csv:
    {electricity|gas|solar}_{jan|april|july|oct}
Each value is the average daily kWh over the first week of that month in 2016.
Nothing here touches the trained models or their predictions.
"""
import io
from datetime import date
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

import bdg_core as core

PERIODS = {"jan": "January", "april": "April", "july": "July", "oct": "October"}
METER_NAMES = {"electricity": "Electricity", "gas": "Gas", "solar": "Solar"}
METER_COLORS = {"electricity": "#257de0", "gas": "#f47230", "solar": "#f2a600"}

# A (highest - lowest) / lowest difference below this is described as "similar".
# This is a reporting convention, not an engineering standard.
SIMILAR_PCT = 10.0

DATA_NOTE = (
    "Basis: average daily kWh over the first week of January, April, July and October 2016. "
    "These four sample weeks are not a complete year of consumption data."
)
DISCLAIMER = (
    "This report describes patterns observed in meter readings. It does not detect equipment "
    "faults and does not establish causes. Any possible cause must be confirmed by a physical "
    "inspection by qualified staff."
)


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def analyze_meter(row, meter):
    """Summary of one meter for one building. `row` is a pandas Series."""
    values = {}
    for month in core.MONTHS:
        v = pd.to_numeric(row.get(f"{meter}_{month}", np.nan), errors="coerce")
        values[month] = float(v) if np.isfinite(v) else None

    # Negative values are not treated as valid readings.
    valid = {m: v for m, v in values.items() if v is not None and v >= 0}
    info = {
        "meter": meter, "name": METER_NAMES[meter], "values": values,
        "valid": valid, "usable": any(v > 0 for v in valid.values()),
        "missing": [PERIODS[m] for m, v in values.items() if v is None],
        "negative": [PERIODS[m] for m, v in values.items() if v is not None and v < 0],
        "zeros": [PERIODS[m] for m, v in valid.items() if v == 0],
        "high": None, "low": None, "peak": [], "trough": [], "pct": None,
        "pct_note": "", "similar": False,
    }
    if not info["usable"]:
        if not valid:
            info["pct_note"] = "No valid readings are available."
        else:
            info["pct_note"] = ("Only zero values are stored; this may mean no use or no "
                                "recorded data.")
        return info

    hi, lo = max(valid.values()), min(valid.values())
    info["high"], info["low"] = hi, lo
    info["peak"] = [m for m, v in valid.items() if np.isclose(v, hi)]
    info["trough"] = [m for m, v in valid.items() if np.isclose(v, lo)]

    if len(valid) < 2:
        info["pct_note"] = "Only one sample period is available, so no comparison is possible."
    elif lo == 0:
        info["pct_note"] = ("Not calculated: the lowest value is zero, so a percentage "
                            "increase is undefined.")
    else:
        info["pct"] = (hi - lo) / lo * 100.0
        info["similar"] = info["pct"] < SIMILAR_PCT
    return info


def _periods(months):
    names = [PERIODS[m] for m in months]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def describe_meter(info):
    """Plain-language statement of what was observed (no causes)."""
    name = info["name"]
    if not info["usable"]:
        return f"{name}: no usable readings. {info['pct_note']}"
    n = len(info["valid"])
    if n < 2:
        return (f"{name}: only {_periods(info['peak'])} has a valid reading "
                f"({info['high']:,.1f} kWh/day). {info['pct_note']}")
    if np.isclose(info["high"], info["low"]):
        text = f"{name}: all {n} available sample weeks show the same value, {info['high']:,.1f} kWh/day."
    else:
        text = (f"{name}: across {n} available sample weeks, the highest average was "
                f"{info['high']:,.1f} kWh/day ({_periods(info['peak'])}) and the lowest was "
                f"{info['low']:,.1f} kWh/day ({_periods(info['trough'])}).")
        if info["pct"] is None:
            text += " " + info["pct_note"]
        else:
            text += f" The highest is {info['pct']:,.1f}% above the lowest."
            if info["similar"]:
                text += f" The difference is below {SIMILAR_PCT:.0f}%, so the samples are similar."
    return text


def data_warnings(info):
    out = []
    name = info["name"]
    if info["missing"]:
        out.append(f"{name}: no reading for {', '.join(info['missing'])}.")
    if info["negative"]:
        out.append(f"{name}: negative value in {', '.join(info['negative'])} was excluded; "
                   "check the meter data.")
    if info["zeros"]:
        out.append(f"{name}: zero stored for {', '.join(info['zeros'])}. The data preparation "
                   "can store a gap in the readings as zero, so verify the raw meter log.")
    return out


# ----------------------------------------------------------------------------
# Inspection checklist and action plan
# ----------------------------------------------------------------------------
def _northern(timezone):
    return str(timezone).startswith(("US/", "Canada/", "Europe/"))


def checklist(info, timezone):
    meter, peak = info["meter"], info["peak"]
    seasonal = (len(info["valid"]) >= 2 and not info["similar"]
                and not np.isclose(info["high"], info["low"]))
    north = _northern(timezone)
    items = []

    if meter == "electricity":
        if seasonal and north and "july" in peak:
            items += ["Review cooling and HVAC operating schedules against actual occupancy hours.",
                      "Check thermostat set points and after-hours or weekend cooling operation.",
                      "Inspect the condition and maintenance records of filters, coils, fans and pumps."]
        if seasonal and north and "jan" in peak:
            items += ["Check whether electric heaters, heat pumps or heating circulation pumps are in use, and their schedules.",
                      "Review lighting operating hours and controls."]
        if seasonal and ("april" in peak or "oct" in peak):
            items += ["Check whether heating and cooling run at the same time during mild weather.",
                      "Compare the week's occupancy and events with HVAC and lighting schedules."]
        if seasonal and not north:
            items += ["Confirm the local weather in the peak sample week, then review HVAC schedules and set points."]
        if not seasonal:
            items += ["Review the continuous base load: night-time and weekend consumption.",
                      "Check equipment, ventilation and lighting that run without a schedule."]
        items += ["List major electrical loads (IT rooms, laboratory equipment, motors) and their operating hours."]
    elif meter == "gas":
        items += ["Identify which equipment in the building actually consumes gas (for example boilers, water heaters, kitchen or laboratory equipment).",
                  "Review the operating schedules of that equipment for the peak period."]
        if seasonal and north and ("jan" in peak):
            items += ["Check heating schedules, set points and holiday or night setback settings.",
                      "Review boiler service records and the condition of accessible pipe insulation."]
        elif seasonal and north and "july" in peak:
            items += ["Check why gas-consuming equipment operates in summer: domestic hot water, reheat systems or process loads."]
        elif seasonal:
            items += ["Compare heating and hot-water settings with weather and occupancy during the peak week."]
        else:
            items += ["Review the steady gas demand, including hot-water recirculation and standby operation."]
        items += ["Have a certified technician carry out any inspection of gas appliances or pipework."]
    else:  # solar
        items += ["Confirm what the solar meter records (generation, export or net value) before interpreting it.",
                  "Compare the readings with inverter logs for the same weeks.",
                  "Visually check panels for soiling or shading, following site safety rules.",
                  "Check inverter status history and the meter's communication records."]
        if info["zeros"]:
            items += ["Verify whether the zero periods are real zero output or missing data."]

    items += ["Confirm meter calibration and data completeness for the compared weeks."]
    if seasonal and "jan" in peak + info["trough"]:
        items += ["Note that 1-7 January may include holidays; check the academic calendar before comparing."]
    return items


def action_plan(info, timezone):
    name = info["name"].lower()
    peak = _periods(info["peak"])
    baseline = f"{info['high']:,.1f} kWh/day ({peak} 2016 sample week)"
    inspect = checklist(info, timezone)

    if info["meter"] == "solar":
        action = ("Verify the solar data against inverter records. If a verified problem is found "
                  "on site, plan maintenance and record the date it was completed.")
        follow = (f"Record average daily solar kWh for the first seven days of {peak} after any action "
                  f"and compare with {baseline}. Account for sunlight and weather differences.")
    else:
        if len(info["valid"]) < 2:
            action = (f"First collect {name} readings for more periods; one sample week is not "
                      "enough to choose a corrective measure.")
        elif info["similar"] or np.isclose(info["high"], info["low"]):
            action = (f"Start with a base-load walk-through for {name}. Change schedules or settings "
                      "only where the inspection confirms operation that is not needed.")
        else:
            action = (f"Begin the inspection with {name} use around {peak}. Where unnecessary "
                      "operation is confirmed on site, adjust schedules or set points and record "
                      "what changed and when.")
        follow = (f"Measure average daily {name} kWh for the first seven days of {peak} after the "
                  f"action and compare with {baseline}. Also record weather, occupancy and operating "
                  "hours, because they affect the comparison.")
    return {
        "Observed pattern": describe_meter(info),
        "Recommended technical inspection": " ".join(inspect[:2]),
        "Suggested action": action,
        "Follow-up measurement": follow,
    }


def diagnose(row):
    """Full diagnosis of one building (a row of buildings.csv)."""
    meters = {m: analyze_meter(row, m) for m in core.METERS}
    usable = [i for i in meters.values() if i["usable"]]
    result = {
        "meters": meters, "leading": None, "plan": None, "checklist": [], "headline": "",
        "warnings": [w for i in meters.values() for w in data_warnings(i)],
    }
    if not usable:
        result["headline"] = ("No usable meter readings are available for this building, so no "
                              "consumption pattern or action plan can be derived.")
        return result

    lead = max(usable, key=lambda i: i["high"])
    tied = [i["name"] for i in usable if np.isclose(i["high"], lead["high"])]
    result["leading"] = lead
    result["plan"] = action_plan(lead, row.get("timezone", ""))
    result["checklist"] = checklist(lead, row.get("timezone", ""))
    head = (f"{lead['name']} has the highest recorded reading: {lead['high']:,.1f} kWh/day in "
            f"the {_periods(lead['peak'])} sample week.")
    if len(tied) > 1:
        head += f" The same maximum appears for: {', '.join(tied)}."
    if len(usable) == 1:
        head += " It is the only meter type with usable readings."
    if lead["meter"] == "solar":
        head += " Solar readings are normally generation, not building consumption."
    result["headline"] = head
    return result


# ----------------------------------------------------------------------------
# Presentation helpers
# ----------------------------------------------------------------------------
def summary_table(result):
    rows = []
    for info in result["meters"].values():
        r = {"Meter": info["name"]}
        for month, label in PERIODS.items():
            v = info["values"][month]
            r[label] = "No data" if v is None else f"{v:,.1f}"
        r["Peak period"] = _periods(info["peak"]) if info["usable"] else "-"
        r["Lowest to highest"] = "N/A" if info["pct"] is None else f"+{info['pct']:,.1f}%"
        rows.append(r)
    return pd.DataFrame(rows)


def fig_diagnosis(result):
    """One panel per meter with usable data (separate scales). None if no data."""
    usable = [i for i in result["meters"].values() if i["usable"]]
    if not usable:
        return None
    fig, axes = plt.subplots(1, len(usable), figsize=(9, 3), squeeze=False)
    x = np.arange(len(core.MONTHS))
    for ax, info in zip(axes[0], usable):
        heights = [info["valid"].get(m, 0.0) for m in core.MONTHS]
        bars = ax.bar(x, heights, color=METER_COLORS[info["meter"]], width=0.65)
        for bar, m in zip(bars, core.MONTHS):
            if m in info["peak"]:
                bar.set_edgecolor("#191919")
                bar.set_linewidth(2)
            if m not in info["valid"]:
                ax.text(bar.get_x() + bar.get_width() / 2, 0, "n/a", ha="center",
                        va="bottom", fontsize=8)
        ax.set_xticks(x, ["Jan", "Apr", "Jul", "Oct"])
        ax.set_ylim(0, info["high"] * 1.15)
        ax.set_title(info["name"])
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Average kWh per day")
    fig.tight_layout()
    plt.close(fig)
    return fig


# ----------------------------------------------------------------------------
# PDF report
# ----------------------------------------------------------------------------
def build_pdf(row, result, probabilities=None):
    """Return the diagnosis report for one building as PDF bytes."""
    styles = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=styles["BodyText"], fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10)
    h2 = styles["Heading2"]
    width = A4[0] - 36 * mm

    def P(text, style=body):
        return Paragraph(escape(str(text)), style)

    def table(data, widths, style=small):
        t = Table([[P(c, style) for c in r] for r in data], colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f1fc")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        return t

    def text_of(col):
        v = row.get(col)
        return "Not available" if pd.isna(v) else str(v)

    def number_of(col, fmt):
        v = pd.to_numeric(row.get(col), errors="coerce")
        return fmt.format(v) if np.isfinite(v) else "Not available"

    label = pd.to_numeric(row.get("isEfficient"), errors="coerce")
    story = [
        Paragraph("Building Energy Diagnosis and Action Plan", styles["Title"]),
        P(f"Building: {text_of('building_id')}    |    Report date: {date.today():%d %B %Y}"),
        Spacer(1, 6),
        Paragraph("Building information", h2),
        table([["Field", "Value"],
               ["Use", f"{text_of('primaryspaceusage')} / {text_of('sub_primaryspaceusage')}"],
               ["Size", number_of("sqft", "{:,.0f} sq ft")],
               ["Timezone", text_of("timezone")],
               ["Estimated 2017 source EUI", number_of("source_eui_est", "{:.1f}")],
               ["Actual label", core.LABELS[int(label)] if np.isfinite(label) else "Not available"]],
              [55 * mm, width - 55 * mm]),
    ]
    if probabilities:
        rows = [["Model", "Prediction", "P(efficient)"]]
        for name, p in probabilities.items():
            if np.isfinite(p):
                rows.append([name, core.LABELS[int(p > 0.5)], f"{p:.1%}"])
            else:
                rows.append([name, "Not available", "No valid probability"])
        story += [Paragraph("ML classification results", h2),
                  table(rows, [75 * mm, 50 * mm, width - 125 * mm])]

    summary = summary_table(result)
    story += [Paragraph("Meter readings (average kWh per day)", h2), P(DATA_NOTE, small),
              Spacer(1, 4),
              table([list(summary.columns)] + summary.values.tolist(), [width / 7] * 7)]
    fig = fig_diagnosis(result)
    if fig is not None:
        png = io.BytesIO()
        fig.savefig(png, format="png", dpi=160)
        png.seek(0)
        story += [Spacer(1, 6), Image(png, width=width, height=width / 3)]

    story += [Paragraph("Energy diagnosis", h2), P(result["headline"])]
    for info in result["meters"].values():
        story.append(P("- " + describe_meter(info)))
    if result["warnings"]:
        story.append(Paragraph("Data quality notes", h2))
        story += [P("- " + w) for w in result["warnings"]]

    if result["plan"]:
        story += [Paragraph("Action plan", h2),
                  table([["Item", "Detail"]] + [[k, v] for k, v in result["plan"].items()],
                        [45 * mm, width - 45 * mm], body),
                  Paragraph("Technical inspection checklist", h2)]
        story += [P("[   ]  " + item) for item in result["checklist"]]
        follow = table([["Record", "To be completed by facility staff"],
                        ["Inspection date and inspector", " "],
                        ["Findings confirmed on site", " "],
                        ["Action taken and date", " "],
                        ["Follow-up average kWh/day and dates", " "],
                        ["Weather / occupancy remarks", " "]],
                       [65 * mm, width - 65 * mm], body)
        story.append(KeepTogether([Paragraph("Follow-up record", h2), follow]))
    story += [Spacer(1, 10), P(DISCLAIMER, small)]

    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                      topMargin=15 * mm, bottomMargin=15 * mm,
                      title=f"Energy diagnosis - {text_of('building_id')}").build(story)
    return out.getvalue()
