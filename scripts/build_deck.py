"""Build the 5-slide SentinelGraph deck (docs/sentinelgraph-deck.pptx).

Professional academic style, light background, real result numbers only.
Requires python-pptx (pip install python-pptx). No long dashes in copy.
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
BG = RGBColor(0xF6, 0xF1, 0xE5)
INK = RGBColor(0x2E, 0x2A, 0x20)
MOSS = RGBColor(0x5D, 0x7D, 0x3A)
CLAY = RGBColor(0xB5, 0x50, 0x2E)
OCHRE = RGBColor(0xB9, 0x7E, 0x1E)
MUTED = RGBColor(0x6D, 0x7A, 0x52)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide(title, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    tx = s.shapes.add_textbox(Inches(0.6), Inches(0.4), Inches(12), Inches(0.8))
    p = tx.text_frame.paragraphs[0]
    p.text, p.font.size, p.font.bold, p.font.color.rgb = title, Pt(34), True, INK
    if subtitle:
        tx = s.shapes.add_textbox(Inches(0.6), Inches(1.15), Inches(12), Inches(0.5))
        p = tx.text_frame.paragraphs[0]
        p.text, p.font.size, p.font.color.rgb = subtitle, Pt(17), MUTED
    return s


def bullets(s, items, top=1.9, size=20):
    tx = s.shapes.add_textbox(Inches(0.7), Inches(top), Inches(11.9), Inches(5))
    tf = tx.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text, p.font.size, p.font.color.rgb = item, Pt(size), INK
        p.space_after = Pt(14)


def bars(s, rows, top=2.0, maxv=0.85):
    """rows: (label, value, colour). Real numbers, labelled."""
    y = top
    for label, value, colour in rows:
        tx = s.shapes.add_textbox(Inches(0.7), Inches(y), Inches(4.6), Inches(0.4))
        p = tx.text_frame.paragraphs[0]
        p.text, p.font.size, p.font.color.rgb = label, Pt(16), INK
        shape = s.shapes.add_shape(1, Inches(5.4), Inches(y + 0.03),
                                   Inches(6.4 * value / maxv), Inches(0.34))
        shape.fill.solid(); shape.fill.fore_color.rgb = colour
        shape.line.fill.background()
        tx = s.shapes.add_textbox(Inches(5.5 + 6.4 * value / maxv), Inches(y),
                                  Inches(1), Inches(0.4))
        p = tx.text_frame.paragraphs[0]
        p.text, p.font.size, p.font.bold = (f"{value:.1f}%" if value > 1 else f"{value:.3f}"), Pt(16), True
        p.font.color.rgb = INK
        y += 0.72


# 1 Problem and motivation
s = slide("SentinelGraph: attack risk forecasting",
          "SIH PS 26153. Sustained-risk forecast 30 to 300 seconds ahead, evidence attached")
bullets(s, [
    "Static IDS classifiers label flows in isolation and discard how an attack unfolds over time.",
    "SentinelGraph learns network state evolution and forecasts sustained attack risk per horizon.",
    "The trap: copying the last window scores F1 0.996 on sustained attacks. Persistence is reported beside every result.",
    "Honest scope: early warning was tested and not demonstrated. Onsets 0 of 5, chance-level by simulation.",
    "One console, offline CLI, live provisional ingestion. No demo modes, no hardcoded predictions.",
])

# 2 System architecture
s = slide("System architecture",
          "Default serving is SentinelNet. Research candidates are explicit-selection only, never default")
bullets(s, [
    "Ingest: PCAP, flow CSV, Zeek, or live packets into one 30-second state builder.",
    "State: 24 flow-aggregate features + 24 host-behaviour features + coverage mask. Labels, IPs, ports never inputs.",
    "History: 10 states (5 minutes). Champion: dual-stream delta-GRU attention, 5-seed ensemble.",
    "Output: risk and intensity at 30/60/120/300 s, gradient-times-input drivers, MITRE candidate with abstention.",
    "Packet block (24 features, 353 GiB processed) is not a serving input: no incremental value, ADR-0042/0080.",
    "Registry, shadow scoring, gated promotion, rollback, RBAC, audit log. Not deployed in any enterprise network.",
], size=19)

# 3 Temporal modelling and world-model research
s = slide("Temporal modelling and world-model research",
          "Dynamics validated. Generated-state risk and packet value failed their gates")
bars(s, [
    ("Residual dynamics gain, CSE dev (%)", 9.3, MOSS),
    ("Residual dynamics gain, fresh CIDDS-001 (%)", 8.0, MOSS),
    ("Probabilistic GRU dynamics vs ridge (%)", 0.0, CLAY),
    ("Packet incremental PR-AUC gate needed", 2.0, OCHRE),
], top=1.95, maxv=10.0)
bullets(s, [
    "Ridge-anchored residual dynamics beat ridge AR on transition steps, fresh CI [+6.4%, +8.8%], 7 of 7 days.",
    "CIDDS-001 validates the model form with an adapted schema, not zero-shot weight transfer.",
    "Generated-state risk gate: FAIL. Packet-value gate: FAIL (bound). Reliability: PASS. No promotion.",
], top=5.15, size=17)

# 4 Experimental findings and benchmarks
s = slide("Experimental findings, stated plainly",
          "Final pre-registered test run: champion F1 0.707, ROC 0.832, PR 0.833, ECE 0.143")
bars(s, [
    ("GRU + host, full coverage (challenger)", 0.757, MOSS),
    ("SentinelNet, full coverage (challenger)", 0.739, MOSS),
    ("Champion SentinelNet (serving)", 0.707, OCHRE),
    ("Logistic regression, fixed 0.5 protocol", 0.675, MUTED),
    ("Temporal GNN, full coverage", 0.134, CLAY),
    ("Zero-shot F1, external DDoS", 0.000, CLAY),
], top=1.95, maxv=0.85)
bullets(s, [
    "Per-day champion h1 F1: 0.232 / 0.195 / 0.966. The pooled headline is carried by the botnet day.",
    "Challengers not promoted: same exposed test days, winner scores are upper-bound comparisons.",
], top=6.25, size=16)

# 5 Demonstration, limitations, conclusion
s = slide("Demonstration, limitations, conclusion",
          "The negative results are part of the deliverable")
bullets(s, [
    "Demo: offline CLI on PCAP/CSV, risk timeline, flagged windows, top drivers, model identity shown.",
    "No early warning, no MITRE stage accuracy, scores are not calibrated probabilities.",
    "Transfer bounds: ranking weak, operating point dead zero-shot, calibration needs local labels.",
    "Packet features, stage head, DANN, adaptive calibration: tested, bounded, documented in 85 ADRs.",
    "Conclusion: sustained-risk forecasting that ships, transition dynamics validated, claims kept inside evidence.",
], size=19)

out = ROOT / "docs/sentinelgraph-deck.pptx"
prs.save(out)
print("wrote", out, len(prs.slides.__iter__.__self__._sldIdLst), "slides")
