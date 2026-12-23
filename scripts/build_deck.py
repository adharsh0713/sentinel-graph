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
        p.text, p.font.size, p.font.bold = f"{value:.3f}", Pt(16), True
        p.font.color.rgb = INK
        y += 0.72


# 1 Title / problem
s = slide("SentinelGraph", "Forecasting network attack risk from traffic state, 30 to 300 seconds ahead")
bullets(s, [
    "Static classifiers label flows in isolation and discard how an attack unfolds over time.",
    "SentinelGraph learns network state evolution and forecasts sustained attack risk, with explanations.",
    "Honest scope: sustained-risk forecasting. Early warning tested, not demonstrated; precursor test negative.",
    "Offline demo, live ingestion, registry with gated promotion. One surface, no theatre.",
])

# 2 Data and state
s = slide("Data and state representation", "CSE-CIC-IDS2018, 10 days, chronological 5/2/3 split, unseen test families")
bullets(s, [
    "30-second states, 10-state history. Aggregate stream: 24 flow features per state.",
    "Host stream: 24 PCAP host features plus coverage mask. Labels, IPs, ports never inputs.",
    "Found and fixed a 12-hour timestamp flaw in the published CSVs before canonical results.",
    "Packet block built over 353 GiB of captures: documented negative result, retained for evasion analysis.",
    "Persistence baseline reported everywhere. Copying the last window is the trap to beat.",
])

# 3 Stage and cross-dataset bounds (replaces the generic models slide;
# champion/challenger detail lives on slide 4 and in the architecture doc)
s = slide("Transfer tests: stage and cross-dataset",
          "Real bars, labelled metrics. Bounds, not claims (ADR-0067, ADR-0069, ADR-0071)")
bars(s, [
    ("Stage accuracy k=2: rollout head", 0.181, CLAY),
    ("Stage accuracy k=2: persistence", 0.894, MOSS),
    ("CSE-CIC to external DDoS: ROC", 0.660, OCHRE),
    ("External to CSE-CIC: ROC", 0.621, OCHRE),
    ("Zero-shot F1 on external DDoS", 0.000, CLAY),
    ("F1 after 1 labelled local day", 0.265, MOSS),
], top=1.95, maxv=1.0)
bullets(s, [
    "Stage progression is consistency-only. Ranking transfers weakly; the operating point needs local labels.",
], top=6.35, size=17)

# 4 Results
s = slide("Results, stated plainly", "Test F1, mean over horizons. Final locked run: champion 0.707, ROC 0.832, ECE 0.143")
bars(s, [
    ("GRU + host, full coverage", 0.757, MOSS),
    ("SentinelNet, full coverage", 0.739, MOSS),
    ("Champion SentinelNet", 0.707, OCHRE),
    ("Temporal GNN, full coverage", 0.134, CLAY),
    ("Logistic regression, val-FPR rule", 0.012, CLAY),
])
bullets(s, [
    "Onsets: champion 0 of 5 in the final run, chance-level by simulation. Early warning not claimed.",
], top=5.9, size=17)

# 5 Limits and system
s = slide("Limits, and what ships", "The negative results are part of the deliverable")
bullets(s, [
    "Precursor test negative and placebo-invalidated: no established signal before onset at 60 s or more.",
    "Cross-dataset transfer is asymmetric; adaptive calibration failed its pre-registered rule.",
    "A new network needs labelled local data for threshold and calibration. No generalisation claim beyond the bounds.",
    "Explainability: gradient-times-input and rollout-change attribution, labelled, never SHAP. MITRE abstains.",
    "Ships: console, offline CLI for PCAP and CSV, registry, shadow scoring, rollback, RBAC, audit, ops metrics.",
])

out = ROOT / "docs/sentinelgraph-deck.pptx"
prs.save(out)
print("wrote", out, len(prs.slides.__iter__.__self__._sldIdLst), "slides")
