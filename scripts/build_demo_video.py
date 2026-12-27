"""Build docs/sentinelgraph-demo.mp4 (max 120 s).

Walkthrough frames show real offline CLI output captured at build time
(champion attack sample, champion benign sample, explicit challenger).
Narration is synthesised TTS (edge-tts) when available and labelled on
the title frame; otherwise the video is silent with captions and the
script in docs/demo-video-script.md is the voiceover text.
Requires: Pillow, ffmpeg. Optional: edge-tts.
"""
import asyncio
import subprocess
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/sentinelgraph-demo.mp4"
TMP = Path("/tmp/sentinelgraph_video")
TMP.mkdir(parents=True, exist_ok=True)
BG, INK, MOSS, CLAY, MUTED = (246, 241, 229), (46, 42, 32), (93, 125, 58), (181, 80, 46), (109, 122, 82)
W, H = 1280, 720


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for base in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/"):
        p = Path(base) / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def mono(size):
    p = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    return ImageFont.truetype(str(p), size) if p.exists() else font(size)


def run_cli(args):
    cmd = [sys.executable, "scripts/sentinel_cli.py", *args]
    env = {"PYTHONPATH": ".", "PATH": "/usr/bin:/bin"}
    import os
    env.update({k: v for k, v in os.environ.items() if k in ("HOME", "LANG")})
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env, timeout=300)
    if r.returncode != 0:
        raise SystemExit(f"CLI failed: {cmd}\n{r.stderr[-2000:]}")
    return r.stdout.strip()


def frame(idx, title, body_lines, caption, code=False):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 10], fill=MOSS)
    d.text((60, 45), title, font=font(40, True), fill=INK)
    y = 140
    f = mono(21) if code else font(27)
    for line in body_lines:
        for wrapped in textwrap.wrap(line, 62 if code else 68) or [""]:
            d.text((60, y), wrapped, font=f, fill=INK)
            y += 34 if code else 42
        y += 10
    d.rectangle([0, H - 92, W, H], fill=(46, 42, 32))
    cy = H - 82
    for wrapped in textwrap.wrap(caption, 95)[:2]:
        d.text((40, cy), wrapped, font=font(22), fill=BG)
        cy += 32
    path = TMP / f"frame{idx}.png"
    img.save(path)
    return path


async def tts(text, path):
    import edge_tts
    await edge_tts.Communicate(text, "en-IN-NeerjaNeural", rate="+4%").save(str(path))


def main():
    attack = run_cli(["samples/dashboard_attack_true_positive.csv", "--format", "text"])
    benign = run_cli(["samples/dashboard_benign_true_negative.csv", "--format", "text"])
    challenger = run_cli(["samples/dashboard_attack_true_positive.csv", "--format", "text",
                          "--model", "probabilistic_gru_transition"])
    scenes = [
        ("SentinelGraph",
         ["Forecasting network attack risk from traffic state,",
          "30 to 300 seconds ahead. SIH PS 26153.",
          "",
          "Silent captioned walkthrough; narration script in",
          "docs/demo-video-script.md. Predictions shown are",
          "real offline CLI output captured for this video."],
         "SentinelGraph forecasts sustained attack risk thirty to three hundred seconds ahead, with evidence attached."),
        ("Architecture",
         ["PCAP / flow CSV / Zeek / live packets",
          "  -> 30-second states: 24 flow + 24 host features",
          "  -> 10-state history -> SentinelNet champion (default)",
          "  -> risk at 30/60/120/300 s + top drivers",
          "     + MITRE candidate with abstention",
          "",
          "Packet block evaluated, not a serving input."],
         "Traffic becomes thirty second states. Ten states feed SentinelNet, the serving champion. Research candidates never run by default."),
        ("Offline inference: attack sample",
         ["$ sentinel_cli.py dashboard_attack_true_positive.csv", ""] + attack.splitlines(),
         "Real champion output on the attack sample: risk zero point eight three seven at thirty seconds, window flagged, top driver shown."),
        ("Offline inference: benign sample",
         ["$ sentinel_cli.py dashboard_benign_true_negative.csv", ""] + benign.splitlines(),
         "The benign sample scores zero point zero five eight and is not flagged. Same model, same contract."),
        ("Research challenger, shown separately",
         ["$ sentinel_cli.py ... --model probabilistic_gru_transition", ""] + challenger.splitlines(),
         "The probabilistic GRU challenger runs only when explicitly selected. Its verdict is inconclusive, and it is not promoted."),
        ("Results and gates",
         ["Champion final test run: F1 0.707, ROC 0.832, ECE 0.143",
          "Onsets 0 of 5. Early warning not demonstrated.",
          "",
          "Residual dynamics: +8.0% fresh-data, CI [+6.4%, +8.8%] PASS",
          "Generated-state risk: FAIL    Packet value: FAIL (bound)",
          "Reliability: PASS             No promotion."],
         "Dynamics passed on fresh data. Generated state risk and packet value failed their gates. Negative results stay visible."),
        ("Limits and close",
         ["Sustained-risk forecasting only.",
          "No MITRE stage accuracy. Scores are not calibrated",
          "probabilities. No enterprise deployment claim.",
          "",
          "github.com/adharsh0713/sentinel-graph",
          "85 ADRs. Every claim traceable to a report."],
         "Claims stay inside the evidence. Source, architecture document, slides and this demo form the submission package."),
    ]
    clips = []
    for i, (title, body, caption) in enumerate(scenes):
        img = frame(i, title, body, caption, code=i in (2, 3, 4))
        audio = TMP / f"audio{i}.mp3"
        narrated = False
        try:
            asyncio.run(tts(caption, audio))
            narrated = audio.exists() and audio.stat().st_size > 1000
        except Exception as exc:  # silent fallback, captions carry narration
            print(f"TTS unavailable scene {i}: {exc}")
        clip = TMP / f"clip{i}.mp4"
        if narrated:
            subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", str(img), "-i", str(audio),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                            "-shortest", "-r", "24", str(clip)],
                           check=True, capture_output=True)
        else:
            dur = max(9.0, len(caption.split()) / 1.7)
            subprocess.run(["ffmpeg", "-y", "-loop", "1", "-i", str(img), "-f", "lavfi",
                            "-i", "anullsrc=r=44100:cl=stereo", "-t", str(dur),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                            "-r", "24", str(clip)], check=True, capture_output=True)
        clips.append(clip)
        print("scene", i, "narrated" if narrated else "silent")
    listing = TMP / "list.txt"
    listing.write_text("".join(f"file '{c}'\n" for c in clips))
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", str(OUT)], check=True, capture_output=True)
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(OUT)], capture_output=True, text=True).stdout.strip()
    print("wrote", OUT, "duration", dur)
    if float(dur) > 120:
        raise SystemExit("video exceeds 120 seconds")


if __name__ == "__main__":
    main()
