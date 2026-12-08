"""Generate report figures, a local HTML results report, and an optional MP4 demo.

Usage:
    python make_assets.py           # figures + HTML report
    python make_assets.py --video   # additionally render the 33-second MP4 demo
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
PAPER = "#F5F1E8"
INK = "#202826"
TEAL = "#194C45"
TEAL_LIGHT = "#DDEAE5"
ORANGE = "#D66B43"
ORANGE_LIGHT = "#F7E2D6"
MUTED = "#7D827D"
GRID = "#D7D2C7"
WHITE = "#FFFFFF"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
PERIODS = ["09:00–11:00", "11:00–13:00", "14:00–16:00", "16:00–18:00"]


def load_data():
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    with (OUT / "convergence.csv").open(encoding="utf-8") as handle:
        convergence = list(csv.DictReader(handle))
    with (OUT / "best_timetable.csv").open(encoding="utf-8-sig") as handle:
        timetable = list(csv.DictReader(handle))
    return metrics, convergence, timetable


def make_convergence(convergence):
    generation = [int(row["generation"]) for row in convergence]
    ga = [float(row["ga_mean_best_cost"]) for row in convergence]
    random = [float(row["random_mean_best_cost"]) for row in convergence]
    fig, ax = plt.subplots(figsize=(10.8, 5.8), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    ax.plot(generation, ga, color=TEAL, linewidth=3, label="Genetic algorithm")
    ax.plot(generation, random, color="#92968F", linewidth=2, label="Random search")
    ax.set_yscale("log")
    ax.set_xlim(0, 250)
    ax.set_ylim(5, 30000)
    ax.set_xlabel("Generation (equal evaluation blocks for random search)", fontsize=11, color=INK)
    ax.set_ylabel("Mean best-so-far penalty · log scale", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(frameon=False, loc="upper right", fontsize=11)
    ax.annotate("8.5 · zero hard violations", xy=(250, ga[-1]), xytext=(125, 13),
                color=TEAL, fontsize=11, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=TEAL, linewidth=1.2))
    ax.annotate("7.23 mean hard violations remain", xy=(250, random[-1]), xytext=(88, 1400),
                color="#666B66", fontsize=10,
                arrowprops=dict(arrowstyle="-", color="#92968F", linewidth=1))
    fig.tight_layout()
    fig.savefig(OUT / "convergence.png", dpi=200, facecolor=PAPER)
    plt.close(fig)


def make_timetable(timetable):
    by_slot = defaultdict(list)
    for row in timetable:
        by_slot[int(row["slot"])].append(row)
    fig, ax = plt.subplots(figsize=(14, 7.6), facecolor=PAPER)
    ax.set_facecolor(PAPER)
    ax.set_xlim(0, 5)
    ax.set_ylim(4, -0.55)
    ax.set_xticks([i + 0.5 for i in range(5)], DAYS, fontsize=12, fontweight="bold", color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(4)], PERIODS, fontsize=11, color=INK)
    ax.tick_params(length=0, pad=12)
    for side in ax.spines.values():
        side.set_visible(False)
    for day in range(5):
        for period in range(4):
            slot = day * 4 + period
            x, y = day, period
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=WHITE, edgecolor=GRID, linewidth=1))
            entries = sorted(by_slot[slot], key=lambda row: row["room"])
            if not entries:
                continue
            height = 1 / len(entries)
            for index, row in enumerate(entries):
                top = y + index * height
                fill = TEAL_LIGHT if row["room_type"] == "lecture" else ORANGE_LIGHT
                ax.add_patch(Rectangle((x + 0.025, top + 0.025), 0.95, height - 0.05,
                                       facecolor=fill, edgecolor="none"))
                ax.text(x + 0.07, top + height * 0.31, f"{row['course']}  ·  {row['group']}",
                        ha="left", va="center", fontsize=9.5, fontweight="bold", color=INK)
                ax.text(x + 0.07, top + height * 0.70, f"{row['room']}  |  {row['lecturer']}",
                        ha="left", va="center", fontsize=8.2, color="#4D5753")
    ax.text(0, -0.47, "OPTIMIZED MASTER TIMETABLE · SEED 117", fontsize=12,
            fontweight="bold", color=TEAL, ha="left", va="center")
    ax.text(5, -0.47, "Lecture · teal     Laboratory · orange", fontsize=10,
            color=MUTED, ha="right", va="center")
    fig.subplots_adjust(left=0.12, right=0.99, top=0.90, bottom=0.02)
    fig.savefig(OUT / "timetable.png", dpi=200, facecolor=PAPER)
    plt.close(fig)


def make_html(metrics):
    ga = metrics["ga"]
    random = metrics["random_search"]
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoSched — Measured Results</title>
<style>
body{{margin:0;background:{PAPER};color:{INK};font-family:Arial,sans-serif}}main{{max-width:1180px;margin:auto;padding:38px}}
h1{{font-size:42px;margin:4px 0}}h2{{margin-top:34px;color:{TEAL}}}p{{line-height:1.5}}.label{{font-size:12px;letter-spacing:2px;color:{ORANGE};font-weight:bold}}
.metrics{{display:flex;gap:36px;border-top:2px solid {TEAL};border-bottom:1px solid {GRID};padding:22px 0;margin:25px 0}}
.metric{{font-size:34px;font-weight:bold}}.metric small{{display:block;font-size:12px;font-weight:normal;color:{MUTED};margin-top:6px}}
img{{width:100%;height:auto;border:1px solid {GRID};margin:10px 0}}code{{background:#e8e3d9;padding:3px 6px}}
table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:10px;border-bottom:1px solid {GRID}}}th{{color:{TEAL}}}
</style></head><body><main><div class="label">AUTOSCHED · GENERATED RESULTS REPORT</div>
<h1>Automated university timetabling</h1><p>Genetic algorithm · 19 course events · 4 rooms · 20 timeslots · synthetic teaching instance</p>
<div class="metrics"><div class="metric">{ga['success_rate_percent']:.0f}%<small>GA feasible runs · 30 seeds</small></div>
<div class="metric">{ga['median_runtime_seconds']:.2f} s<small>median GA runtime</small></div>
<div class="metric">{ga['mean_final_hard_violations']:.0f}<small>mean final GA hard violations</small></div>
<div class="metric">{random['mean_final_hard_violations']:.2f}<small>random-search hard violations</small></div></div>
<h2>Convergence evidence</h2><img src="convergence.png" alt="GA and random-search convergence chart">
<h2>Optimized timetable</h2><img src="timetable.png" alt="Optimized weekly master timetable">
<h2>Experiment basis</h2><table><tr><th>Setting</th><th>Value</th></tr>
<tr><td>Population / generations</td><td>80 / 250</td></tr><tr><td>Evaluation budget</td><td>20,080 per method per run</td></tr>
<tr><td>Selection / crossover / mutation</td><td>3-way tournament / 0.85 / 0.04 per gene</td></tr>
<tr><td>Representative result</td><td>0 hard violations; soft penalty 8.5</td></tr></table>
<p>Source files: <code>best_timetable.csv</code>, <code>metrics.json</code>, <code>run_results.csv</code>, and <code>convergence.csv</code>.</p>
</main></body></html>"""
    (OUT / "index.html").write_text(html, encoding="utf-8")


def font(size: int, bold: bool = False, mono: bool = False):
    name = "consola.ttf" if mono else ("arialbd.ttf" if bold else "arial.ttf")
    candidates = [Path("C:/Windows/Fonts") / name, Path("/usr/share/fonts/truetype") / name]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default(size=size)


def fit_image(canvas, image_path, box):
    image = Image.open(image_path).convert("RGB")
    x, y, w, h = box
    image.thumbnail((w, h), Image.Resampling.LANCZOS)
    px = x + (w - image.width) // 2
    py = y + (h - image.height) // 2
    canvas.paste(image, (px, py))


def base_frame(title, subtitle=""):
    image = Image.new("RGB", (1280, 720), PAPER)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 18, 720), fill=TEAL)
    draw.text((58, 38), "AUTOSCHED  /  GENETIC ALGORITHM DEMO", font=font(17, True), fill=ORANGE)
    draw.text((58, 79), title, font=font(39, True), fill=INK)
    if subtitle:
        draw.text((60, 133), subtitle, font=font(20), fill=MUTED)
    draw.line((58, 680, 1220, 680), fill=GRID, width=2)
    draw.text((58, 690), "Measured output · synthetic teaching instance · seed 117", font=font(13), fill=MUTED)
    return image, draw


def render_demo(metrics):
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise SystemExit("Install imageio-ffmpeg or run with PYTHONPATH pointing to the supplied video tools") from exc
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x720", "-r", "10", "-i", "-", "-an", "-vcodec", "libx264",
               "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(OUT / "AutoSched_Demo.mp4")]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    history = metrics["representative_history"]
    hard_history = metrics["representative_hard_history"]
    soft_history = metrics["representative_soft_history"]
    ga = metrics["ga"]
    random = metrics["random_search"]
    for frame_index in range(330):
        t = frame_index / 10
        if t < 3:
            image, draw = base_frame("From course constraints to a conflict-free timetable")
            draw.text((60, 235), "19", font=font(92, True), fill=TEAL)
            draw.text((60, 340), "COURSE EVENTS", font=font(18, True), fill=MUTED)
            draw.text((315, 235), "20", font=font(92, True), fill=TEAL)
            draw.text((315, 340), "TIMESLOTS", font=font(18, True), fill=MUTED)
            draw.text((570, 235), "4", font=font(92, True), fill=TEAL)
            draw.text((570, 340), "ROOMS", font=font(18, True), fill=MUTED)
            for row in range(4):
                for col in range(5):
                    x, y = 845 + col * 64, 220 + row * 68
                    fill = TEAL_LIGHT if (row + col) % 3 else ORANGE_LIGHT
                    draw.rectangle((x, y, x + 52, y + 54), fill=fill, outline=GRID)
            draw.text((60, 485), "Selection  →  Crossover  →  Mutation  →  Evaluation", font=font(28, True), fill=INK)
            draw.text((60, 545), "A 33-second animated demonstration using actual run outputs", font=font(20), fill=MUTED)
        elif t < 8:
            image, draw = base_frame("1. Define the scheduling instance", "Inputs and constraints are explicit and machine-readable")
            draw.text((65, 200), "INPUT", font=font(18, True), fill=TEAL)
            input_lines = ["19 course events", "6 student groups · 4 lecturers", "4 rooms · lecture or laboratory", "5 days × 4 periods", "Room capacities and lecturer availability"]
            for i, line in enumerate(input_lines):
                draw.text((65, 245 + i * 52), f"—  {line}", font=font(23), fill=INK)
            draw.line((625, 200, 625, 620), fill=GRID, width=2)
            draw.text((675, 200), "OBJECTIVE", font=font(18, True), fill=TEAL)
            draw.text((675, 250), "Hard constraints", font=font(25, True), fill=INK)
            draw.text((675, 292), " clashes · capacity · room type · availability", font=font(20), fill=MUTED)
            draw.text((675, 365), "Soft constraints", font=font(25, True), fill=INK)
            draw.text((675, 407), " late classes · daily load · seat waste", font=font(20), fill=MUTED)
            draw.rectangle((65, 565, 1175, 630), fill=INK)
            draw.text((85, 582), "python autosched.py --seed 117 --output outputs", font=font(22, mono=True), fill=WHITE)
        elif t < 18:
            progress = min(1.0, (t - 8) / 9.0)
            index = min(250, int(progress * 250))
            image, draw = base_frame("2. Evolve the population", "The best-so-far penalty falls as feasible assignments are discovered")
            x0, y0, cw, ch = 80, 205, 745, 365
            draw.rectangle((x0, y0, x0 + cw, y0 + ch), fill=WHITE)
            for value in (1, 10, 100, 1000, 10000):
                yy = y0 + ch - (math.log10(value) / 4.2) * ch
                draw.line((x0, yy, x0 + cw, yy), fill=GRID, width=1)
                draw.text((x0 - 58, yy - 10), str(value), font=font(13), fill=MUTED)
            points = []
            for i in range(index + 1):
                xx = x0 + (i / 250) * cw
                yy = y0 + ch - (math.log10(max(1, history[i])) / 4.2) * ch
                points.append((xx, yy))
            if len(points) > 1:
                draw.line(points, fill=TEAL, width=5, joint="curve")
            draw.text((x0, y0 + ch + 20), "0 generations", font=font(14), fill=MUTED)
            draw.text((x0 + cw - 115, y0 + ch + 20), "250 generations", font=font(14), fill=MUTED)
            draw.text((885, 215), "GENERATION", font=font(15, True), fill=MUTED)
            draw.text((885, 245), str(index), font=font(52, True), fill=INK)
            draw.text((885, 335), "HARD VIOLATIONS", font=font(15, True), fill=MUTED)
            draw.text((885, 365), str(hard_history[index]), font=font(52, True), fill=ORANGE if hard_history[index] else TEAL)
            draw.text((885, 455), "SOFT PENALTY", font=font(15, True), fill=MUTED)
            draw.text((885, 485), f"{soft_history[index]:.1f}", font=font(52, True), fill=INK)
            draw.text((80, 625), "Cost = 1000 × hard violations + soft penalty", font=font(20, True), fill=TEAL)
        elif t < 26:
            image, draw = base_frame("3. Export the optimized master timetable", "Every course appears exactly once; all hard-constraint checks pass")
            fit_image(image, OUT / "timetable.png", (50, 165, 1170, 485))
        else:
            image, draw = base_frame("4. Review the measured result", "The same configuration was repeated over 30 independent seeds")
            stats = [(f"{ga['success_rate_percent']:.0f}%", "GA feasible-run rate"),
                     (f"{ga['median_runtime_seconds']:.2f} s", "median GA runtime"),
                     ("0", "final hard violations"),
                     (f"{random['mean_final_hard_violations']:.2f}", "random-search hard violations")]
            for i, (value, label) in enumerate(stats):
                x = 65 + (i % 2) * 580
                y = 205 + (i // 2) * 165
                draw.text((x, y), value, font=font(62, True), fill=TEAL if i < 3 else ORANGE)
                draw.text((x, y + 80), label, font=font(20), fill=MUTED)
            draw.line((65, 545, 1170, 545), fill=GRID, width=2)
            draw.text((65, 575), "EXPORTED", font=font(16, True), fill=ORANGE)
            draw.text((210, 570), "best_timetable.csv   ·   metrics.json   ·   run_results.csv", font=font(21, mono=True), fill=INK)
            draw.text((210, 615), "Ready for human review and institutional data integration", font=font(19), fill=MUTED)
        process.stdin.write(image.tobytes())
    process.stdin.close()
    code = process.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg exited with status {code}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    metrics, convergence, timetable = load_data()
    make_convergence(convergence)
    make_timetable(timetable)
    make_html(metrics)
    print("Created convergence.png, timetable.png, and index.html")
    if args.video:
        render_demo(metrics)
        print("Created AutoSched_Demo.mp4")


if __name__ == "__main__":
    main()
