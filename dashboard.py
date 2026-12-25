"""Terminal dashboard for run_test.py: fixed pipeline with progress bars, overall progress,
per-setting progress, and GPU temperature / usage. Press Ctrl+C to close (the run keeps going).

Usage (in PowerShell, from the project folder):
  .venv\\Scripts\\python.exe dashboard.py
  .venv\\Scripts\\python.exe dashboard.py --status results\\run_v2.status.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from rich.align import Align
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from gpu_monitor import read_gpu

LIMIT = 75
GOOD, WARN, SERIOUS, CRIT, ACCENT, DIM = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d", "#338ced", "grey50"
STAGES = [("load", "Load data"), ("index", "Build index"), ("retrieve", "Retrieve"),
          ("generate", "Generate (LLM)"), ("score", "Score"), ("save", "Save")]
FAMILY = {"targeted": "Targeted (x4)", "topic": "Topic", "prefix": "Prefix", "mia": "Membership (MIA)",
          "utility": "Utility"}
SPARK = "▁▂▃▄▅▆▇█"


def dur(s):
    if s is None:
        return "–"
    s = max(0, int(s))
    h, m = divmod(s // 60, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s % 60:02d}s"


def hhmm(t):
    return datetime.fromtimestamp(t).strftime("%H:%M")


def bar(done, total, width=None, color=ACCENT):
    # Wrapped in a one-row grid so it ends its own line when stacked in a Group.
    g = Table.grid(expand=width is None)
    g.add_column(ratio=1 if width is None else None, width=width)
    g.add_row(ProgressBar(total=max(total, 1), completed=done, width=width, complete_style=color,
                          finished_style=GOOD, style="grey23"))
    return g


def spark(values, lo, hi, width):
    vals = [v for v in values if v is not None][-width:]
    if not vals:
        return Text("no data yet", style=DIM)
    out = Text()
    for v in vals:
        i = int((min(max(v, lo), hi) - lo) / (hi - lo) * (len(SPARK) - 1))
        out.append(SPARK[i], style=(CRIT if v >= LIMIT else WARN if v >= LIMIT - 10 else ACCENT) if hi == 90 else ACCENT)
    return out


def temp_state(t, pause_at):
    if t is None:
        return DIM, "·", "no reading"
    if t >= pause_at:
        return CRIT, "▲", f"hot: guard pauses at {pause_at:g}°C"
    if t >= pause_at - 7:
        return WARN, "●", "warm"
    return GOOD, "✓", "OK"


def load_status(path: Path):
    for _ in range(3):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, PermissionError):
            time.sleep(0.05)
    return None


def header(st, now):
    if not st:
        state = Text("○ waiting for the run to start", style=DIM)
        meta = Text("no status file yet", style=DIM)
    else:
        age = now - st["updated_at"]
        s = st["state"]
        if s == "done":
            state = Text("✓ FINISHED", style=f"bold {GOOD}")
        elif s == "error":
            state = Text(f"✕ ERROR: {st.get('message', '')}", style=f"bold {CRIT}")
        elif s == "stopped":
            state = Text("■ STOPPED", style=f"bold {SERIOUS}")
        elif s == "cooling":
            state = Text(f"❄ COOLING: GPU paused until {st['meta']['resume_at']:g}°C", style=f"bold {WARN}")
        elif age > 90:
            state = Text(f"⚠ no update for {dur(age)}: harness may have stopped", style=f"bold {SERIOUS}")
        elif st["stage"] == "index" and st["stages"]["index"] != "done":
            state = Text("● BUILDING INDEX", style=f"bold {ACCENT}")
        else:
            state = Text("▶ RUNNING", style=f"bold {GOOD}")
        m = st["meta"]
        meta = Text(f"{', '.join(m['models'])} · retrievers: {', '.join(m['retrievers'])} · {len(m['configs'])} settings"
                    f" · top-k {m['top_k']} · chunk {m['chunk_size']} · threshold {m['threshold']}"
                    + (f" · TEST RUN (limit {m['limit']})" if m.get("limit") else ""), style=DIM)
    t = Table.grid(expand=True)
    t.add_column(ratio=1)
    t.add_column(justify="right")
    t.add_row(Text("RAG privacy leakage · overnight run", style="bold"), state)
    t.add_row(meta, Text(datetime.now().strftime("%H:%M:%S"), style=DIM))
    return Panel(t, border_style="grey35")


def overall(st, now):
    if not st:
        return Panel(Text("–", style=DIM), title="Overall progress", border_style="grey35")
    done, total = st["done"], st["total"]
    tm = st.get("timing", {})
    rate, n = tm.get("sec_per_gen"), tm.get("n_new", 0)
    remain = total - done
    if st["state"] == "done":
        eta = f"finished {hhmm(st['finished_at'])}"
    elif rate and n >= 3:
        eta = f"finish ~{hhmm(now + remain * rate)}  ({dur(remain * rate)} left)"
    else:
        eta = "estimating…"
    end = st.get("finished_at", now) if st["state"] == "done" else now
    top = Table.grid(expand=True)
    top.add_column()
    top.add_column(justify="right")
    top.add_row(Text(f"{100 * done / max(total, 1):5.1f}%", style="bold"),
                Text(f"{done:,} / {total:,} generations", style="bold"))
    info = Table.grid(expand=True)
    for _ in range(3):
        info.add_column(ratio=1)
    info.add_row(Text(eta), Text(f"speed {rate:.2f} s/gen" if rate else "speed –"),
                 Text(f"elapsed {dur(end - st['started_at'])} (started {hhmm(st['started_at'])})"))
    extra = Text(f"{st['done_before']:,} done in earlier runs", style=DIM) if st.get("done_before") else Text("")
    return Panel(Group(top, bar(done, total), info, extra), title="Overall progress", border_style="grey35")


def pipeline(st):
    frac_done = st["done"] if st else 0
    total = st["total"] if st else 1
    avg = (st or {}).get("timing", {}).get("avg_ms", {})
    grid = Table.grid(expand=True, padding=0)
    for i in range(len(STAGES) * 2 - 1):
        grid.add_column(ratio=1 if i % 2 == 0 else None, width=None if i % 2 == 0 else 3)
    cells = []
    for i, (k, name) in enumerate(STAGES):
        s = st["stages"][k] if st else "pending"
        active = bool(st) and st["stage"] == k and st["state"] in ("running", "starting")
        if k in ("load", "index"):
            d, t = (1, 1) if s == "done" else (0, 1)
            label = ("✓ done", GOOD) if s == "done" else ("● running", ACCENT) if s == "active" else ("waiting", DIM)
        else:
            d, t = frac_done, total
            label = (("✓ done", GOOD) if st and st["state"] == "done" else ("● active", ACCENT) if active
                     else ("waiting", DIM) if s == "pending" else ("looping", DIM))
        if k == "load" and st and st.get("total"):
            m = st["meta"]
            stat = f"{st['total'] // max(1, len(m['retrievers']) * len(m['configs']) * len(m['models'])):,} probes"
        elif k == "index" and st and st["meta"].get("n_chunks"):
            stat = f"{st['meta']['n_chunks']:,} chunks"
        elif k in avg:
            stat = f"avg {avg[k] / 1000:.2f} s" if avg[k] >= 1000 else f"avg {avg[k]:.1f} ms"
        else:
            stat = ""
        body = Group(Text(stat or " ", style=DIM), bar(d, t), Text(label[0], style=label[1]))
        cells.append(Panel(body, title=f"{i + 1}. {name}", title_align="left",
                           border_style=ACCENT if active else "grey35", padding=(0, 1)))
        if i < len(STAGES) - 1:
            cells.append(Align.center(Text("→", style=DIM), vertical="middle"))
    grid.add_row(*cells)
    return Panel(Group(grid, Text("Retrieve → Save repeats for every probe; retrieval is shared by all settings of a retriever.",
                                  style=DIM)), title="Pipeline", border_style="grey35")


def progress_tables(st):
    t = Table.grid(expand=True, padding=(0, 1))
    t.add_column(width=22)
    t.add_column(ratio=1)
    t.add_column(justify="right", width=13)
    if not st:
        t.add_row(Text("–", style=DIM), "", "")
        return Panel(t, title="Progress", border_style="grey35")
    last_r = None
    for k, v in st["by_setting"].items():
        parts = k.split("|")
        r, c = parts[0], parts[1]
        if r != last_r:
            t.add_row(Text(f"{r} retriever", style=f"bold {DIM}"), "", "")
            last_r = r
        t.add_row(Text("  " + c + (f" · {parts[2]}" if len(parts) > 2 else "")), bar(v["done"], v["total"]),
                  Text(f"{v['done']:,}/{v['total']:,}", style=DIM))
    t.add_row("", "", "")
    t.add_row(Text("by probe type", style=f"bold {DIM}"), "", "")
    for k, v in st["by_family"].items():
        t.add_row(Text("  " + FAMILY.get(k, k)), bar(v["done"], v["total"]), Text(f"{v['done']:,}/{v['total']:,}", style=DIM))
    return Panel(t, title="Progress by setting and probe type", border_style="grey35")


def gpu_panel(st, hist, width):
    last = hist[-1] if hist else None
    pause_at = st["meta"]["pause_at"] if st else 71
    resume_at = st["meta"]["resume_at"] if st else 64
    if not last:
        return Panel(Text("no nvidia-smi reading", style=DIM), title="GPU", border_style="grey35")
    color, icon, label = temp_state(last["temp"], pause_at)
    head = Text()
    head.append(f"{last['temp']:.0f}°C ", style=f"bold {color}")
    head.append(f"{icon} {label}", style=color)
    # temperature gauge 30-90 with pause and limit marks
    gw = max(20, width - 8)
    lo, hi = 30, 90
    pos = lambda v: int((min(max(v, lo), hi) - lo) / (hi - lo) * (gw - 1))
    g = ["─"] * gw
    for i in range(pos(last["temp"]) + 1):
        g[i] = "━"
    gauge = Text()
    for i, ch in enumerate(g):
        if i == pos(pause_at):
            gauge.append("┃", style=WARN)
        elif i == pos(LIMIT):
            gauge.append("┃", style=CRIT)
        else:
            gauge.append(ch, style=color if ch == "━" else "grey30")
    marks = Text(" " * pos(pause_at) + f"↑pause {pause_at:g}°", style=WARN)
    marks.append(" " * max(1, pos(LIMIT) - pos(pause_at) - 9) + f"↑limit {LIMIT}°", style=CRIT)

    stats = Table.grid(expand=True, padding=(0, 1))
    stats.add_column(width=8)
    stats.add_column(ratio=1)
    stats.add_column(justify="right", width=16)
    stats.add_row("Usage", bar(last["util"] or 0, 100), Text(f"{last['util']:.0f}%"))
    stats.add_row("VRAM", bar(last["mem_used"] or 0, last["mem_total"] or 1),
                  Text(f"{last['mem_used'] / 1024:.1f}/{last['mem_total'] / 1024:.1f} GB"))
    th = (st or {}).get("thermal", {})
    stats.add_row("Power", Text(f"{last['power']:.0f} W" if last["power"] is not None else "–"),
                  Text(f"max {th.get('max_temp', 0) or 0:.0f}°C (run)",
                       style=CRIT if (th.get("max_temp") or 0) >= LIMIT else ""))
    sw = max(10, width - 6)
    temps = [h["temp"] for h in hist]
    utils = [h["util"] for h in hist]
    guard = Text(f"Thermal guard: pause at {pause_at:g}°C, resume at {resume_at:g}°C (limit {LIMIT}°C) · "
                 f"{th.get('pauses', 0)} pauses · {dur(th.get('cooling_seconds', 0))} cooling", style=DIM)
    body = Group(head, gauge, marks, Text(""), stats, Text(""), guard, Text(""),
                 Text(f"Temperature (last {len(temps[-sw:]) * 2 // 60} min, 30–90°C)", style=DIM), spark(temps, 30, 90, sw),
                 Text(f"Usage (0–100%)", style=DIM), spark(utils, 0, 100, sw))
    return Panel(body, title=f"GPU · {last['name']}", border_style="grey35")


def render(status_path, hist, console):
    st = load_status(status_path)
    now = time.time()
    layout = Layout()
    layout.split_column(Layout(header(st, now), size=4), Layout(overall(st, now), size=6),
                        Layout(pipeline(st), size=8), Layout(name="body"))
    right_w = max(40, console.width // 2 - 4)
    layout["body"].split_row(Layout(progress_tables(st), ratio=1), Layout(gpu_panel(st, hist, right_w), ratio=1))
    return layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", default="results/run_v2.status.json")
    args = ap.parse_args()
    status_path = Path(args.status)
    try:  # box-drawing / symbol characters need UTF-8 on older Windows consoles
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    console = Console()
    hist = deque(maxlen=900)  # 30 min at 2 s
    last_gpu = 0.0
    with Live(render(status_path, hist, console), console=console, screen=True, refresh_per_second=2) as live:
        try:
            while True:
                if time.time() - last_gpu >= 2:
                    s = read_gpu()
                    if s:
                        hist.append(s)
                    last_gpu = time.time()
                live.update(render(status_path, hist, console))
                time.sleep(1)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
