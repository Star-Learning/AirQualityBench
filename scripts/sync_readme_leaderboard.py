"""Render the GitHub README leaderboard from the same JSON used by the website."""

import argparse
import html
import json
import math
import os
from pathlib import Path
import stat
import tempfile


ROOT = Path(__file__).resolve().parents[1]
BEGIN = "<!-- COMBINED-LEADERBOARD:START -->"
END = "<!-- COMBINED-LEADERBOARD:END -->"


def leaderboard_markdown(benchmark):
    horizons = benchmark["horizons"]
    models = benchmark["models"]
    if horizons != [6, 12, 18, 24] or len({m["id"] for m in models}) != len(models):
        raise ValueError("Expected distinct models and the 6, 12, 18 and 24 hour horizons")

    origins = {}
    for h in horizons:
        scores = sorted((m["scores"][str(h)] for m in models if str(h) in m["scores"]), key=lambda s: s["rank"])
        values = [s["macroNmae"] for s in scores]
        if (any(type(s["rank"]) is not int or s["rank"] != i for i, s in enumerate(scores, 1))
                or any(not math.isfinite(v) or v < 0 for v in values) or values != sorted(values)):
            raise ValueError(f"Invalid Macro NMAE or ranking at {h} h")
        origins[h] = {s["testOrigins"] for s in scores}
        if any(type(n) is not int or n <= 0 for n in origins[h]):
            raise ValueError(f"Invalid test origin count at {h} h")

    years = ", ".join(str(year) for year in benchmark["dataset"]["splits"]["test"])
    lines = [
        "## Leaderboard", "",
        f"**{years} test set · Macro NMAE (lower is better)**", "",
        "Each column scores forecast hours 1 through the stated horizon. Superscripts show the rank "
        "within each column. Rows are ordered by the 24 h result.", "",
        "| Model | " + " | ".join(f"{h} h" for h in horizons) + " |",
        "|:---|" + "---:|" * len(horizons),
    ]
    for model in sorted(models, key=lambda m: (m["scores"].get("24", {}).get("rank", math.inf), m["name"])):
        name = html.escape(model["name"]).replace("|", "&#124;")
        cells = [name]
        for h in horizons:
            if str(h) not in model["scores"]:
                cells.append("—")
                continue
            score = model["scores"][str(h)]
            value = f'{score["macroNmae"]:.5f}'
            if score["rank"] == 1:
                value = f"**{value}**"
            cells.append(f'{value} <sup>{score["rank"]}</sup>')
        lines.append("| " + " | ".join(cells) + " |")

    notes = ["Macro NMAE gives each pollutant equal weight. For each pollutant, its MAE is divided "
             "by its published standard deviation plus `1e-5` before the six values are averaged."]
    if len(origins[24]) == 1:
        notes.append(f"All published 24 h scores use the same {next(iter(origins[24])):,} hourly forecast origins.")
    elif origins[24]:
        notes.append(f"At 24 h, hourly forecast origins range from {min(origins[24]):,} to {max(origins[24]):,} per model.")
    if any(len(origins[h]) > 1 for h in horizons[:-1]):
        notes.append("At shorter horizons, the number of origins varies by model.")
    if not any(origins.values()):
        notes.append("No scores have been published yet.")
    elif any(len(m["scores"]) < len(horizons) for m in models):
        notes.append("A dash marks an unreported score.")
    return "\n".join(lines + (["", " ".join(notes)] if notes else []))


def sync_readme(path, benchmark, *, check=False):
    """Return whether the marked block differs. In check mode, leave the file intact."""
    original = path.read_bytes().decode("utf-8")
    if original.count(BEGIN) != 1 or original.count(END) != 1 or original.index(BEGIN) >= original.index(END):
        raise ValueError(f"{path} must contain one ordered pair of leaderboard markers")
    prefix, body = original.split(BEGIN)
    old_block, suffix = body.split(END)
    newline = "\r\n" if old_block.startswith("\r\n") else "\n"
    block = ("\n\n" + leaderboard_markdown(benchmark) + "\n\n").replace("\n", newline)
    if block == old_block:
        return False
    if not check:
        output = (prefix + BEGIN + block + END + suffix).encode("utf-8")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            temporary.write_bytes(output)
            temporary.chmod(stat.S_IMODE(path.stat().st_mode))
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "docs/data/benchmark.json")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--check", action="store_true", help="Report a stale README without editing it")
    args = parser.parse_args()
    try:
        benchmark = json.loads(args.data.read_text(encoding="utf-8"))
        changed = sync_readme(args.readme, benchmark, check=args.check)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")
    if changed and args.check:
        parser.exit(1, "README leaderboard is stale. Run scripts/sync_readme_leaderboard.py.\n")
    print("README leaderboard updated." if changed else "README leaderboard is current.")


if __name__ == "__main__":
    main()
