"""Rebuild runs.csv and pairs.svg from the archived BGJ logs using only Python."""

import csv
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "bgj"


def parse_log(path):
    fields = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip()

    variant = fields["算法变体"]
    dim = int(fields["维度"])
    if not re.fullmatch(r"bgj[0-9]+", variant) or path.name != (
        f"bgj_sieve_complete_results_{variant}_dim{dim}.txt"
    ):
        raise ValueError(f"Check variant and dimension in {path.name}")

    # Keep the original precision of the printed measurements.
    return {
        "variant": variant,
        "dimension": dim,
        "iterations": int(fields["总迭代次数"]),
        "reported_reducing_pairs": int(fields["总减少对数"]),
        "reported_norm": fields["最短向量范数"],
        "gaussian_heuristic": fields["高斯启发式"],
        "norm_over_gh": fields["Norm/GH比值"],
        "elapsed_seconds": fields["执行时间"].split()[0],
        "reported_memory_mb": fields["内存使用"].removesuffix("MB").strip(),
        "streaming_accesses": int(fields["流式访问次数"]),
        "source": f"raw/{path.name}",
    }


def pair_matrix(rows):
    counts = {
        (r["variant"], r["dimension"]): r["reported_reducing_pairs"] for r in rows
    }
    variants = sorted({r["variant"] for r in rows})
    dims = sorted({r["dimension"] for r in rows})
    width, height = 144 + 88 * len(dims), 118 + 48 * len(variants)
    title = "Reported reducing pairs by dimension"
    note = f"{len(rows)} archived runs"
    if all(r["iterations"] == 1 for r in rows):
        note += ", one iteration each"
    note += ". A dash means no run is on file."
    positive = [
        f"{v.upper()} at dimension {d} reported {n}"
        for (v, d), n in counts.items()
        if n
    ]
    desc = ". ".join(
        positive + [f"{len(rows) - len(positive)} runs reported zero pairs."]
    )
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
        f"<title>{title}</title><desc>{note} {desc}</desc>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial, sans-serif" font-size="16" fill="#173347">',
        f'<text x="24" y="33" font-weight="bold" font-size="22">{title}</text>',
        f'<text x="24" y="59" fill="#465e70">{note}</text>',
        '<text x="24" y="89" fill="#465e70">Variant</text>',
    ]
    for col, dim in enumerate(dims):
        x = 164 + 88 * col
        svg.append(f'<text x="{x}" y="89" text-anchor="middle">{dim}</text>')
    for row, variant in enumerate(variants):
        y = 100 + 48 * row
        svg.append(
            f'<text x="24" y="{y + 26}" font-weight="bold">{variant.upper()}</text>'
        )
        for col, dim in enumerate(dims):
            x = 164 + 88 * col
            count = counts.get((variant, dim))
            bg, fg = ("#00665f", "white") if count else ("#e9f0f5", "#173347")
            if count is None:
                bg, fg, count = "white", "#778a98", "–"
            svg.append(
                f'<rect x="{x - 41}" y="{y}" width="82" height="40" rx="4" fill="{bg}"/>'
            )
            svg.append(
                f'<text x="{x}" y="{y + 26}" text-anchor="middle" fill="{fg}">{count}</text>'
            )
    return "\n".join(svg + ["</g></svg>", ""])


def main():
    logs = (RESULTS / "raw").glob("bgj_sieve_complete_results_bgj*_dim*.txt")
    rows = sorted(map(parse_log, logs), key=lambda r: (r["variant"], r["dimension"]))
    if not rows:
        raise SystemExit(f"No BGJ logs found in {RESULTS / 'raw'}")
    with (RESULTS / "runs.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "pairs.svg").write_text(pair_matrix(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
