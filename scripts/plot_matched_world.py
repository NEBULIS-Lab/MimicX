"""Draw the fixed-scale web comparison directly from the validated paper table."""
from pathlib import Path
from paper_evidence import ROOT, motion_table, read


def draw(rows, dark):
    ink, grid, base, ours = (("#f3f3f4", "#606975", "#95caff", "#ff917c") if dark else
                              ("#202126", "#9b9fa6", "#30699c", "#a83927"))
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 370" role="img">',
           '<title>Full-horizon mean world-space body error (cm)</title>',
           f'<g font-family="Arial,sans-serif" fill="{ink}" font-size="16">']
    def label(x, y, msg, more=""):
        out.append(f'<text x="{x}" y="{y}" {more}>{msg}</text>')
    def x(v):
        return 26 + 306 * v / 12
    label(25, 29, "World-space body error (cm)")
    for k in (0, 3, 6, 9, 12):
        out.append(f'<path d="M{x(k)} 54v250" stroke="{grid}" stroke-dasharray="2 6"/>')
        label(x(k), 323, k, 'text-anchor="middle"')
    for j, task in enumerate(("bones_broad_jump", "bones_heel_toe")):
        y = 72 + j * 126
        label(26, y, rows[task, "nominal", "mimicx"]["label"], 'font-weight="bold"')
        for i, cond in enumerate(("nominal", "perturbed")):
            a, b = [float(rows[task, cond, m]["full_horizon_world_mean_cm"])
                    for m in ("static_search", "mimicx")]
            h = y + 36 + i * 40
            label(26, h + 5, cond.title(), 'font-size="14"')
            out.extend([f'<path d="M{x(a):.2f} {h}H{x(b):.2f}" stroke="{ink}" stroke-width="2"/>',
                        f'<circle cx="{x(a):.2f}" cy="{h}" r="6" fill="{base}"/>',
                        f'<rect x="{x(b)-6:.2f}" y="{h-6}" width="12" height="12" fill="{ours}"/>'])
    out.append(f'<circle cx="31" cy="351" r="6" fill="{base}"/>')
    label(45, 357, "Static Search")
    out.append(f'<rect x="186" y="345" width="12" height="12" fill="{ours}"/>')
    label(205, 357, "MimicX")
    return "\n".join(out + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    rows, _ = motion_table(read(ROOT / "motion-study/all_tasks.csv"))
    for mode in ("dark", "light"):
        (ROOT.parent / f"media/evidence/matched-world-{mode}.svg").write_text(draw(rows, mode == "dark"))
