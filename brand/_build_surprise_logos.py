"""Five surprising logos for certifip, each embodying a distinct face of
fixed-point theory.

    F — Cobweb plot            : the classic cobweb diagram of a 1D contraction,
                                 iterates visibly bouncing to the fixed point.
                                 Actual mathematical plot used AS a logo.
    G — Phase portrait          : radial field of velocity glyphs pointing toward
                                 a central attractor. "Banach's theorem seen from
                                 above."
    H — x-asterisk sigil         : the mathematical fixed-point marker rendered
                                 as the brand itself — italic x with an ornate
                                 six-petal asterisk in orange.
    I — Sierpinski / IFS attractor : the Sierpinski triangle built by the chaos
                                 game. The whole figure IS the fixed point of a
                                 three-contraction IFS; a fractal self-portrait.
    J — Ouroboros arrow          : a thick arrow curved so the head approaches
                                 the tail. x -> T(x) -> T(T(x)) -> ... loops
                                 back to itself; the orange dot at the junction
                                 is the fixed point.

Run:
    python brand/_build_surprise_logos.py
"""
from __future__ import annotations

import math
import random
from pathlib import Path

NAVY = "#1a2b4a"
NAVY_MUTED = "#4a5a76"
ORANGE = "#e8743c"
ORANGE_SOFT = "#f0a88b"
CREAM = "#fdfbf6"
INK = "#0f172a"

OUT = Path(__file__).resolve().parent


def svg_header(w: int, h: int, title: str, desc: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">\n'
        f'  <title>{title}</title>\n'
        f'  <desc>{desc}</desc>\n'
    )


def badge_frame(cx: int, cy: int, r: int, ground: str = "#ffffff") -> str:
    return (
        f'  <circle cx="{cx}" cy="{cy}" r="{r + 4}" fill="{ground}"/>\n'
        f'  <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{NAVY}" '
        f'stroke-width="2.5" opacity="0.55"/>\n'
    )


def wordmark(x: int, y: int, text: str = "certifip", size: int = 64) -> str:
    return (
        f'  <g font-family="Inter, Helvetica, Arial, sans-serif" font-size="{size}" '
        f'font-weight="700" letter-spacing="-1.6" fill="{NAVY}" text-anchor="middle">\n'
        f'    <text x="{x}" y="{y}">{text}</text>\n'
        f'  </g>\n'
    )


def tag(x: int, y: int, text: str) -> str:
    return (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="12" '
        f'fill="{NAVY_MUTED}" letter-spacing="3" text-anchor="middle">\n'
        f'    <text x="{x}" y="{y}">{text}</text>\n'
        f'  </g>\n'
    )


# ---------- F — Cobweb plot ----------
def cobweb_plot() -> str:
    W, H = 480, 600
    cx, cy = 240, 240
    R = 200
    out = svg_header(W, H, "certifip — cobweb plot",
                      "A real cobweb plot of the contraction T(x) = 0.65 x + 0.175 on [0,1]: "
                      "the diagonal y=x, the navy contraction curve, and the orange staircase "
                      "of iterates bouncing between them to land on the orange fixed-point dot.")
    out += f'  <rect width="{W}" height="{H}" fill="#ffffff"/>\n'
    out += badge_frame(cx, cy, R)

    # Interior plotting box (inscribed square)
    half = 140
    x0 = cx - half
    y0 = cy + half  # y goes DOWN in SVG; this is the "origin" visually
    x1 = cx + half  # right edge
    y1 = cy - half  # top edge

    def px(u: float) -> float:
        """Plot u in [0,1] onto the x-axis of the box."""
        return x0 + u * (x1 - x0)

    def py(v: float) -> float:
        """Plot v in [0,1] onto the y-axis of the box (SVG-flipped)."""
        return y0 - v * (y0 - y1)

    # Axes: light frame
    out += (
        f'  <rect x="{x0}" y="{y1}" width="{x1 - x0}" height="{y0 - y1}" '
        f'fill="none" stroke="{NAVY_MUTED}" stroke-width="0.8" opacity="0.35"/>\n'
    )
    # Gridlines
    for v in (0.25, 0.5, 0.75):
        out += (
            f'  <line x1="{x0}" y1="{py(v):.1f}" x2="{x1}" y2="{py(v):.1f}" '
            f'stroke="{NAVY_MUTED}" stroke-width="0.5" opacity="0.18"/>\n'
            f'  <line x1="{px(v):.1f}" y1="{y1}" x2="{px(v):.1f}" y2="{y0}" '
            f'stroke="{NAVY_MUTED}" stroke-width="0.5" opacity="0.18"/>\n'
        )

    # Identity line y = x (dashed, grey)
    out += (
        f'  <line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{NAVY_MUTED}" '
        f'stroke-width="1.6" stroke-dasharray="5,4" opacity="0.6"/>\n'
    )
    # Label y = x
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="11" '
        f'fill="{NAVY_MUTED}" opacity="0.8">\n'
        f'    <text x="{x1 - 32}" y="{y1 + 14}">y = x</text>\n'
        f'  </g>\n'
    )

    # Contraction curve y = T(x) = 0.65 x + 0.175 (fixed point at 0.5)
    # In a real cobweb we could use a nonlinear T; linear is cleaner at this scale
    L = 0.65
    c0 = 0.175
    fp = c0 / (1 - L)   # = 0.5
    out += (
        f'  <line x1="{px(0):.1f}" y1="{py(c0):.1f}" x2="{px(1):.1f}" y2="{py(L + c0):.1f}" '
        f'stroke="{NAVY}" stroke-width="3" stroke-linecap="round"/>\n'
    )
    # Label y = T(x)
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="11" '
        f'fill="{NAVY}" font-weight="500">\n'
        f'    <text x="{px(0.72):.1f}" y="{py(L * 0.72 + c0) - 8:.1f}">y = T(x)</text>\n'
        f'  </g>\n'
    )

    # Cobweb staircase from x0 = 0.95
    x_val = 0.95
    out += f'  <g stroke="{ORANGE}" stroke-width="2.2" stroke-linecap="round" fill="none">\n'
    prev_x, prev_y = x_val, 0.0
    # Start on the x-axis then go up to curve
    out += f'    <line x1="{px(prev_x):.1f}" y1="{py(0):.1f}" x2="{px(prev_x):.1f}" y2="{py(L * prev_x + c0):.1f}"/>\n'
    curr_y = L * prev_x + c0
    for _ in range(9):
        # Horizontal to diagonal y = x
        out += f'    <line x1="{px(prev_x):.1f}" y1="{py(curr_y):.1f}" x2="{px(curr_y):.1f}" y2="{py(curr_y):.1f}"/>\n'
        # Vertical to the curve
        new_x = curr_y
        new_y = L * new_x + c0
        out += f'    <line x1="{px(new_x):.1f}" y1="{py(curr_y):.1f}" x2="{px(new_x):.1f}" y2="{py(new_y):.1f}"/>\n'
        prev_x, curr_y = new_x, new_y
    out += '  </g>\n'

    # Iterate dots marking x_0, x_1, x_2, ... on the x-axis
    x_val = 0.95
    for k in range(5):
        out += f'  <circle cx="{px(x_val):.1f}" cy="{py(0):.1f}" r="3.2" fill="{ORANGE}"/>\n'
        if k < 3:
            out += (
                f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="10" '
                f'fill="{ORANGE}" opacity="0.9">\n'
                f'    <text x="{px(x_val) - 6:.1f}" y="{py(0) + 14:.1f}">'
                f'x<tspan font-size="7" baseline-shift="-25%">{k}</tspan></text>\n'
                f'  </g>\n'
            )
        x_val = L * x_val + c0

    # Fixed point (intersection)
    out += f'  <circle cx="{px(fp):.1f}" cy="{py(fp):.1f}" r="7.5" fill="{ORANGE}"/>\n'
    out += f'  <circle cx="{px(fp):.1f}" cy="{py(fp):.1f}" r="12" fill="none" stroke="{ORANGE}" stroke-width="1.4" opacity="0.5"/>\n'
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="11" '
        f'font-weight="600" fill="{ORANGE}">\n'
        f'    <text x="{px(fp) + 10:.1f}" y="{py(fp) - 8:.1f}">x*</text>\n'
        f'  </g>\n'
    )

    out += wordmark(W // 2, 520)
    out += tag(W // 2, 560, "COBWEB  OF  A  CONTRACTION")
    out += "</svg>\n"
    return out


# ---------- G — Phase portrait ----------
def phase_portrait() -> str:
    W, H = 480, 600
    cx, cy = 240, 240
    R = 200
    out = svg_header(W, H, "certifip — phase portrait",
                      "A velocity field with a central attractor: every small arrow points toward "
                      "the orange fixed-point dot, with length shrinking on approach. 'Banach from above.'")
    out += f'  <rect width="{W}" height="{H}" fill="#ffffff"/>\n'
    out += badge_frame(cx, cy, R)

    # Arrow glyph (reusable)
    out += (
        f'  <defs>\n'
        f'    <marker id="ahG" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4" markerHeight="4" orient="auto">\n'
        f'      <path d="M 0 0 L 10 5 L 0 10 z" fill="{NAVY}"/>\n'
        f'    </marker>\n'
        f'  </defs>\n'
    )

    # Field: polar grid of arrows pointing inward, length ~ r
    for r_outer in (175, 145, 115, 85, 58):
        n = max(8, int(r_outer / 10))
        for i in range(n):
            theta = 2 * math.pi * i / n + (0.07 if r_outer % 2 == 0 else -0.04)
            px_ = cx + r_outer * math.cos(theta)
            py_ = cy + r_outer * math.sin(theta)
            # Arrow points toward centre, length proportional to r_outer (so inner arrows are shorter)
            L_arrow = 0.22 * r_outer
            ex = cx + (r_outer - L_arrow) * math.cos(theta)
            ey = cy + (r_outer - L_arrow) * math.sin(theta)
            # Color fades from navy to orange on approach
            t = 1 - r_outer / 185
            nr, ng, nb = 0x4a, 0x5a, 0x76
            orr, og, ob = 0xe8, 0x74, 0x3c
            r = int(nr * (1 - t) + orr * t)
            g = int(ng * (1 - t) + og * t)
            b = int(nb * (1 - t) + ob * t)
            col = f"#{r:02x}{g:02x}{b:02x}"
            op = 0.35 + 0.45 * t
            sw = 1.4 + 0.6 * t
            out += (
                f'  <line x1="{px_:.1f}" y1="{py_:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
                f'stroke="{col}" stroke-width="{sw:.2f}" opacity="{op:.2f}" marker-end="url(#ahG)"/>\n'
            )

    # Central attractor
    out += f'  <circle cx="{cx}" cy="{cy}" r="11" fill="{ORANGE}"/>\n'
    out += f'  <circle cx="{cx}" cy="{cy}" r="20" fill="none" stroke="{ORANGE}" stroke-width="1.6" opacity="0.55"/>\n'
    out += f'  <circle cx="{cx}" cy="{cy}" r="32" fill="none" stroke="{ORANGE}" stroke-width="1" opacity="0.3"/>\n'

    # Formula bottom right
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="12" fill="{NAVY_MUTED}">\n'
        f'    <text x="310" y="400">&#8711; = T &#8722; I</text>\n'
        f'  </g>\n'
    )

    out += wordmark(W // 2, 520)
    out += tag(W // 2, 560, "BANACH  FROM  ABOVE")
    out += "</svg>\n"
    return out


# ---------- H — x-asterisk sigil ----------
def x_asterisk_sigil() -> str:
    W, H = 480, 600
    cx, cy = 240, 240
    R = 200
    out = svg_header(W, H, "certifip — x-asterisk sigil",
                      "The mathematical fixed-point marker x* rendered as the brand itself: "
                      "italic serif x in navy, with a six-petal orange asterisk as the superscript "
                      "* marker. The 'word' x* literally spells 'the fixed point'.")
    out += f'  <rect width="{W}" height="{H}" fill="{CREAM}"/>\n'
    out += badge_frame(cx, cy, R, ground=CREAM)

    # Composition: italic x (160 pt) with a six-petal asterisk sitting on its upper-right
    # shoulder. Centre the whole x* unit on the badge centre.
    x_size = 200
    # Italic x shifted left of centre
    out += (
        f'  <g font-family="Fraunces, Playfair Display, Georgia, serif" '
        f'font-size="{x_size}" font-weight="500" font-style="italic" fill="{NAVY}">\n'
        f'    <text x="{cx - 70}" y="{cy + 40}">x</text>\n'
        f'  </g>\n'
    )

    # Asterisk placed as a true superscript, upper-right of the x's shoulder
    ax, ay = cx + 55, cy - 30
    petal_r = 24   # radius of the asterisk petals
    core_r = 11    # radius of the asterisk core
    out += f'  <circle cx="{ax}" cy="{ay}" r="{core_r}" fill="{ORANGE}"/>\n'
    for i in range(6):
        theta = -math.pi / 2 + 2 * math.pi * i / 6   # start pointing up
        ex = ax + petal_r * math.cos(theta)
        ey = ay + petal_r * math.sin(theta)
        out += (
            f'  <line x1="{ax}" y1="{ay}" x2="{ex:.1f}" y2="{ey:.1f}" '
            f'stroke="{ORANGE}" stroke-width="4.5" stroke-linecap="round"/>\n'
            f'  <circle cx="{ex:.1f}" cy="{ey:.1f}" r="3.5" fill="{ORANGE}"/>\n'
        )
    # Soft halo to connect asterisk to the x
    out += (
        f'  <circle cx="{ax}" cy="{ay}" r="{petal_r + 12}" fill="none" '
        f'stroke="{ORANGE}" stroke-width="1.1" opacity="0.35"/>\n'
    )

    # Annotation below the composition — ASCII to avoid font fallback issues
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="15" '
        f'fill="{NAVY_MUTED}" text-anchor="middle" letter-spacing="1.5">\n'
        f'    <text x="{cx}" y="{cy + 140}">in  Fix(T)</text>\n'
        f'  </g>\n'
    )

    out += wordmark(W // 2, 520)
    out += tag(W // 2, 560, "THE  POINT  THAT  SURVIVES  T")
    out += "</svg>\n"
    return out


# ---------- I — Sierpinski (IFS attractor) ----------
def sierpinski_ifs() -> str:
    W, H = 480, 600
    cx, cy = 240, 240
    R = 200
    out = svg_header(W, H, "certifip — Sierpinski attractor",
                      "A Sierpinski triangle generated by the chaos game. The figure is the "
                      "unique fixed point of a three-contraction IFS: a fractal self-portrait of "
                      "the Banach-Hutchinson theorem. Orange dot marks the barycenter.")
    out += f'  <rect width="{W}" height="{H}" fill="#ffffff"/>\n'
    out += badge_frame(cx, cy, R)

    # Triangle vertices (equilateral, inscribed in a circle of radius 140 around (cx,cy))
    vr = 140
    vertices = []
    for i in range(3):
        theta = -math.pi / 2 + 2 * math.pi * i / 3
        vertices.append((cx + vr * math.cos(theta), cy + vr * math.sin(theta)))

    # Chaos game: pick a random vertex, move halfway toward it, repeat
    random.seed(20261219)
    x, y = cx, cy
    # Discard first 20 iterates (burn-in)
    for _ in range(20):
        vx, vy = random.choice(vertices)
        x = 0.5 * (x + vx)
        y = 0.5 * (y + vy)
    # Plot 2500 points
    for i in range(2500):
        vx, vy = random.choice(vertices)
        x = 0.5 * (x + vx)
        y = 0.5 * (y + vy)
        # Color: gradient from navy (outer) to orange (inner) by distance from centroid
        dist = math.hypot(x - cx, y - cy)
        t = max(0.0, 1.0 - dist / 140)
        nr, ng, nb = 0x1a, 0x2b, 0x4a
        orr, og, ob = 0xe8, 0x74, 0x3c
        r = int(nr * (1 - t) + orr * t)
        g = int(ng * (1 - t) + og * t)
        b = int(nb * (1 - t) + ob * t)
        col = f"#{r:02x}{g:02x}{b:02x}"
        sz = 0.9 + 0.8 * t
        op = 0.55 + 0.35 * t
        out += f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="{sz:.2f}" fill="{col}" opacity="{op:.2f}"/>\n'

    # Vertex markers (navy dots at the three triangle corners)
    for (vx, vy) in vertices:
        out += f'  <circle cx="{vx:.1f}" cy="{vy:.1f}" r="4.5" fill="{NAVY}" opacity="0.8"/>\n'

    # Formula at the bottom
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="10" fill="{NAVY_MUTED}">\n'
        f'    <text x="280" y="400">A = f&#8321;(A) &#8746; f&#8322;(A) &#8746; f&#8323;(A)</text>\n'
        f'  </g>\n'
    )

    out += wordmark(W // 2, 520)
    out += tag(W // 2, 560, "A  FRACTAL  IS  A  FIXED  POINT")
    out += "</svg>\n"
    return out


# ---------- J — Ouroboros arrow ----------
def ouroboros_arrow() -> str:
    W, H = 480, 600
    cx, cy = 240, 240
    R = 200
    out = svg_header(W, H, "certifip — ouroboros",
                      "An arrow curved into a near-closed circle: x goes to T(x) goes to T(T(x)) "
                      "and so on, returning to x. The orange dot at the almost-junction is the "
                      "fixed point where the sequence terminates.")
    out += f'  <rect width="{W}" height="{H}" fill="#ffffff"/>\n'
    out += badge_frame(cx, cy, R)

    # Arrow head
    out += (
        f'  <defs>\n'
        f'    <marker id="ahJ" viewBox="0 0 12 12" refX="9" refY="6" markerWidth="5.5" markerHeight="5.5" orient="auto">\n'
        f'      <path d="M 0 0 L 12 6 L 0 12 z" fill="{NAVY}"/>\n'
        f'    </marker>\n'
        f'  </defs>\n'
    )

    # Circular arrow: start at lower-right of the ring (tail), sweep the LONG way
    # (through bottom, left, top) ending at upper-right (arrowhead). In SVG, the
    # long path from start (+gap) to end (-gap) requires sweep-flag = 1.
    r_arc = 118
    gap_deg = 22   # half-angle of the opening on the right
    start_deg = gap_deg
    end_deg = -gap_deg
    sa = math.radians(start_deg)
    ea = math.radians(end_deg)
    sx = cx + r_arc * math.cos(sa)
    sy = cy + r_arc * math.sin(sa)
    ex = cx + r_arc * math.cos(ea)
    ey = cy + r_arc * math.sin(ea)
    out += (
        f'  <path d="M {sx:.1f},{sy:.1f} A {r_arc},{r_arc} 0 1 1 {ex:.1f},{ey:.1f}" '
        f'fill="none" stroke="{NAVY}" stroke-width="14" stroke-linecap="round" '
        f'marker-end="url(#ahJ)"/>\n'
    )

    # Orange fixed-point dot centered in the gap
    jx = cx + r_arc
    jy = cy
    out += f'  <circle cx="{jx:.1f}" cy="{jy:.1f}" r="15" fill="{ORANGE}"/>\n'
    out += f'  <circle cx="{jx:.1f}" cy="{jy:.1f}" r="24" fill="none" stroke="{ORANGE}" stroke-width="1.8" opacity="0.5"/>\n'
    out += f'  <circle cx="{jx:.1f}" cy="{jy:.1f}" r="34" fill="none" stroke="{ORANGE}" stroke-width="1" opacity="0.28"/>\n'

    # Small annotations along the arc: T, T^2, T^3 (positioned on the outer side of the loop)
    labels = ["T", "T²", "T³"]
    for i, lbl in enumerate(labels):
        angle = math.radians(90 + 120 * i)
        lx = cx + (r_arc + 28) * math.cos(angle)
        ly = cy + (r_arc + 28) * math.sin(angle)
        out += (
            f'  <g font-family="Fraunces, Georgia, serif" font-size="22" font-style="italic" '
            f'font-weight="500" fill="{NAVY_MUTED}" text-anchor="middle">\n'
            f'    <text x="{lx:.1f}" y="{ly + 6:.1f}">{lbl}</text>\n'
            f'  </g>\n'
        )

    # Small "x" label next to the orange dot
    out += (
        f'  <g font-family="Fraunces, Georgia, serif" font-size="26" font-style="italic" '
        f'font-weight="600" fill="{ORANGE}">\n'
        f'    <text x="{jx + 22:.1f}" y="{jy + 10:.1f}">x</text>\n'
        f'  </g>\n'
    )

    out += wordmark(W // 2, 520)
    out += tag(W // 2, 560, "T  LOOPS  BACK  TO  x")
    out += "</svg>\n"
    return out


# ---------- main ----------
def main() -> None:
    concepts = {
        "surprise-F-cobweb.svg": cobweb_plot(),
        "surprise-G-phase-portrait.svg": phase_portrait(),
        "surprise-H-x-asterisk.svg": x_asterisk_sigil(),
        "surprise-I-sierpinski.svg": sierpinski_ifs(),
        "surprise-J-ouroboros.svg": ouroboros_arrow(),
    }
    for name, content in concepts.items():
        (OUT / name).write_text(content, encoding="utf-8")
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
