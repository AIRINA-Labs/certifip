"""Generate five pyregtools-style graphic logos for certifip.

Each logo is a circular badge (400 x 400 for the mark, with 160 px headroom
below for a wordmark). All use the navy + orange palette:

    navy   = #1a2b4a
    orange = #e8743c
    cream  = #fdfbf6  (optional ground)

Run:
    python brand/_build_graphic_logos.py

Writes:
    brand/graphic-A-attractor-c.svg
    brand/graphic-B-spiral-collapse.svg
    brand/graphic-C-converging-field.svg
    brand/graphic-D-fixed-point-bracket.svg
    brand/graphic-E-orbital-rings.svg
"""
from __future__ import annotations

import math
from pathlib import Path

NAVY = "#1a2b4a"
NAVY_MUTED = "#4a5a76"
ORANGE = "#e8743c"
ORANGE_SOFT = "#f0a88b"
CREAM = "#fdfbf6"
INK = "#0f172a"

OUT = Path(__file__).resolve().parent

# ---------- helpers ----------
def svg_header(view_w: int, view_h: int, title: str, desc: str) -> str:
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {view_w} {view_h}">\n'
        f'  <title>{title}</title>\n'
        f'  <desc>{desc}</desc>\n'
    )


def badge_frame(cx: int, cy: int, r: int, ground: str = "#ffffff") -> str:
    return (
        f'  <circle cx="{cx}" cy="{cy}" r="{r + 4}" fill="{ground}"/>\n'
        f'  <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{NAVY}" stroke-width="2.5" opacity="0.55"/>\n'
    )


def wordmark(x: int, y: int, text: str = "certifip", size: int = 52) -> str:
    return (
        f'  <g font-family="Inter, Helvetica, Arial, sans-serif" font-size="{size}" font-weight="700" '
        f'letter-spacing="-1.6" fill="{NAVY}" text-anchor="middle">\n'
        f'    <text x="{x}" y="{y}">{text}</text>\n'
        f'  </g>\n'
    )


def tagline(x: int, y: int, size: int = 14) -> str:
    return (
        f'  <g font-family="JetBrains Mono, IBM Plex Mono, Consolas, monospace" '
        f'font-size="{size}" fill="{NAVY_MUTED}" letter-spacing="3" text-anchor="middle">\n'
        f'    <text x="{x}" y="{y}">x = T(x)</text>\n'
        f'  </g>\n'
    )


# ---------- Concept A — Attractor C ----------
def attractor_c() -> str:
    """Letter C with iterate dots spiraling into its opening, converging to an orange fixed point."""
    W, H = 480, 600
    cx, cy = 240, 240
    R = 200
    out = svg_header(W, H, "certifip — attractor C",
                      "Letter C in navy ribbon with iterate dots spiraling into its opening, converging to an orange fixed-point dot. Formula x = T(x) at mid-right.")
    out += f'  <rect width="{W}" height="{H}" fill="{CREAM}"/>\n'
    out += badge_frame(cx, cy, R, ground=CREAM)

    # Big C: thick stroke arc, open to the right (gap centred on +x axis)
    c_radius = 115
    c_width = 36
    opening_deg = 85  # gap width
    start_deg = opening_deg / 2         # 42.5° below +x
    end_deg = -opening_deg / 2          # -42.5° above +x (going counter-clockwise)
    # Path: start on the right-bottom, go the LONG way round to the right-top
    sa = math.radians(start_deg)
    ea = math.radians(-start_deg)       # symmetric
    sx = cx + c_radius * math.cos(sa)
    sy = cy + c_radius * math.sin(sa)
    ex = cx + c_radius * math.cos(ea)
    ey = cy + c_radius * math.sin(ea)
    # large-arc-flag = 1 (the arc > 180°); sweep-flag = 0 (counter-clockwise from start to end going through the left)
    out += (
        f'  <path d="M {sx:.1f},{sy:.1f} A {c_radius},{c_radius} 0 1 0 {ex:.1f},{ey:.1f}" '
        f'fill="none" stroke="{NAVY}" stroke-width="{c_width}" stroke-linecap="round"/>\n'
    )
    # Orange inner highlight: thinner, same path
    out += (
        f'  <path d="M {sx:.1f},{sy:.1f} A {c_radius},{c_radius} 0 1 0 {ex:.1f},{ey:.1f}" '
        f'fill="none" stroke="{ORANGE}" stroke-width="4" stroke-linecap="round" opacity="0.0"/>\n'
    )

    # Iterate dots spiraling into the C's opening and converging to a bright orange fixed point
    # Fixed point: inside the C, slightly right of centre
    fp_x, fp_y = cx, cy
    # Spiral: starts outside the C's opening on the right, winds in counter-clockwise, lands on fp
    n_dots = 22
    for k in range(n_dots):
        t = k / (n_dots - 1)
        theta = -0.6 + 2.2 * t  # radians
        radius = 170 * math.exp(-2.6 * t)
        px = fp_x + radius * math.cos(theta)
        py = fp_y + radius * math.sin(theta)
        sz = 2.2 + 4.8 * (1 - t) ** 1.3
        nr, ng, nb = 0x4a, 0x5a, 0x76   # muted navy
        orr, og, ob = 0xe8, 0x74, 0x3c
        mix = t
        r = int(nr * (1 - mix) + orr * mix)
        g = int(ng * (1 - mix) + og * mix)
        b = int(nb * (1 - mix) + ob * mix)
        col = f"#{r:02x}{g:02x}{b:02x}"
        op = 0.4 + 0.55 * t
        out += f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="{sz:.2f}" fill="{col}" opacity="{op:.2f}"/>\n'
    # The fixed point itself
    out += f'  <circle cx="{fp_x}" cy="{fp_y}" r="11" fill="{ORANGE}"/>\n'
    out += f'  <circle cx="{fp_x}" cy="{fp_y}" r="18" fill="none" stroke="{ORANGE}" stroke-width="1.6" opacity="0.5"/>\n'
    out += f'  <circle cx="{fp_x}" cy="{fp_y}" r="26" fill="none" stroke="{ORANGE}" stroke-width="0.8" opacity="0.25"/>\n'

    # Formula: x = T(x) just inside the opening on the right
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="15" font-weight="500" '
        f'fill="{NAVY}" letter-spacing="0.6">\n'
        f'    <text x="320" y="{cy + 5}">x = T(x)</text>\n'
        f'  </g>\n'
    )

    # Wordmark below badge
    out += wordmark(W // 2, 520, "certifip", 64)
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="12" '
        f'fill="{NAVY_MUTED}" letter-spacing="3" text-anchor="middle">\n'
        f'    <text x="{W // 2}" y="560">CERTIFIED  FIXED  POINT  ITERATION</text>\n'
        f'  </g>\n'
    )
    out += "</svg>\n"
    return out


# ---------- Concept B — Spiral collapse ----------
def spiral_collapse() -> str:
    """Logarithmic spiral in dual navy/orange ribbon strokes collapsing to a central orange point."""
    W, H = 480, 600
    cx, cy = 240, 240
    R = 200
    out = svg_header(W, H, "certifip — spiral collapse",
                      "Two interwoven logarithmic spirals (navy + orange) collapsing from the outer edge of the badge to a single central orange point. Pointillist iterate spray at the outer edge.")
    out += f'  <rect width="{W}" height="{H}" fill="#ffffff"/>\n'
    out += badge_frame(cx, cy, R)

    # Logarithmic spiral: r = a * exp(b * theta)
    # We want it to start near the outer circle at theta = 0 and end near center at theta = 4π
    a0 = 175
    b = -0.12
    turns = 2.6  # ~2.5 turns
    n = 180
    # Navy spiral
    pts_navy = []
    for i in range(n + 1):
        theta = (i / n) * turns * 2 * math.pi
        r = a0 * math.exp(b * theta)
        x = cx + r * math.cos(theta)
        y = cy + r * math.sin(theta)
        pts_navy.append((x, y))
    path_navy = "M " + " L ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in pts_navy)
    out += f'  <path d="{path_navy}" fill="none" stroke="{NAVY}" stroke-width="6" stroke-linecap="round" opacity="0.92"/>\n'
    # Orange spiral: offset by π (half-turn) so it interweaves
    pts_or = []
    for i in range(n + 1):
        theta = (i / n) * turns * 2 * math.pi + math.pi
        r = a0 * math.exp(b * (theta - math.pi))  # same scale, just phase-shifted
        x = cx + r * math.cos(theta)
        y = cy + r * math.sin(theta)
        pts_or.append((x, y))
    path_or = "M " + " L ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in pts_or)
    out += f'  <path d="{path_or}" fill="none" stroke="{ORANGE}" stroke-width="4.5" stroke-linecap="round" opacity="0.92"/>\n'

    # Pointillist spray at the outer edge, dissolving outward
    for k in range(32):
        angle = -2.0 + 2.6 * (k / 31)  # radians, upper-right sweep
        r = 180 + 25 * (k / 31) ** 2
        jitter_r = (k * 7 % 11) - 5
        jitter_a = ((k * 13) % 7) * 0.02
        x = cx + (r + jitter_r) * math.cos(angle + jitter_a)
        y = cy + (r + jitter_r) * math.sin(angle + jitter_a)
        sz = 2 + 4 * (1 - k / 31) ** 1.5
        col = NAVY if k % 2 == 0 else ORANGE
        op = 0.25 + 0.55 * (1 - k / 31)
        out += f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="{sz:.2f}" fill="{col}" opacity="{op:.2f}"/>\n'

    # Fixed point at centre
    out += f'  <circle cx="{cx}" cy="{cy}" r="9" fill="{ORANGE}"/>\n'
    out += f'  <circle cx="{cx}" cy="{cy}" r="14" fill="none" stroke="{ORANGE}" stroke-width="1.4" opacity="0.5"/>\n'
    out += f'  <circle cx="{cx}" cy="{cy}" r="22" fill="none" stroke="{ORANGE}" stroke-width="0.8" opacity="0.25"/>\n'

    # Formula box bottom-right of the badge (ASCII fallback for subscripts)
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="14" '
        f'fill="{NAVY_MUTED}" letter-spacing="1">\n'
        f'    <text x="340" y="400">x<tspan font-size="10" baseline-shift="-25%">k</tspan>  &#8594;  x*</text>\n'
        f'  </g>\n'
    )

    # Wordmark
    out += wordmark(W // 2, 520, "certifip", 64)
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="12" '
        f'fill="{NAVY_MUTED}" letter-spacing="3" text-anchor="middle">\n'
        f'    <text x="{W // 2}" y="560">ITERATE  ·  CONTRACT  ·  CONVERGE</text>\n'
        f'  </g>\n'
    )
    out += "</svg>\n"
    return out


# ---------- Concept C — Converging field ----------
def converging_field() -> str:
    """Field of iterate dots on the left, decreasing density toward a bright orange point on the right. Navy T arrow."""
    W, H = 480, 600
    cx, cy = 240, 240
    R = 200
    out = svg_header(W, H, "certifip — converging field",
                      "Pointillist field of iterate dots on the left of the badge, dissolving in density to a single bright orange fixed-point dot on the right. Navy T-arrow indicates the map.")
    out += f'  <rect width="{W}" height="{H}" fill="#ffffff"/>\n'
    out += badge_frame(cx, cy, R)

    # Target point
    fp_x = cx + 110
    fp_y = cy
    # 70 dots clustered on left, drifting right with decreasing density
    rng_state = 0
    def psr():
        nonlocal rng_state
        rng_state = (rng_state * 1103515245 + 12345) & 0x7fffffff
        return rng_state / 0x7fffffff
    rng_state = 42
    for _ in range(70):
        # x: cluster on the left (gaussian-ish pushed left)
        u = psr()
        v = psr()
        t = u * u            # heavier on the left
        px = cx - 150 + 240 * t
        # y: spread vertically
        py = cy + (v - 0.5) * 180 * (0.4 + 0.6 * t)
        # confine to badge
        dx, dy = px - cx, py - cy
        if dx * dx + dy * dy > (R - 10) ** 2:
            continue
        # size shrinks as we approach fp
        progress = min(1.0, max(0.0, (px - (cx - 150)) / 260))
        sz = 4.5 * (1 - progress) ** 1.3 + 1.8
        # color navy → orange gradient
        nr, ng, nb = 0x1a, 0x2b, 0x4a
        orr, og, ob = 0xe8, 0x74, 0x3c
        r = int(nr * (1 - progress) + orr * progress)
        g = int(ng * (1 - progress) + og * progress)
        b = int(nb * (1 - progress) + ob * progress)
        col = f"#{r:02x}{g:02x}{b:02x}"
        op = 0.35 + 0.55 * progress
        out += f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="{sz:.2f}" fill="{col}" opacity="{op:.2f}"/>\n'

    # The fixed point
    out += f'  <circle cx="{fp_x}" cy="{fp_y}" r="12" fill="{ORANGE}"/>\n'
    out += f'  <circle cx="{fp_x}" cy="{fp_y}" r="20" fill="none" stroke="{ORANGE}" stroke-width="1.5" opacity="0.5"/>\n'
    out += f'  <circle cx="{fp_x}" cy="{fp_y}" r="30" fill="none" stroke="{ORANGE}" stroke-width="0.8" opacity="0.25"/>\n'

    # Small navy "T" label above the fixed point
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="16" font-weight="600" '
        f'fill="{NAVY}" letter-spacing="1" text-anchor="middle">\n'
        f'    <text x="{fp_x}" y="{fp_y - 32}">x*</text>\n'
        f'  </g>\n'
    )
    # Small navy arrow from field cluster toward fp
    arrow_sx = cx - 60
    arrow_ex = fp_x - 25
    out += (
        f'  <defs><marker id="arrowC" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{NAVY}"/></marker></defs>\n'
        f'  <line x1="{arrow_sx}" y1="{cy - 110}" x2="{arrow_ex}" y2="{cy - 50}" stroke="{NAVY}" stroke-width="1.6" opacity="0.5" marker-end="url(#arrowC)"/>\n'
    )
    # Small T label on the arrow
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="14" fill="{NAVY}">\n'
        f'    <text x="{(arrow_sx + arrow_ex) // 2 - 6}" y="{cy - 82}">T</text>\n'
        f'  </g>\n'
    )

    # Wordmark
    out += wordmark(W // 2, 520, "certifip", 64)
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="12" '
        f'fill="{NAVY_MUTED}" letter-spacing="3" text-anchor="middle">\n'
        f'    <text x="{W // 2}" y="560">THE  POINT  WHERE  x  =  T(x)</text>\n'
        f'  </g>\n'
    )
    out += "</svg>\n"
    return out


# ---------- Concept D — Fixed-point bracket ----------
def fixed_point_bracket() -> str:
    """Bold T( . ) bracket with centered orange dot = x*. Minimal, highly mathematical."""
    W, H = 480, 600
    cx, cy = 240, 240
    R = 200
    out = svg_header(W, H, "certifip — fixed-point bracket",
                      "Minimal: a bold T( . ) bracket centred in the badge with an orange filled dot = x*. The dot occupies the position of T's argument because the argument IS the fixed point.")
    out += f'  <rect width="{W}" height="{H}" fill="#ffffff"/>\n'
    out += badge_frame(cx, cy, R)

    # Composition: italic T followed by ( · ) with the dot as the only "argument"
    # Centre the whole T(·) group horizontally around (cx, cy).
    group_dx = cx - 100   # left edge of the composition

    # Italic "T" — moderate size, filled navy
    out += (
        f'  <g font-family="Fraunces, Playfair Display, Georgia, serif" font-size="150" '
        f'font-weight="700" font-style="italic" fill="{NAVY}">\n'
        f'    <text x="{group_dx}" y="{cy + 50}">T</text>\n'
        f'  </g>\n'
    )
    # Opening paren at a smaller, more balanced size
    out += (
        f'  <g font-family="Fraunces, Georgia, serif" font-size="140" font-weight="500" fill="{NAVY}">\n'
        f'    <text x="{group_dx + 85}" y="{cy + 48}">(</text>\n'
        f'  </g>\n'
    )
    # Closing paren
    out += (
        f'  <g font-family="Fraunces, Georgia, serif" font-size="140" font-weight="500" fill="{NAVY}">\n'
        f'    <text x="{group_dx + 165}" y="{cy + 48}">)</text>\n'
        f'  </g>\n'
    )

    # Central orange dot (= x*) — larger, more commanding
    dot_x = group_dx + 138
    dot_y = cy
    out += f'  <circle cx="{dot_x}" cy="{dot_y}" r="22" fill="{ORANGE}"/>\n'
    out += f'  <circle cx="{dot_x}" cy="{dot_y}" r="32" fill="none" stroke="{ORANGE}" stroke-width="1.8" opacity="0.5"/>\n'
    out += f'  <circle cx="{dot_x}" cy="{dot_y}" r="44" fill="none" stroke="{ORANGE}" stroke-width="1.0" opacity="0.28"/>\n'
    out += f'  <circle cx="{dot_x}" cy="{dot_y}" r="58" fill="none" stroke="{ORANGE}" stroke-width="0.6" opacity="0.15"/>\n'

    # Equality below, in mono — the argument of T IS x
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="24" font-weight="500" '
        f'fill="{NAVY}" letter-spacing="0.8" text-anchor="middle">\n'
        f'    <text x="{cx}" y="{cy + 135}">= x</text>\n'
        f'  </g>\n'
    )

    # Scattered navy micro-dots in upper left as "iterates approaching the fixed point"
    for k in range(18):
        angle_deg = 205 + (k * 7) % 55
        a = math.radians(angle_deg)
        r = 170 - k * 4
        px = cx + r * math.cos(a) + (k * 3 % 7 - 3)
        py = cy + r * math.sin(a) + (k * 5 % 7 - 3)
        sz = 1.6 + 1.6 * (k / 17)
        op = 0.3 + 0.35 * (k / 17)
        out += f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="{sz:.2f}" fill="{NAVY}" opacity="{op:.2f}"/>\n'

    # Wordmark
    out += wordmark(W // 2, 520, "certifip", 64)
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="12" '
        f'fill="{NAVY_MUTED}" letter-spacing="3" text-anchor="middle">\n'
        f'    <text x="{W // 2}" y="560">T  BRINGS  x  TO  ITSELF</text>\n'
        f'  </g>\n'
    )
    out += "</svg>\n"
    return out


# ---------- Concept E — Orbital rings ----------
def orbital_rings() -> str:
    """Concentric arc rings of decreasing radius, iterate dots on each, orange centre = x*."""
    W, H = 480, 600
    cx, cy = 240, 240
    R = 200
    out = svg_header(W, H, "certifip — orbital rings",
                      "Concentric arc rings in navy of geometrically decreasing radius, each carrying an iterate dot. The innermost dot is orange: the fixed point. Reads as a visualisation of geometric contraction.")
    out += f'  <rect width="{W}" height="{H}" fill="#ffffff"/>\n'
    out += badge_frame(cx, cy, R)

    # Rings: radii decreasing geometrically
    radii = [170, 135, 107, 85, 67, 53, 42, 33]
    # Colors: navy → orange gradient
    nr, ng, nb = 0x1a, 0x2b, 0x4a
    orr, og, ob = 0xe8, 0x74, 0x3c
    for i, radius in enumerate(radii):
        t = i / (len(radii) - 1)
        r = int(nr * (1 - t) + orr * t)
        g = int(ng * (1 - t) + og * t)
        b = int(nb * (1 - t) + ob * t)
        col = f"#{r:02x}{g:02x}{b:02x}"
        sw = 1.4 + 0.8 * (1 - t)
        op = 0.35 + 0.55 * (1 - t)
        # Draw arc from -160° to +20° (open to the right)
        start_deg = -160
        end_deg = 20
        sa = math.radians(start_deg)
        ea = math.radians(end_deg)
        sx = cx + radius * math.cos(sa)
        sy = cy + radius * math.sin(sa)
        ex = cx + radius * math.cos(ea)
        ey = cy + radius * math.sin(ea)
        # large-arc flag: span is 180° so could go either way; we want the minor arc through the top
        out += (
            f'  <path d="M {sx:.1f},{sy:.1f} A {radius},{radius} 0 1 1 {ex:.1f},{ey:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="{sw:.2f}" opacity="{op:.2f}" stroke-linecap="round"/>\n'
        )
        # Iterate dot on each ring at angle 0 (far right of the arc)
        dot_angle = math.radians(end_deg)
        dx = cx + radius * math.cos(dot_angle)
        dy = cy + radius * math.sin(dot_angle)
        sz = 3.5 + 2.5 * t
        out += f'  <circle cx="{dx:.1f}" cy="{dy:.1f}" r="{sz:.2f}" fill="{col}" opacity="0.95"/>\n'
        # Small k=i label next to the dot (only for outer 4 rings)
        if i < 4:
            out += (
                f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="11" fill="{col}" opacity="0.75">\n'
                f'    <text x="{dx + 10:.1f}" y="{dy + 4:.1f}">x<tspan font-size="8" baseline-shift="-25%">{i}</tspan></text>\n'
                f'  </g>\n'
            )

    # Central fixed point
    out += f'  <circle cx="{cx}" cy="{cy}" r="10" fill="{ORANGE}"/>\n'
    out += f'  <circle cx="{cx}" cy="{cy}" r="16" fill="none" stroke="{ORANGE}" stroke-width="1.4" opacity="0.5"/>\n'
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="12" font-weight="600" fill="{ORANGE}">\n'
        f'    <text x="{cx - 10}" y="{cy - 20}">x*</text>\n'
        f'  </g>\n'
    )

    # Radial decay annotation on the bottom right (ASCII fallback)
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="11" fill="{NAVY_MUTED}">\n'
        f'    <text x="280" y="395">||x<tspan font-size="8" baseline-shift="-25%">k</tspan> &#8722; x*|| &#8804; L<tspan font-size="8" baseline-shift="30%">k</tspan> ||x<tspan font-size="8" baseline-shift="-25%">0</tspan> &#8722; x*||</text>\n'
        f'  </g>\n'
    )

    # Wordmark
    out += wordmark(W // 2, 520, "certifip", 64)
    out += (
        f'  <g font-family="JetBrains Mono, Consolas, monospace" font-size="12" '
        f'fill="{NAVY_MUTED}" letter-spacing="3" text-anchor="middle">\n'
        f'    <text x="{W // 2}" y="560">GEOMETRIC  CONTRACTION,  CERTIFIED</text>\n'
        f'  </g>\n'
    )
    out += "</svg>\n"
    return out


# ---------- main ----------
def main() -> None:
    concepts = {
        "graphic-A-attractor-c.svg": attractor_c(),
        "graphic-B-spiral-collapse.svg": spiral_collapse(),
        "graphic-C-converging-field.svg": converging_field(),
        "graphic-D-fixed-point-bracket.svg": fixed_point_bracket(),
        "graphic-E-orbital-rings.svg": orbital_rings(),
    }
    for name, content in concepts.items():
        (OUT / name).write_text(content, encoding="utf-8")
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
