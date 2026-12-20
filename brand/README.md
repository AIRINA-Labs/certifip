# brand/

Identity assets for **certifip**.

## Contents

- `wordmark.svg` — light-ground typographic wordmark (working default).
- `wordmark-mono.svg` — dark-ground variant of the working default.
- `concept-01-mono-accent.svg` — concept 1: JetBrains Mono, navy body, orange `ip` tail.
- `concept-02-editorial-serif.svg` — concept 2: Fraunces italic, cream ground, serif register.
- `concept-03-geometric-dot.svg` — concept 3: Inter medium, trailing orange fixed-point dot.
- `concept-04-stacked-equation.svg` — concept 4: stacked `x = T(x)` over bold wordmark.
- `concept-05-boxed-mono.svg` — concept 5: terminal-prompt boxed mono with chevron.
- `preview.html` — side-by-side gallery of all five concepts, loads Google Fonts.
- `logo-brief.md` — brief for a professional designer to produce the final mark.

## Status

The SVGs are **typographic placeholders**. They are deliberately conservative: safe-license open fonts, no illustrative marks, scalable at any size. Pick one of the five concepts by copying it over `wordmark.svg`, then produce a matching dark variant for `wordmark-mono.svg`.

Hand-coded graphic marks have reliably underperformed in this project's history; the final identity should be commissioned from a professional designer against `logo-brief.md`.

## Palette (new — navy + orange)

| Role                 | Value      | Use                                         |
| -------------------- | ---------- | ------------------------------------------- |
| Navy (primary)       | `#1a2b4a`  | wordmark body, structure, rules             |
| Orange (accent)      | `#e8743c`  | accents, highlights, the fixed-point dot    |
| Muted navy           | `#4a5a76`  | subtitles, metadata                         |
| Ink (dark ground)    | `#0f172a`  | background for the dark wordmark variant    |
| Cream (editorial)    | `#fdfbf6`  | background for the serif editorial concept  |

## Clear-space, minimum sizes

Until the final identity ships, provisional rules:

- Clear space: half the wordmark's cap height on all four sides.
- Minimum width: 160 px on screen, 24 mm in print.
- Do not stretch, skew, rotate, or recolour beyond the two provided variants and the five concepts.

## Preview

Open `preview.html` in a browser. The gallery loads JetBrains Mono, IBM Plex Mono, Inter, and Fraunces from Google Fonts, so the five concepts render exactly as designed regardless of what is installed locally.
