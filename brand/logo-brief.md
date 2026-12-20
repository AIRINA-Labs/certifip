# certifip — logo brief

For a professional designer. The SVGs shipping alongside this brief (`wordmark.svg`,
`wordmark-mono.svg`) are provisional typographic placeholders; this document is the
real ask.

## One-line

Design an identity for **certifip**, an open-source Python framework that certifies
whether a mathematical operator is contractive and then iterates it to its fixed point.
The audience is applied mathematicians and machine-learning engineers.

## What certifip *is*, so the mark can mean something

- A library that answers the question "will this iteration converge?" before running it.
- The three fixed-point schemes it ships (Picard, Krasnoselskii-Mann, Halpern) are
  visually distinct trajectories: Picard is a straight exponential collapse to a point,
  KM is a damped spiral, Halpern is a vector field anchored to one point and dragged
  back at every step. The common endpoint — the fixed point $x^{\star}$ — is the
  natural centre of any mark.
- The defining equation is $x = T(x)$. That short equation is probably the strongest
  piece of raw material in the brief.

## Brand essence — five words

- **Rigorous** — the mark should feel built, not drawn.
- **Open** — MIT-licensed, scholarly, not corporate.
- **Mathematical** — the field is applied functional analysis; the mark should
  look at home on a page of theorem numbers, not on a startup pitch deck.
- **Quiet** — certifip is a background utility. The mark should hold a page without
  shouting at it.
- **Modern** — not retro, not nostalgic. A 2025-era technical identity.

## Audience

Primary: ML practitioners who read JMLR / NeurIPS; applied mathematicians who write
in TeX; open-source maintainers who look at package READMEs.

Secondary: the users' colleagues and reviewers who see the mark on a slide or in a
paper figure caption.

## Mark concepts to explore (pick one direction; don't blend)

1. **The fixed-point attractor.** A system of nested or converging strokes whose
   mutual limit is a single point. Reference: the Barnsley fern's attractor
   diagrams; the geometry of Banach's proof sketched as a vignette. Risk: looks
   like a generic swirl if not disciplined.

2. **The equation as a monogram.** Treat $x = T(x)$ as the raw material. A
   stylised ligature of `x`, `=`, `T(x)` that reads both as mathematics and as
   a brand mark. Reference: Herb Lubalin's typographic logos (LSC, Avant Garde);
   Paula Scher's identity work. Highest-risk, highest-reward direction.

3. **The three iteration families as a triptych.** Three small marks (one each
   for Picard, KM, Halpern) sharing a common geometric substrate. The main
   logo is one of the three; the family lives on documentation section headers.
   Reference: the SBB clock hand treatment; the Bauhaus workshop marks.

4. **A monospace lockup with a single geometric accent.** Keep the wordmark
   monospace (the current direction) but replace the naive `fp` colour-shift
   with a single, deliberate geometric element: a subscript dot, a small
   fixed-point glyph, a rule underline with a measured gap. Lowest-risk,
   highest acceptance probability. **Start here if time is short.**

Explore 3 of the 4. We will pick one.

## Typography

- Wordmark and subhead must work in open-license fonts. Candidates:
  - **JetBrains Mono** (SIL OFL) — current placeholder; strong technical register.
  - **IBM Plex Mono** (SIL OFL) — slightly softer, better for mixed-case numerals.
  - **Inter** (SIL OFL) — for any sans-serif sub-element.
  - **Fraunces** (SIL OFL) — if we go editorial-serif for a sub-rule.
- If a typeface pull would be a licensing concern, say so and propose an alternative.
- No display typefaces designed for marketing posters. certifip is a tool, not a
  consumer brand.

## Colour

- **Primary**: navy `#1a2b4a`. Serious, quiet, not showy.
- **Accent**: warm orange `#e8743c`. Signals the convergence event — the arrival at the fixed point — and keeps the mark from reading corporate-blue.
- **Neutral grounds**: `#ffffff` light, `#0f172a` ink, `#fdfbf6` cream (for the editorial direction only).
- One accent colour. Don't introduce a third unless the triptych direction is chosen, in which case it becomes two.
- Avoid anything that reads "fintech blue" or "AI-startup gradient"; avoid rainbow iterations and heat-map palettes.

## Deliverables

1. Three concept sketches, one per direction chosen, PDF or PNG at mark-review
   size (~600 × 400 px).
2. Shortlist refinement: one concept taken to finish.
3. Final mark in:
   - SVG (web, mkdocs, README).
   - PDF (LaTeX `\includegraphics`, high-quality print).
   - PNG at 1x, 2x, 4x (320, 640, 1280 px wide).
   - Monochrome variant (one-colour print, dark-ground use).
4. Small-size legibility test: mark readable at 32 px wide (favicon), 64 px
   (GitHub avatar), 1200 px (GitHub social card).
5. A one-page usage sheet: clear-space rules, minimum sizes, don't-list.

## Timeline and budget

To be discussed. Target: three concept sketches in one week; final files in
three to four weeks.

## Do-not list

- No hands, no gears, no circuits, no 3D cubes, no "AI brain" imagery.
- No swoosh, no "forward motion," no arrows curving into themselves without purpose.
- No abstract molecules, no DNA helices.
- No "symbol for infinity" to represent iteration. It's trite and wrong.
- Nothing that resembles an existing well-known mark in the open-source Python
  ecosystem (NumPy, SciPy, scikit-learn, PyTorch, JAX, Jupyter).

## References the designer should look at

- The SciPy logo (clean, technical, understated).
- The GUDHI library mark (TDA; mathematical register done well).
- Ross King's identity work for Bauhaus-adjacent academic imprints.
- Experimental Jetset's identity for Whitney Museum (one of the best typographic
  identities of the last two decades; not the look, but the discipline).

## Constraints

- Everything must work in a single colour at 32 px.
- Everything must work on both a bright white LaTeX paper figure and a dark
  mkdocs navbar without a second asset swap.
- The mark will sit alongside the `AIRINA-Labs` umbrella brand on repository
  cards; keep that in mind without matching.

## Contact

Project owner: Yaé Ulrich Gaba.
