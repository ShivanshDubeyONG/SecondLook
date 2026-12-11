# SecondLook — Visual Design System

Status: the design language of the frontend from the visual-design phase (D55) onward. It governs appearance only. Wording, data, states and behaviour are fixed by `docs/UI_BEHAVIOUR.md` and `docs/PRODUCT_SPEC.md` and do not change for design reasons.

## 1. Thesis: Double Vision

SecondLook is a local scientific instrument that lets someone look at an answer twice. The visual world is a **retro scientific field manual crossed with an editorial poster and a spatial data instrument**.

The signature is **double vision**: one confident object shown together with its second contour. It appears as:

- the brand mark: a face doing a double take, one brow level and one raised (D57);
- offset outline echoes behind key type;
- a second ring displaced by the estimated risk;
- five parallel sample traces that split and converge;
- misregistered print plates behind a warning.

Every page should say "look again" before a word is read.

What it is not: a chatbot, an AI-magic product, a monitoring dashboard or a truth detector. Nothing in the visual language suggests that an answer is verified.

## 2. References and anti-references

| Source | Taken | Left behind |
|---|---|---|
| Editorial surf-club poster (warm paper, navy, condensed type) | Enormous condensed display type, warm paper with deep navy, asymmetric poster composition, large flat illustration plates, confident cropping, fine-print technical labels, printed character (crop marks, double rules) | Surfboards, sun and literal ocean imagery. Waves become token traces, sample trajectories, threshold lines and meaning-group paths. |
| Modular editorial data layout (bento with dark gutters) | Tiles of different sizes on strong dark gutters, large values over very small labels, mini charts inside tiles, one pastel editorial surface | A bento grid everywhere: tiles appear only where real values sit side by side (evidence tracks, Results). |
| Front-end style survey | Editorial brutalism (hard rules, raw type scale), spatial UI (plates and depth through offset, not blur) | Neumorphism and liquid glass: they fight contrast, clarity and scientific trust. |
| Design workflow | Define the language first, use references, inspect the rendered page, iterate from screenshots | The meme presentation. |

**GridPulse is an explicit anti-reference.** It is an operational digital-twin dashboard. SecondLook must not inherit any of its visual DNA:

- a permanent left sidebar;
- a dense top control strip;
- pale-blue selected navigation;
- grids of equal bordered metric cards;
- white rectangles on a grey canvas;
- many small status badges;
- an operations-centre tone;
- empty cards waiting for data;
- grey hairlines around every object;
- clinical geometric-sans corporate type;
- interchangeable "overview" widgets.

At thumbnail scale the two must not be confusable. SecondLook reads as a printed poster or field manual with one instrument on it; GridPulse reads as a control room.

## 3. Typography

Two locally bundled variable families, the same two as before (no new dependency, no font CDN):

- **Bricolage Grotesque Variable**, all standard axes (`wght` 200–800, `wdth` 75–100, `opsz` 12–96). Condensed (`font-stretch: 75%`) heavy cuts are the display voice; the normal width is the reading voice.
- **JetBrains Mono Variable** for every measured value, technical label, index and caption.

| Role | Token | Treatment |
|---|---|---|
| Poster display (Analyze headline, area titles) | `--size-hero`, `--size-display` | 75% width, weight 780–800, optical size 96, leading 0.86–0.9, tracking −0.01em. Set on deliberate line breaks; the second line carries an offset outline echo. |
| Answer | `--size-answer` | 80% width, weight 720, leading 0.95. The largest text in a result. |
| Section title | `--size-section`, `--size-title` | 82% width, weight 740. |
| Case and step numbers | `--size-numeral` | 75% width, weight 800, outline (stroke) or solid, oversized, always `aria-hidden`. |
| Body | `--size-body` 1rem, `--size-reading` 1.1875rem | Normal width, weight 400–450, leading 1.5–1.55. |
| Technical label | `.label` (`--size-label` 0.75rem) | JetBrains Mono, uppercase, tracking 0.08em, weight 500. Never below 12px. |
| Measured value | `.mono` | JetBrains Mono, tabular figures. |

Display type is never centred, never gradient-filled and never letter-spaced open. Uppercase is used only on short mono labels, never on sentences or headings that a reader must parse.

## 4. Colour

Light and dark are designed separately; neither is an inversion of the other.

**Light — "Paper".** Warm cream paper, deep navy ink. Illustration plates are navy with cream linework, like a two-colour print.

**Dark — "Night print".** A navy-black ground, warm cream ink. Illustration plates are cream with navy linework, so the drawing becomes the brightest object on the page.

| Token | Light | Dark | Job |
|---|---|---|---|
| `--paper` | `#efe7d7` | `#0b1019` | Page ground |
| `--surface` / `-2` / `-3` | `#f6f0e4` / `#fbf7ef` / `#e5dcc9` | `#111a28` / `#162133` / `#1d2a40` | Raised planes |
| `--ink` / `-2` / `-3` | `#121c33` / `#394158` / `#565e6e` | `#f1e8d6` / `#c8bfab` / `#a0988a` | Text, three steps |
| `--rule` / `--rule-strong` | `#d3c8b2` / `#9f927a` | `#233047` / `#3d4d6a` | Dividers |
| `--plate` / `--plate-ink` | `#13203a` / `#efe5cf` | `#ece2cc` / `#13203a` | Illustration plates |
| `--gutter-ink` | `#13203a` | `#05080d` | Dark gutters of modular tiles |
| `--accent` (editorial surface) | `#d9d2f4` lavender | `#172235` quiet navy | Editorial surface only (D58) |
| `--focus` | `#5b3fd0` | `#c3b8ff` | Keyboard focus |

### Colour roles (D58)

Colour is assigned by role, not by section. Each role keeps one job in both themes, and text always names what the colour repeats.

| Role | Tokens | Used for | Never used for |
|---|---|---|---|
| Foundation | `--paper`, `--surface*`, `--ink*`, `--rule*`, `--plate*` | The page, text, rules, illustration plates and the major evidence surface (the cream plate on Night print) | Signalling a state |
| Quiet surface | `--accent` with `--accent-ink` | One editorial aside: lavender on Paper, a raised navy with cream ink on Night print | Lines, glyphs, values or anything that could read as a state |
| Routine analytical accent: blue | `--measure`, `--measure-ink`, `--measure-dim`, `--tint-*`, `--state-consistent` | Token data, selections, active analytical marks, ordinary charts, the Consistent state | Warnings, decoration, headings |
| Exceptional accent: coral-orange | `--state-high`, `--state-high-wash`, `--plate-high` | High risk, model-load failure, page errors | Decoration, emphasis of ordinary content, ordinary data |
| Neutral states | `--state-uncertain`, `--state-none` (ink-2 and ink-3 values) | Uncertain (half-filled disc) and Can't tell (broken ring), and quiet notices such as "busy" | A third accent hue |
| Focus | `--focus` | The keyboard focus ring only | Anything else |

Rules:

- Blue is common and quiet; coral-orange is rare and loud, so high risk visibly interrupts the page. They are never given equal weight in one composition.
- Headings and explanatory text are ink. A section is never coloured to make it look important.
- There is no yellow, amber, purple feature panel, green or red. The two tracked figures on the Evidence page (D59) are reproduced byte for byte from the reports and keep their own plotting colours. They are mounted on report paper (`--report-paper`: cream at night, near-white on Paper, with a `--report-paper-rule` edge) and the paper selects each figure's own light variant (`color-scheme: light`; the figures carry a light and a dark variant themselves), so a figure reads as a printed report page in both themes. No figure is filtered, inverted or recoloured.
- **Evidence curves (D59):** each figure has its own full-width band: a lettered question (A "Does abstaining help?", B "Is the deployed risk calibrated?"), one takeaway, an "Open full-size figure" link that opens the unchanged SVG in a new tab, then the figure at no more than its natural 760px and a precise caption. On wide screens (>64rem) the question and takeaway sit in a 14–20rem column beside the figure; narrower, they stack above it.
- States never rely on colour alone: ● Consistent (solid disc, blue), ◐ Uncertain (half-filled disc, neutral), ▲ High risk (triangle, coral-orange), ⊘ Can't tell (ring with a slash, neutral), always beside the state's name.
- Every state colour has at least 4.5:1 contrast with the page in both themes, and its plate value at least 3:1 with the plate (`frontend/test/colour.test.tsx`).
- Gradients on text, glow, glass and rainbow palettes are prohibited.

## 5. Space, grid and rules

- **Spacing:** a 4px base with the existing `--space-1` to `--space-9` steps.
  - Sections breathe with `--space-8`/`--space-9`.
  - Readings inside a section use `--space-5`/`--space-6`.
- **Grid:** a 12-column editorial grid at ≥64rem, used asymmetrically: 7/5 and 8/4 splits, never 6/6.
  - Narrow screens collapse to one column in source order.
  - The page is never wider than `--page-max` (94rem).
- **Every visible line must connect, divide, contain, encode data or indicate interaction (D62).** A line with none of these roles is removed, however technical it looks: no orphaned stubs, brackets that group nothing, rules that stop at an arbitrary width, lines past their endpoint, or two rules stacked with nothing between them. Graph axes, report-figure geometry, threshold markers, input borders, focus outlines and state glyphs keep their lines.
  - **Shared widths:** `--line-hair` (1px), `--line-strong` (2px) and `--line-heavy` (3px) for every structural rule and frame; each use names its role colour beside the width (`--ink` for section dividers and frames, `--rule-strong` for inset dividers, `--rule` for list hairlines), so the footer's and the plates' remapped colours still apply.
  - **Diagram strokes:** `--diagram-stroke` (1.75) for primary connectors, `--diagram-stroke-2` (1.5) for secondary links, samples and thresholds, `--diagram-node` (2) for node outlines and `--diagram-axis` (2.5) for the risk scale. Arrowheads share one size (6 long, 4 half-wide), stop 4 units (`GAP`) short of what they point at and take their connector's class; plain connectors meet node edges; corners share a 12-unit radius.
- **Rules carry structure; boxes do not.**
  - Hairline (1px `--rule`) between items.
  - Strong rule (2px `--ink`) at the top of a section, spanning the content grid. A rule never repeats the frame or the rule directly above it.
  - **Double rule** (2px + 1px, 3px apart) under the masthead, a printed-masthead echo of the double-vision motif.
- **Colophon (D56):** the footer is a full-bleed printed block: navy with cream type on Paper, a separate deeper surface (`#060a11`) under a 3px ink rule on Night print. The wordmark and honesty line, the privacy line, and the copyright with the version in subordinate mono sit on a 6/3/3 grid. Beneath them, on its own hairline, one quiet "Limitations · 6" button with an open-in-sheet arrow opens the limitations dialog (D58); the footer itself never expands. It stacks at ≤60rem and ≤40rem, and is one column at 320px. No social or repository links.
- **Limitations dialog (D58):** a centred reading sheet up to 40rem wide on desktop, near full width on phones; a 2px ink frame, the title and Close on a heavy rule, then one numbered list (01–06) under hairlines at reading size. It fades in with its backdrop and does not move (a container that holds a control, D57); reduced motion removes the fade.
- **Corners:** sharp geometry. `--radius` 2px, `--radius-lg` 4px. Only short soft labels (the history count, small chips) stay fully rounded.
- **Modular tiles:** used only where real values sit side by side (the three evidence tracks, the Results evidence poster). Tiles differ in size, sit on a dark gutter (`--gutter-ink`, 3px), and at most one tile per group takes the editorial surface.

## 6. Illustration language

- Original SVG in React components, drawn with lines of three weights (1.25, 2, 3.5) on flat plates. No stock art, raster text, canvas-only content, gradients on linework or 3-D.
- Recurring forms:
  - a question node;
  - the lens (two offset rings);
  - an answer baseline with token marks;
  - next-token alternatives as branches whose width stands for share;
  - five sample traces;
  - meaning groups as filled nodes;
  - a separate, unresolved trace in neutral ink;
  - threshold lines as dashed rules;
  - crop and registration marks at plate corners.
- **Opening diagram (D59, replacing the D58 six-step drawing):** the Analyze plate explains the product as two lanes from one question, and it draws the same distinction the risk model makes.
  - **Shared start:** 01 question.
  - **Token risk lane (above):** 02 one answer (word shapes), 03 token signal (one blue bar per token, one surprising token in the stronger blue), then an arrow into the fitted token-only risk score, a scale with its two thresholds and no marker. This lane is the deployed risk model.
  - **Agreement guard lane (below):** 04 five samples branching from one origin, 05 meaning groups (three samples settle into one group, two into a clearly separate one, dashed and neutral), then each group's path turns into one **guard-input junction** (a dot midway between the groups), and one arrow runs from it into the Consistent guard, a decision diamond (D62; this replaces the D59 bracket). Agreement is evidence and gates Consistent; it never enters the score.
  - **06 state:** the lanes meet only here, at one **State junction** (D62). The score's rail leaves the scale's end and feeds every state, with one short branch and arrow per glyph; the guard's link runs from the diamond to the junction at the rail's end, and the junction's only output is Consistent's branch. Nothing crosses, no arrowhead sits on a junction and no line continues past it. The three possible states (● ◐ ▲) form one output column (one row when stacked) and none is selected; coral appears only as the high-risk glyph.
  - **Layout:** when the drawing is wider than 460px the lanes run left to right with the state on the right; narrower (phones, and the narrow two-column plate around 1100px) the same lanes are drawn stacked in a taller drawing, so labels stay at least 11px on screen. Stacked (≤64rem) the plate stays full-bleed with the drawing capped at 35rem, its natural size.
  - **Removed:** the lens rings, crop marks, the right-hand rule that enclosed the drawing, the dotted connector, the travelling marker and every path that crossed a label.
  - **Motion (D60, D61, replacing the 1.55s entrance):** each time the illustration appears (every load or reload, every return to Analyze, start-over and another question) it plays once over 4.2s, in reading order with small overlaps: a 0.2s hold; the question (0.2s, one restrained pulse); the token lane (0.5s; words in generation order, then from 1.2s the token bars rise, the surprising token takes its blue once, the arrow, scale, thresholds and score label draw); the agreement lane (from 1.45s, overlapping the token lane's end; five samples drawn with a stagger toward their two groups); the meaning groups and guard (from 2.55s; the diamond pulses once); the state (from 3.2s; both links reach it, then Consistent, Uncertain and High risk appear in turn with a firmer ease); and the caption's reading rule (4.0–4.2s). Path drawing, opacity, scale from 0.96, labels rising 4px and two pulses to 1.12; no springs, blur, glow or loops. It never loops and does not restart while it stays on screen, including during an analysis. Reduced motion draws the finished frame at once; the finished frame is identical in every case. The stacked layout plays the same timeline in its own top-to-bottom order.
  - **Accessibility:** one `role="img"` whose name states both lanes, that agreement is required for Consistent but is not a risk-model input, that the lanes meet only at the state, and that neither checks truth. One caption block (D62): "Illustration only. Token signals drive the risk score; sample agreement only gates Consistent. Neither checks truth."
- Every drawing is either decorative (`aria-hidden`, beside text that carries its meaning) or informative (`role="img"` with a concise accessible name). Illustrations are labelled once per area as illustrative or conceptual, never as model output.

## 7. Motion

Motion explains the instrument and then stops.

- **Entrance (once):** line traces draw, token bars grow, five sample paths split and settle into their groups, and the two lanes meet at the state. Areas and result states fade in; a container that holds controls never translates, so nothing a person can click is moving (D57).
- **Explaining motion (D56):** each plays once and settles.
  - Page titles reveal through a clip mask and the section rule wipes in.
  - Token bars rise in generation order.
  - The five sample paths leave the question node together and split into their real meaning groups.
  - The risk marker travels from the left end of the scale to its position.
  - The ribbon fades in (it holds a link, so it does not move).
  - The navigation bar slides between Analyze, Evidence and Learn.
  - The brand mark's raised brow lifts into place once on load (the double take) and lifts 1px more on hover or focus.
- **Disclosures (D56):** content opens with a 280ms clip and opacity reveal and 8px of movement; the chevron turns 180°. The trigger never moves and the page never scrolls.
- **Display echo:** the outline echo behind the headline starts in register and slides to its offset once.
- **Analyzing:** while a request is in flight, the brand mark's eyes glance aside and back. The opening illustration rests as its finished diagram; it never loops (D58). The step list draws in once and is then static. No step is marked as current, nothing moves along the list, and there is no percentage; the backend reports no progress.
- **Banned:** floating blobs, particles, pointer-following effects, constant pulsing, rotating decorations, scroll-jacking, parallax, bouncy springs on content, and any animation that delays access to content.
- **Reduced motion:** every CSS animation and transition is removed globally, and Motion components render their final state. The resting state is always the final drawing, so nothing is hidden or missing without motion.

## 8. State semantics

Each result state has its own spatial composition inside one system. Text always names the state; colour and shape repeat it.

| State | Composition |
|---|---|
| Consistent — lower risk | Convergence: the second ring nearly in register, a full continuous blue rule, a filled disc. Calm, never celebratory. |
| Uncertain | Partial split: the second ring visibly displaced, a half-filled disc, the state rule broken into two segments with a gap. |
| High risk — verify | Decisive interruption: a heavy orange rule, an offset warning plane behind the verdict (a misregistered print plate, not an alert box), the "Unverified model answer" heading and the instruction set in full ink. No red, sirens, shaking or flashing. |
| Can't tell | Broken circuit: a single ring with a gap and a slash, a dashed rule ending short. No percentage. |

## 8a. Navigation, disclosures and the mark (D56)

- **Navigation:** two levels. Analyze and Evidence are editorial tabs: condensed labels with a 3px ink bar under the current one. How it works and the Failure lab sit behind one mono "Learn" control with a short leading rule. Learn opens a printed index card: a 2px ink frame with an offset twin, numbered rows (01, 02) and an arrow. On wide screens the card hangs under Learn; at ≤60rem it spans the page under the masthead. There is no scrolling tab rail, no sidebar and no application menu.
- **Disclosures:** one language everywhere.
  - Each trigger is a single full-row button: a mono action word ("View" or "Hide"), the section's own label, an optional count and a framed chevron.
  - The chevron frame inverts on hover and while open.
  - "Section" triggers carry a 2px ink top rule and a display label. "Inline" triggers are compact, with the chevron first.
  - Result sections (Token uncertainty, Five sampled answers, Technical details) keep their heading and summary on the row, with the action word and chevron at the right; the button's hit area is stretched over the whole row.
- **Brand mark (D57, replaces the D56 woven strokes):** a face doing a double take: two filled eyes, a level brow over one and a raised brow over the other, and a short, level, slightly wry mouth. It is a person looking again, sceptical rather than certain, and keeps the double-vision idea in human form (two eyes, two unequal brows). The mouth is never a smile, so the mark never reads as reassurance beside a risk estimate. Round strokes, one colour (`currentColor`), no internal cuts, so it stays legible at 16, 24 and 32px without a separate small-size drawing. The SVG favicon repeats it in navy, or in cream under a dark colour scheme.
- **Lockup (D58):** in the masthead the mark is 31px (28px on phones, 27px at 320px) with a 10px gap before a 1.75rem condensed wordmark; strokes are 2.5 units (mouth 2.3, eyes r 2.5). The masthead carries no readiness indicator.
- **Analysis workspace:** the result's three readings use only the result's own values.
  - **Token profile:** one bar per token, its height the token's surprisal, on a fixed scale with a clip mark beyond it. Hovering, focusing or choosing a bar shows its exact values and its top recorded next-token alternatives. The bars are a single tab stop: arrow keys move between them, and Home and End jump to the ends.
  - **Five-sample constellation:** the five samples traced from the question node into their real meaning groups, with the sample text listed per group.
  - **Risk position:** the raw score on the frozen thresholds, with each region's group-level final-test observed error labelled as such.
  - Nothing implies the majority is correct, and no per-feature contribution is drawn.

## 9. Mobile, zoom and access

- **Widths:** designed at 1440, 390 and 320 CSS px and at 200% zoom.
  - Display sizes clamp so no word overflows at 320px.
  - Plates scale with the viewport.
  - Grids collapse to one column in DOM order.
- **Touch and focus:** every control has a 44px target on touch screens. Focus is a 2px lavender-violet outline with a 2px offset, distinct from every state colour.
- **Reading order:** DOM order is reading order; asymmetric desktop placement uses grid areas only where the visual order matches.
- **Forced colours:** marks fall back to `CanvasText`.

## 10. Prohibited patterns

- A sidebar, dashboards of equal cards, pale-blue selected navigation.
- Glassmorphism, neumorphism, glow, blur, text shadows, blend modes, CSS `url()` textures and remote assets (the bundle test bans them).
- Box shadows other than a hairline ring or the two depth tokens (the bundle test bans them). Offset planes are drawn with pseudo-elements, not shadows.
- Gradient text, purple SaaS gradients, rainbow palettes, green or red verdict colours, check marks or crosses as verdicts.
- Invented metrics, synthetic examples presented as results, fake progress, percentages while analyzing.
- Rewritten, duplicated or "improved" copy. Wording is locked by `docs/UI_BEHAVIOUR.md`.
