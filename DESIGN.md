# TANAW Design System Specification

Authoritative visual, accessibility, and interaction contract for the TANAW Angat Watershed Monitoring Console (Angular 18 + Leaflet). All UI components, views, and map overlays must follow this specification.

## 1. Aesthetic Direction

- **Posture**: Utilitarian, high-density government GIS operations console inspired by Linear, Stripe, and official hydrologic telemetry terminals.
- **Restraint**: Clean neutral surfaces (`#F2F4EF` canvas, `#FFFFFF` cards), crisp 1px borders, disciplined typography hierarchy, and functional whitespace.
- **Prohibited Patterns**:
  - No neon glows, colored drop shadows, or dark cyber/purple gradient palettes.
  - No glassmorphism blur overdose (`backdrop-filter`) over dense operational data.
  - No decorative emojis, sparkles, floating/bouncing cards, or gratuitous animations.
  - No pill buttons (`border-radius: 999px`) on interactive buttons or controls.
  - No em dashes in user-facing copy; use colons, commas, parentheses, or short hyphens.

## 2. Color Tokens & Verified WCAG Contrast

All text pairings satisfy WCAG 2.1 Level AA (`>= 4.5:1` for normal text, `>= 3.0:1` for large text), and all interactive UI component borders satisfy WCAG 1.4.11 non-text contrast (`>= 3.0:1`, targeted at `>= 4.2:1`).

| Token | Hex | Intended Role |
| :--- | :--- | :--- |
| `--color-basin-navy` | `#1B263B` | Primary header bar, primary CTA fill, map tooltips, high-contrast brand ink |
| `--color-canopy` | `#1B4332` | Primary operational brand accent, focus ring, normal/healthy status ink |
| `--color-canopy-surface` | `#E8F1EC` | Tinted surface for normal/healthy status badges and selected active highlights |
| `--color-moss-strong` | `#3D5E55` | Secondary text, metadata labels, helper hints on `#F2F4EF` and `#FFFFFF` (always use instead of `--color-moss` for text) |
| `--color-watch-amber` | `#D9A441` | Caution accent stroke, map watch markers, dark-surface emblem accent |
| `--color-watch-amber-ink` | `#7A540E` | High-contrast caution/watch text on light and amber-tinted surfaces |
| `--color-watch-amber-surface` | `#FDF6E7` | Surface tint for watch/drawdown caution badges and banners |
| `--color-alert-terracotta` | `#B3451E` | High-alert border, critical map markers, critical action button fill |
| `--color-alert-terracotta-ink` | `#8F3212` | High-contrast alert/critical text on light and terracotta-tinted surfaces |
| `--color-alert-terracotta-surface` | `#FBECE7` | Surface tint for critical/elevated badges and inline error banners |
| `--color-bg` | `#F2F4EF` | Application viewport canvas background |
| `--color-ink` | `#1C2321` | Primary body copy, headings, numeric telemetry values |
| `--color-card-bg` | `#FFFFFF` | Card, table, panel, input, and inspector drawer surface |
| `--color-border` | `#DDE3DC` | Non-interactive structural dividers and hairline separators only |
| `--color-border-subtle` | `#C8D3CD` | Subtle card framing and inactive track boundaries |
| `--color-border-strong` | `#5F746C` | Interactive control borders (inputs, selects, buttons, checkboxes, focusable cards) |

### Verified Contrast Ratios (`contrast-check.py`)

| Pairing (Foreground on Background) | Ratio | Normal Text (4.5:1) | Large / Non-Text (3.0:1) |
| :--- | :--- | :--- | :--- |
| `--color-ink` (`#1C2321`) on `--color-bg` (`#F2F4EF`) | `14.46:1` | PASS | PASS |
| `--color-ink` (`#1C2321`) on `--color-card-bg` (`#FFFFFF`) | `16.01:1` | PASS | PASS |
| `--color-moss-strong` (`#3D5E55`) on `--color-bg` (`#F2F4EF`) | `6.47:1` | PASS | PASS |
| `--color-moss-strong` (`#3D5E55`) on `--color-card-bg` (`#FFFFFF`) | `7.17:1` | PASS | PASS |
| `--color-canopy` (`#1B4332`) on `--color-card-bg` (`#FFFFFF`) | `11.08:1` | PASS | PASS |
| `--color-canopy` (`#1B4332`) on `--color-canopy-surface` (`#E8F1EC`) | `9.61:1` | PASS | PASS |
| `#FFFFFF` on `--color-canopy` (`#1B4332`) | `11.08:1` | PASS | PASS |
| `#FFFFFF` on `--color-basin-navy` (`#1B263B`) | `15.14:1` | PASS | PASS |
| `#A7D7C5` (emblem topo contour) on `--color-basin-navy` (`#1B263B`) | `9.49:1` | PASS | PASS |
| `--color-watch-amber` (`#D9A441`) on `--color-basin-navy` (`#1B263B`) | `6.73:1` | PASS | PASS |
| `--color-watch-amber-ink` (`#7A540E`) on `--color-watch-amber-surface` (`#FDF6E7`) | `6.29:1` | PASS | PASS |
| `--color-watch-amber-ink` (`#7A540E`) on `--color-card-bg` (`#FFFFFF`) | `6.77:1` | PASS | PASS |
| `--color-alert-terracotta-ink` (`#8F3212`) on `--color-alert-terracotta-surface` (`#FBECE7`) | `6.93:1` | PASS | PASS |
| `--color-alert-terracotta-ink` (`#8F3212`) on `--color-card-bg` (`#FFFFFF`) | `7.98:1` | PASS | PASS |
| `--color-alert-terracotta` (`#B3451E`) on `--color-card-bg` (`#FFFFFF`) | `5.55:1` | PASS | PASS |
| `#FFFFFF` on `--color-alert-terracotta` (`#B3451E`) | `5.55:1` | PASS | PASS |
| `--color-border-strong` (`#5F746C`) on `--color-bg` (`#F2F4EF`) | `4.51:1` | PASS | PASS |
| `--color-border-strong` (`#5F746C`) on `--color-card-bg` (`#FFFFFF`) | `5.00:1` | PASS | PASS |

## 3. Typography

- **Font Stack**:
  - UI & Headings (`--font-display`, `--font-body`): `'Public Sans', system-ui, -apple-system, sans-serif` (weights 400, 500, 600, 700).
  - Telemetry, Coordinates, IDs, Units (`--font-mono`): `'IBM Plex Mono', ui-monospace, SFMono-Regular, monospace` (weights 400, 500, 600).
- **Loading**: Loaded via Google Fonts `<link rel="preconnect">` and `<link>` in `frontend/src/index.html` (never via render-blocking CSS `@import`).
- **Strict Minimum Size Floor**: `12px` (`0.75rem`) is the absolute floor across ALL UI text, badges, captions, table headers, and map legends. Never use `8px`, `10px`, or `11px` font sizes.
- **Tabular Numerals**: Apply `.data-mono` with `font-variant-numeric: tabular-nums` to all elevation readouts, hectares, NDVI deltas, confidence scores, UTM coordinates, and discharge figures.

## 4. Spacing Scale & Border Radii

- **8px Base Scale**: Use only the tokenized spacing steps:
  - `--space-1`: `4px`
  - `--space-2`: `8px`
  - `--space-3`: `12px`
  - `--space-4`: `16px`
  - `--space-6`: `24px`
  - `--space-8`: `32px`
  - `--space-12`: `48px`
- **Border Radii**:
  - Badges, status pills, inputs, selects, buttons: `4px` (`--radius-badge` / `--radius-control`).
  - Cards, panels, inspector drawers, modal containers: `8px` (`--radius-card`).
  - Never use pill radii (`999px`) on interactive buttons.

## 5. Four-State Async UI Contract

Every data-driven component or panel must explicitly implement all four states:

1. **Loading**: Pulsing skeleton blocks (`.tanaw-skeleton`) matching the layout geometry of incoming content to prevent Cumulative Layout Shift. Respect `@media (prefers-reduced-motion: reduce)`.
2. **Empty**: Plain-language explanation of why no items appear (e.g., active filter thresholds or sector scope) paired with a concrete reset or primary action button.
3. **Error**: High-contrast inline alert banner (`role="alert"`, `--color-alert-terracotta-ink` on `--color-alert-terracotta-surface`, 1px `--color-alert-terracotta` border) with a clear Retry button. **Never use `window.alert()`, `window.confirm()`, or silent failure.**
4. **Interactive / Submitting**: Disable buttons during in-flight requests (`disabled:opacity-50`, `cursor: not-allowed`) with explicit progress labels (e.g., `Saving...`, `Running Simulation...`) to prevent duplicate submissions.

## 6. Responsive Layout, Touch Targets & Accessibility

- **Skip Link**: Every authenticated shell renders `<a class="skip-link" href="#main-content">Skip to main content</a>` as the first focusable node, targeting `<main id="main-content">`.
- **Keyboard & Focus**: Never strip outlines with naked `outline: none`. All interactive controls must expose a crisp 2px `:focus-visible` outline (`--color-canopy` on light surfaces, `#FFFFFF` on `--color-basin-navy`).
- **Semantic Controls**: Use native `<button>` and `<a>` elements for all interactive actions. Never attach click handlers to `<div>` or `<span>`. Every icon-only button requires an explicit `aria-label`.
- **Touch Target Floor**: On viewports `<= 1024px` and `@media (pointer: coarse)`, every interactive button, nav link, select, and input must maintain a minimum `44px` height/hit target.
- **Map Viewport Protection**: On viewports `< 1280px`, opening the Detection Inspector drawer must automatically collapse the left feed sidebar so the interactive Leaflet map retains at least `55%` of horizontal viewport width.

## 7. Reservoir Operating-Band Semantics

Reservoir gauges visualize official PAGASA / NWRB operating bands rather than raw percentage-of-maximum bars, because Angat Dam alerts on drawdown while Ipo and Bustos Dams alert on spill/gate elevation:

| Reservoir | Display Scale | Min Operating | Watch / Caution Band | Critical / Alert Band | Normal Operating |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Angat Dam** | `160.0 m` to `220.0 m` | `180.0 m` | `< 210.0 m`: **Drawdown Caution** (amber); `>= 212.0 m`: **Spill Watch** (amber) | `< 180.0 m`: **Critical Low** (terracotta) | `210.0 m` to `< 212.0 m` (canopy) |
| **Ipo Dam** | `95.0 m` to `102.0 m` | `98.0 m` | `< 98.0 m`: **Drawdown Caution** (amber) | `>= 100.5 m`: **Spill Watch** (terracotta) | `98.0 m` to `< 100.5 m` (canopy) |
| **Bustos Dam** | `14.0 m` to `18.5 m` | `15.0 m` | `< 15.0 m`: **Drawdown Caution** (amber) | `>= 17.3 m`: **Gate Alert** (terracotta) | `15.0 m` to `< 17.3 m` (canopy) |

## 8. Domain Copy & Language Compliance

- **Temporal Co-Occurrence Terminology**: Always describe dam-level and flood-report links as **"co-occurrence"** or **"in-window co-occurrence"** (14-day window). Never claim direct causation (never write "caused by" or "deforestation triggered flood").
- **Zero Internal Engineering Jargon**: Never expose internal database notes, local ports, or raw schema tokens in the UI. Specifically forbidden in user-facing copy:
  - `NOT IN DB SCHEMA`, `Persisted DB field`, `FastAPI port 8000`, `http://127.0.0.1:8000`
  - Raw snake_case identifiers (`under_review`, `false_positive`, `rule_based`, `san_jose_del_monte`, `habagat_heavy`, `road_proximity`); always pass values through `format.utils.ts`.
- **Simulation Disclosure**: Notification preview/dispatch views must clearly label simulated sends as `Simulation Only` (no real SMS or email carrier dispatch).
