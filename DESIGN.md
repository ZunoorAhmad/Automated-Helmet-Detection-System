# Design system: the "Apple-like" style

This is the visual system used across the Space X / Campus Access dashboard. It is written so the same look can be
carried into another React project. Every value below is taken from the code (`frontend/src/index.css`,
`frontend/src/ui.jsx`, `frontend/src/App.jsx`), so the code is the source of truth if the two ever disagree.

Stack: React 19, Vite, Tailwind CSS v4 (via `@tailwindcss/vite`), and `motion` (the Framer Motion library) for animation.

---

## 1. Principles

- **Calm, light and quiet.** A soft grey page, white cards, one blue accent. Colour is used for meaning, not decoration.
- **Generous radii.** Cards are 28px, inputs 12px, buttons and chips fully round (pill). Nothing looks boxy.
- **Hairline borders plus soft shadow.** Cards have a 1px line at 8% black (10% in dark mode) and a very soft drop shadow.
  No heavy borders, no harsh shadows.
- **Spring motion.** Things settle, they do not snap. Every interactive element responds to a press with a small scale-down.
- **Frosted glass only for chrome.** The top navigation and toast notifications use a blurred translucent surface.
  Content cards do not.
- **Respect the system.** Light and dark follow the OS setting. Reduced-motion users get almost no animation.

---

## 2. Colour tokens

Define these once as CSS variables on `:root`. Components only ever use the variables, never raw hex values.

| Token | Light | Dark | Used for |
|---|---|---|---|
| `--bg` | `#f5f5f7` | `#000000` | Page background |
| `--surface` | `#ffffff` | `#1c1c1e` | Cards, menus, glass base |
| `--surface-2` | `#f5f5f7` | `#2c2c2e` | Inputs, secondary buttons, chips, hover fills |
| `--ink` | `#1d1d1f` | `#f5f5f7` | Primary text |
| `--muted` | `#6e6e73` | `#98989d` | Secondary text, labels, placeholders |
| `--line` | `rgb(0 0 0 / 0.08)` | `rgb(255 255 255 / 0.10)` | Hairline borders |
| `--accent` | `#0071e3` | `#0a84ff` | Primary button, focus ring, links, selected state |
| `--good` | `#1f9d45` | `#30d158` | Success, "present", "match" |
| `--bad` | `#d92d20` | `#ff453a` | Errors, destructive actions, "not recognised" |
| `--warn` | `#b25e09` | `#ff9f0a` | Caution, "check this", "not set up" |
| `--shadow` | `0 1px 2px rgb(0 0 0 / .04), 0 10px 32px rgb(0 0 0 / .06)` | `0 1px 2px rgb(0 0 0 / .4), 0 10px 32px rgb(0 0 0 / .5)` | Card shadow |

Dark mode is applied in two places so it works both automatically and when forced:

```css
:root { /* light values */ }
@media (prefers-color-scheme: dark) {
  :root { /* dark values */ }
}
```

Tinted backgrounds for status are the status colour at low opacity, for example `bg-accent/12`, `bg-good/12`,
`bg-bad/12`, `bg-warn/14`. The text uses the full colour.

**Rules**
- One accent colour per screen. If everything is blue, nothing is important.
- Status colours always appear together with a text label or icon. Never colour alone.
- Do not add gradients, neon colours or glow effects. The only gradient in the system is the loading shimmer.

---

## 3. Typography

- **Font stack:** `-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Segoe UI Variable Display", "Segoe UI", Inter, system-ui, sans-serif`.
  On a Mac or iPhone this is San Francisco. On Windows it falls back to Segoe UI, which looks close but not identical.
  If you want the exact same look everywhere, bundle Inter or SF with `@font-face` and remove the system fallbacks.
- **Body:** 15px, `antialiased`, letter-spacing `-0.011em`, and the stylistic sets `"cv11", "ss01"` for the Apple-like letterforms.
- **Page title (h1):** 34px, semibold (600), tracking tight (`-0.025em`). Example: "Live", "Attendance".
- **Page subtitle:** 15px, muted.
- **Card title (h2):** 19px, semibold, tight tracking.
- **Section label (h3):** 15–18px, semibold.
- **Form label:** 13px, medium (500), muted, with 6px below it.
- **Small print / hints:** 12–13px, muted.
- **Numbers that change** (counters, percentages): use `tabular-nums` so digits do not jump when they change.

Sizes used in the project, in order of size: 34, 28, 26, 22, 21, 19, 17, 15, 14, 13, 12, 11.5. Avoid other sizes.

---

## 4. Spacing, radius, layout

- **Page container:** centred, `max-width: 1280px`, `px-5` (20px side padding), `pt-8`, `pb-16`.
- **Two-column layouts:** `grid lg:grid-cols-[minmax(0,1fr)_380px] gap-6`. The side panel is always 380px.
- **Gap between cards and sections:** 24px (`gap-6`, `space-y-6`). Inside a card: 16–20px.
- **Card padding:** 20px (`p-5`) for compact cards, 24px (`p-6`) for forms, 32px (`p-8`) for the sign-in card.

**Radius scale**

| Use | Radius |
|---|---|
| Cards, large panels, modals | 28px (`rounded-[28px]`) or 32px for modals |
| Photos and video frames inside cards | 16–22px |
| Inputs, menus, list rows | 12–16px (`rounded-xl` / `rounded-2xl`) |
| Buttons, chips, segmented control, avatars | fully round (`rounded-full`) |

**Breakpoints** are Tailwind's defaults. Design for a phone first; the lists collapse to one column below `sm`
and the side panel stacks below `lg`. Remove side-by-side layouts on very small screens.

---

## 5. Elevation and borders

- **Cards:** white surface, 1px `--line` border, `--shadow`. Defined as the `.card` class.
- **Menus and popovers:** `--surface` at 95% opacity, backdrop blur, 1px line, `shadow-2xl`.
- **Glass (top bar, toasts):** `color-mix(in srgb, var(--surface) 72%, transparent)` with `saturate(180%) blur(24px)`
  and a 1px bottom line.
- **Modals:** a dimmed backdrop (`bg-black/50`, `backdrop-blur-sm`) behind a `--bg` panel with `shadow-2xl`.
- **Focus ring:** 2px solid `--accent` with 2px offset, for keyboard users only (`:focus-visible`).
- **Input focus:** 1px `--accent` border plus a 4px soft ring of the accent at 18%.

---

## 6. Components

These are all in `frontend/src/ui.jsx`. Copy the file and the tokens and you have the set.

**Icon**
- Custom inline SVG set, 24×24 viewBox, 1.75 stroke, round caps and joins, `currentColor`.
- Defined as a map of path strings, so adding an icon is one line. Sizes are passed with a Tailwind class (`size-4`, `size-5`).
- Prefer simple outline icons. Do not mix in filled icons.

**Card** — `<Card className="p-6">`. The `.card` class with rounded corners and the shadow.

**Button**
- Pill shape, 14px medium text, `px-4 py-2`.
- Variants:
  - `primary`: accent background, white text, brightens slightly on hover (`hover:brightness-110`).
  - `secondary`: `--surface-2` background, ink text (the default for most actions).
  - `ghost`: accent text on hover fill.
  - `danger`: red text. Destructive actions ask for confirmation first (see "Confirm twice" below).
- Pressing the button scales it to 97% with the spring transition.
- `busy` replaces the content with a small spinner and disables the button.
- Disabled buttons drop to 40% opacity and show a not-allowed cursor.

**Chip** — a small status label. Pill shape, 12px medium text, `px-2.5 py-0.5`.
- Tones: `good`, `bad`, `warn`, `accent`, `neutral`. Each is the status colour at 12–14% background with the full colour text.

**Field and inputs** — use the `.field` class for every text input, textarea and select.
- Full width, `rounded-xl`, `--surface-2` background, `px-3.5 py-2.5`, 15px text, no visible border until focus.
- Pair with `.label` above it. Placeholder text is muted.

**Select** — a custom dropdown, not the browser's native one.
- Opens a floating list with a fade and scale-in (0.18s), selected item has a checkmark, highlighted item fills with accent.
- Flips upward near the bottom of the screen. Works with arrow keys, Enter and Escape.
- Rendered in a portal (`document.body`) so no parent with `overflow: hidden` can clip it.

**Segmented control** — an iOS-style switch.
- A `--surface-2` track with pill segments. The selected segment is a white pill that slides between options using a
  shared `layoutId` and the spring transition. Use one `id` per control so the sliding pills do not conflict.

**Dropzone** — a dashed-border target for files.
- Hover lifts it by 0.5% scale. Dragging over it turns the border accent with a light accent fill.
- Click and keyboard (Enter/Space) both open the file picker.

**Toast** — notifications in the top centre.
- Glass background, pill-ish 16px corners, a coloured dot for the tone, a title and an optional body line.
- Slides in from above with a spring, leaves with a short fade. At most four visible, each auto-dismisses after about 4.5s.

**Skeleton** — loading placeholder with a moving shimmer (`.skeleton`, 1.4s linear loop). Use the same shape as the final content.

**Empty state** — centred icon at 60% opacity, a medium-weight title, and a muted explanation. Always say what to do next.

**Progress ring** — circular progress, 6px stroke, accent colour on a `--surface-2` track, percentage in the centre.

**Animated number** — counts up or down over 0.8s with `tabular-nums`. Use it for totals on dashboards.

**Avatar** — a round 28–44px circle with a single initial, on `--surface` with a soft shadow, or on an ink background for the app mark.

---

## 7. Motion

Motion is what most people mean by "Apple-like", so keep these two curves and use them everywhere.

```js
export const ease = [0.22, 1, 0.36, 1];                                   // smooth deceleration
export const spring = { type: 'spring', stiffness: 380, damping: 32, mass: 0.8 };   // settles without bounce
```

**Usage**
- Press feedback on buttons and tappable cards: `whileTap={{ scale: 0.97 }}` with `spring`.
- Hover lift on drop targets and cards: `whileHover={{ scale: 1.005 }}`, subtle on purpose.
- Page changes: fade and rise 10px in 0.32s, exit fades and drops 6px in 0.12s (`AnimatePresence mode="wait"`).
- Modals and menus: start at 96% scale, 12px below (or 6px above for upward menus), animate to 100%. Leave by shrinking to 97%.
- Lists: new items fade in and rise 8–12px; removed items shrink out. Use `layout` so the rest of the list glides into place.
- Backdrops: fade only, 0.2–0.3s.
- Sliding indicators (segmented control, navigation pill): a shared `layoutId` with `spring`.
- Numbers: `animate()` over 0.8s with `ease`.

**Rules**
- Animate only `transform` and `opacity`. They are cheap and smooth.
- Keep durations under 0.5s for interface feedback. Longer only for large, decorative transitions.
- No bouncing, wobbling or looping animations except the loading shimmer and a live-recording dot.
- Wrap the app in `<MotionConfig reducedMotion="user">` so users who turn off motion in their OS get it.
  The CSS also shortens all animations to near zero under `prefers-reduced-motion`.

---

## 8. Patterns

**Page structure**
```
<header>
  <h1>Page name</h1>            34px, tight
  <p>One line about the page</p> 15px, muted
  <actions on the right>        e.g. "+ Add", segmented control
</header>
<grid: content (1fr) | side panel (380px)>
```

**Navigation bar** — sticky at the top, glass background, 56px tall. Left: app mark and name. Centre: the main navigation
as pills (the active one has a sliding `--surface-2` pill). Right: account menu. Hide labels below `md` and keep icons.

**Confirm twice for destructive actions** — the first click changes the label to "Sure?" (or "Erase everything?") and
turns the button red; a second click within about 3–4 seconds performs the action; otherwise it resets. Avoid `window.confirm`.

**Forms** — one column on phones, two on larger screens. Labels above fields. The primary button is at the bottom left.
Validation messages appear under the field in `--bad`, 13px. Disable the submit button only while required fields are empty.

**Status with colour and words** — a dot plus a chip: green "Present", amber "Check · 62%", red "Not recognised", grey "Not expected".

**Empty and loading states** — always show something: a skeleton while loading, an empty state with a next step when there is no data,
and an error line in `--bad` when a request fails.

**Overlays** — use a portal, close on Escape and on backdrop click, lock nothing else. Focus the first field when it opens.

---

## 9. Accessibility

- Every icon-only button has an `aria-label`. Decorative icons have `aria-hidden`.
- Text contrast: ink on surface and muted on surface both meet WCAG AA in light and dark mode.
  Check any new status colour against its background before using it.
- Keyboard: every control is reachable with Tab. The custom select supports arrow keys, Enter and Escape.
- Focus is always visible (`:focus-visible`).
- Live regions: the toast container uses `aria-live="polite"`.
- Reduced motion: honour `prefers-reduced-motion` (see section 7).
- Never convey status by colour alone.

---

## 10. Porting to another project

1. **Install** the same libraries: `react`, `vite`, `tailwindcss` and `@tailwindcss/vite` (v4), and `motion`.
   Add the Tailwind plugin to `vite.config.js`:
   ```js
   import tailwindcss from '@tailwindcss/vite';
   export default defineConfig({ plugins: [react(), tailwindcss()] });
   ```
2. **Copy the tokens and component classes** from `frontend/src/index.css` into your global stylesheet: the `:root` variables,
   the dark-mode block, the `@theme inline` block, and the `.glass`, `.card`, `.field`, `.label` and `.skeleton` classes.
3. **Copy `frontend/src/ui.jsx`** (icons, Card, Button, Chip, Field, Select, Segmented, Skeleton, Empty, AnimatedNumber,
   ProgressRing, Dropzone, ToastProvider). Keep the `ease` and `spring` exports; every animation uses them.
4. **Wrap the app** in `<MotionConfig reducedMotion="user">` and `<ToastProvider>`.
5. **Build pages from the patterns in section 8**, not from scratch. Reuse the icon set, and add new icons with the same
   24×24 / 1.75 stroke style.
6. **Check** light and dark mode, a phone-width screen, and keyboard-only use before calling a page done.

---

## 11. Checklist for a new screen

- [ ] Page title 34px tight, one-line subtitle in muted text
- [ ] Content in `.card` (28px radius, hairline border, soft shadow)
- [ ] Only the colour tokens above; no raw hex values
- [ ] One accent per screen; status shown with colour and a word
- [ ] Inputs use `.field`, labels use `.label`, buttons use the `Button` variants
- [ ] Press feedback on every tappable element; lists animate in and out
- [ ] Loading shows a skeleton; empty shows a next step; errors show in `--bad`
- [ ] Destructive actions need a second click
- [ ] Works in dark mode, at 375px wide, and with the keyboard alone
- [ ] Numbers that change use `tabular-nums`

---

## 12. Things to avoid

- Native browser `<select>` and `confirm()` dialogs. Use the custom `Select` and the two-click pattern.
- Hard shadows, thick borders, gradients, glows, neon colours.
- Mixing radii on the same card (keep one radius per level).
- Animations longer than about 0.5s for normal interactions, or any that bounce or loop.
- Status conveyed only by colour.
- Hard-coded colours or pixel values scattered through components. Add a token instead.
