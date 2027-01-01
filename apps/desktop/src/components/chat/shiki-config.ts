// Theme constants shared by the chat code-block renderer
// (shiki-highlighter.tsx), the lazy highlighter chunk (shiki-block.tsx,
// highlight-engine.ts) and the inline diff renderer. Kept in their own
// dependency-free module so the entry bundle can compute highlight-cache keys
// without importing the highlighter.

// `github-dark-dimmed` is GitHub's lower-contrast dark palette — the vivid
// `github-dark-default` tokens read harsh at our small code size. Shared by the
// inline diff renderer too (see diff-lines.tsx) so code + diffs match.
export const SHIKI_THEME = { dark: 'github-dark-dimmed', light: 'github-light-default' } as const

/** A dark/light pair of theme names that highlight-engine.ts bundles. */
export interface HighlightTheme {
  dark: string
  light: string
}

/** The file preview and its editor: the palette `code-editor-theme.ts` is built from. */
export const SOURCE_VIEW_THEME = { dark: 'github-dark-default', light: 'github-light-default' } as const

/**
 * Cache-key scope for the content-addressed highlight cache. Bump it whenever
 * the rendering (highlighter, themes) changes: a key must never produce a
 * different DOM than the one it was computed with.
 */
const SHIKI_HIGHLIGHT_SCOPE = 'hermes-highlights-v1'

/**
 * Cache scope for one theme pair. Part of the highlight-cache key: a block
 * highlighted under a different theme is a different render.
 */
export function highlightScope(theme: HighlightTheme): string {
  return `${SHIKI_HIGHLIGHT_SCOPE}:${theme.dark}:${theme.light}`
}

/** Structural subset of `@pierre/highlights`'s `ThemedToken` needed for inline styling. */
export interface StyleableToken {
  bgColor?: string
  color?: string
  fontStyle?: number
  htmlStyle?: Record<string, string>
}

/**
 * Convert a syntax-highlighter token into a React-compatible inline style object.
 * Preserves CSS custom properties (`--*`) verbatim and camelCases standard CSS keys;
 * falls back to `bgColor`/`color`/`fontStyle` when `htmlStyle` is absent or empty.
 * Lives in this zero-dep module so callers don't pull `@pierre/highlights` into the entry chunk.
 */
export function tokenStyle(token: StyleableToken): Record<string, string> | undefined {
  if (token.htmlStyle && Object.keys(token.htmlStyle).length > 0) {
    return Object.fromEntries(
      Object.entries(token.htmlStyle).map(([property, value]) => [
        property.startsWith('--')
          ? property
          : property.replace(/-([a-z])/g, (_, letter: string) => letter.toUpperCase()),
        value
      ])
    )
  }

  const style: Record<string, string> = {}
  if (token.bgColor) style.backgroundColor = token.bgColor
  if (token.color) style.color = token.color
  if (token.fontStyle && (token.fontStyle & 1) !== 0) style.fontStyle = 'italic'
  if (token.fontStyle && (token.fontStyle & 2) !== 0) style.fontWeight = '600'
  if (token.fontStyle && (token.fontStyle & 4) !== 0) style.textDecoration = 'underline'
  return Object.keys(style).length > 0 ? style : undefined
}
