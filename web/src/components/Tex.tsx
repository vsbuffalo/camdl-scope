import { useMemo } from 'react'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { normalizeTex } from '@/lib/tex'

/**
 * One TeX string rendered by KaTeX: a declaration's `@symbol` (camdl writes
 * it in TeX, as `camdlc render` prints it), or a rendered model's math.
 * `throwOnError: false` renders a malformed expression inline in red instead
 * of failing the view. `display` switches to block (centred) math.
 */
export function Tex({ tex, display = false }: { tex: string; display?: boolean }) {
  const html = useMemo(
    () =>
      katex.renderToString(normalizeTex(tex), {
        throwOnError: false,
        displayMode: display,
        output: 'html',
      }),
    [tex, display],
  )
  return (
    <span
      className={display ? 'block' : 'inline-block'}
      // KaTeX output is sanitized markup for a trusted, model-derived string.
      dangerouslySetInnerHTML={{ __html: html }}
    />
  )
}
