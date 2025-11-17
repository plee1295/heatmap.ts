import {
  type Engine,
  type Heatmap,
  type HeatmapOptions,
} from './renderers/shared.js'

import { WebGpuRenderer } from './renderers/webgpu.js'
import { WebGl2Renderer } from './renderers/webgl2.js'

export * from './renderers/shared.js'

export async function createHeatmap(
  canvas: HTMLCanvasElement,
  opts: HeatmapOptions = {}
): Promise<Heatmap> {
  const engine = opts.engine ?? 'auto'

  // Explicit engines behave exactly like before
  if (engine === 'webgpu') {
    const impl = new WebGpuRenderer(canvas, opts)
    await impl.init()
    return impl
  }

  if (engine === 'webgl2') {
    const impl = new WebGl2Renderer(canvas, opts)
    await impl.init()
    return impl
  }

  // -----------------------------
  // engine === 'auto' (or default)
  // -----------------------------

  // Guard SSR / non-browser just in case
  const hasNavigator = typeof navigator !== 'undefined'
  const hasWebGPU =
    hasNavigator &&
    'gpu' in navigator &&
    // TS-safe access
    (navigator as any).gpu != null

  // 1) Try WebGPU first if it’s present
  if (hasWebGPU) {
    try {
      const impl = new WebGpuRenderer(canvas, { ...opts, engine: 'webgpu' })
      await impl.init()
      console.info('[gpu-heatmap] Using WebGPU engine (auto)')
      return impl
    } catch (err) {
      console.warn('[gpu-heatmap] WebGPU init failed, falling back to WebGL2', err)
    }
  } else {
    console.info('[gpu-heatmap] WebGPU not available, trying WebGL2')
  }

  // 2) Fallback to WebGL2
  try {
    const impl = new WebGl2Renderer(canvas, { ...opts, engine: 'webgl2' })
    await impl.init()
    console.info('[gpu-heatmap] Using WebGL2 engine (fallback)')
    return impl
  } catch (err) {
    console.error('[gpu-heatmap] WebGL2 fallback also failed', err)
    throw new Error('No compatible rendering engine found (WebGPU and WebGL2 both unavailable or failed to init)')
  }
}
