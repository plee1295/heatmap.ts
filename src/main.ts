// src/main.ts
import {
  createHeatmap as createCoreHeatmap,
  type Heatmap,
  type HeatmapOptions,
  type HeatmapData,
  type Engine
} from './heatmap.js'
import {
  makeDemoPoints,
  type DemoDataOptions
} from './demo/demo-data.js'

export type HeatmapAppMode =
  | { kind: 'demo', demo: DemoDataOptions }
  | { kind: 'data', data: HeatmapData }

export type HeatmapAppOptions = {
  canvas: HTMLCanvasElement
  /**
   * Which engine to use:
   * - 'auto' (default): try WebGPU, fall back to WebGL2
   * - 'webgpu': force WebGPU only
   * - 'webgl2': force WebGL2 only
   */
  engine?: Engine
  /**
   * Heatmap renderer options
   * (gridSize, kernelRadiusPx, extent, etc.)
   */
  heatmap?: Omit<HeatmapOptions, 'engine'>
  /**
   * Whether to run in demo mode (auto-generated data)
   * or with user-provided data
   */
  mode: HeatmapAppMode
}

export type HeatmapApp = {
  heatmap: Heatmap
  /**
   * Set arbitrary custom data and re-render
   */
  setData: (data: HeatmapData) => Promise<void>
  /**
   * Only defined in demo mode
   * Re-generates demo points with the same demo options
   */
  rerenderDemo?: () => Promise<void>
  /**
   * Clean up GPU / GL resources
   */
  dispose: () => void
}

/**
 * High-level helper to create a heatmap instance.
 * - Picks engine (auto / webgpu / webgl2)
 * - Applies heatmap renderer options
 * - Supports either: demo mode or user data mode
 */
export async function createHeatmapApp(
  opts: HeatmapAppOptions
): Promise<HeatmapApp> {
  const { canvas, engine, heatmap, mode } = opts

  // Default to 'auto' at the app level
  const resolvedEngine: Engine = engine ?? 'auto'

  const heat = await createCoreHeatmap(canvas, {
    engine: resolvedEngine,
    ...heatmap
  })

  let currentData: HeatmapData

  if (mode.kind === 'demo') {
    currentData = makeDemoPoints(mode.demo)
  } else {
    currentData = mode.data
  }

  heat.setData(currentData)
  await heat.render()

  async function setData(data: HeatmapData) {
    currentData = data
    heat.setData(currentData)
    await heat.render()
  }

  let rerenderDemo: (() => Promise<void>) | undefined
  if (mode.kind === 'demo') {
    rerenderDemo = async () => {
      currentData = makeDemoPoints(mode.demo)
      heat.setData(currentData)
      await heat.render()
    }
  }

  return {
    heatmap: heat,
    setData,
    rerenderDemo,
    dispose() {
      heat.dispose()
    }
  }
}

// Re-export core types so consumers can import everything from one place
export type { Engine, HeatmapOptions, HeatmapData, Heatmap } from './heatmap.js'
