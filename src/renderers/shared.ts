export type Engine = 'webgpu' | 'webgl2' | 'auto'

export type HeatmapOptions = {
  engine?: Engine
  extent?: { xMin: number, xMax: number, yMin: number, yMax: number }
  gridSize?: { width: number, height: number }
  kernelRadiusPx?: number
}

export type HeatmapData = {
  x: Float32Array
  y: Float32Array
  /**
   * Optional per-point value, like heatmap.js `value`.
   * If provided, it is min/max normalized per dataset to [0,1] before rendering.
   */
  w?: Float32Array
}

export type Heatmap = {
  setData: (data: HeatmapData) => void
  render: (opts?: { progressive?: boolean }) => Promise<void>
  dispose: () => void
}

/** CPU-side normalization shared by both renderers */
export function buildPointBuffer(
  data: HeatmapData,
  extent: { xMin: number, xMax: number, yMin: number, yMax: number }
): { pts: Float32Array, count: number } {
  if (data.x.length !== data.y.length) throw new Error('x and y length mismatch')
  const n = data.x.length

  const pts = new Float32Array(n * 3)
  const { xMin, xMax, yMin, yMax } = extent

  const hasW = !!data.w && data.w.length === n

  // heatmap.js-style: normalize w to [0,1] using dataset min/max
  let minW = 0
  let maxW = 1

  if (hasW) {
    minW = Infinity
    maxW = -Infinity
    const ww = data.w!
    for (let i = 0; i < n; i++) {
      const v = ww[i]
      if (v < minW) minW = v
      if (v > maxW) maxW = v
    }
    if (!isFinite(minW) || !isFinite(maxW) || maxW === minW) {
      minW = 0
      maxW = 1
    }
  }

  const rangeW = maxW - minW || 1

  for (let i = 0; i < n; i++) {
    const xn = (data.x[i] - xMin) / (xMax - xMin || 1)
    const yn = (data.y[i] - yMin) / (yMax - yMin || 1)

    let wNorm = 1
    if (hasW) {
      const raw = data.w![i]
      wNorm = (raw - minW) / rangeW
      if (!Number.isFinite(wNorm)) wNorm = 0
      if (wNorm < 0) wNorm = 0
      if (wNorm > 1) wNorm = 1
    }

    const o = i * 3
    pts[o + 0] = xn
    pts[o + 1] = yn
    pts[o + 2] = wNorm
  }

  return { pts, count: n }
}
