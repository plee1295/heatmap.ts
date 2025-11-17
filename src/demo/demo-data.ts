// src/demo-data.ts
import type { HeatmapData } from '../heatmap.js'

export type DemoDataOptions = {
  /**
   * Total number of points to generate
   */
  points: number
  /**
   * Number of clusters (blobs)
   * default: 6
   */
  clusters?: number
  /**
   * Minimum cluster spread radius
   * default: 0.06
   */
  minSpread?: number
  /**
   * Maximum cluster spread radius
   * default: 0.18
   */
  maxSpread?: number
}

/**
 * Generate blob-like clustered demo points
 * within [0,1] x [0,1]
 */
export function makeDemoPoints(opts: DemoDataOptions): HeatmapData {
  const points = opts.points
  const clusterCount = opts.clusters ?? 6
  const minSpread = opts.minSpread ?? 0.06
  const maxSpread = opts.maxSpread ?? 0.18

  const x = new Float32Array(points)
  const y = new Float32Array(points)

  const centers = Array.from({ length: clusterCount }, () => ({
    cx: Math.random(),
    cy: Math.random(),
    s: minSpread + Math.random() * (maxSpread - minSpread)
  }))

  for (let i = 0; i < points; i++) {
    const c = centers[Math.floor(Math.random() * clusterCount)]

    let dx = 0
    let dy = 0
    while (true) {
      const ux = Math.random() * 2 - 1
      const uy = Math.random() * 2 - 1
      const d2 = ux * ux + uy * uy
      if (d2 <= 1) {
        const rScale = Math.sqrt(Math.random())
        dx = ux * rScale
        dy = uy * rScale
        break
      }
    }

    const px = c.cx + dx * c.s
    const py = c.cy + dy * c.s

    x[i] = Math.min(0.999, Math.max(0, px))
    y[i] = Math.min(0.999, Math.max(0, py))
  }

  return { x, y }
}
