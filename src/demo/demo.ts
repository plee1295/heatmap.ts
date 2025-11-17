// src/demo.ts
import {
  createHeatmapApp,
  type Engine
} from '../main.js'
import type { DemoDataOptions } from './demo-data.js'

const canvas = document.querySelector('#heat') as HTMLCanvasElement
const engineSel = document.querySelector('#engine') as HTMLSelectElement
const statusEl = document.querySelector('#status') as HTMLSpanElement
const rerenderBtn = document.querySelector('#rerender') as HTMLButtonElement

let app: Awaited<ReturnType<typeof createHeatmapApp>> | null = null

const demoDefaults: DemoDataOptions = {
  points: 200_000,
  clusters: 10,
  minSpread: 0.06,
  maxSpread: 0.18
}

const supportsWebGPU = 'gpu' in navigator

function setStatus(msg: string) {
  statusEl.textContent = msg
}

async function boot() {
  const selected = engineSel.value as Engine

  // Resolve engine with a tiny bit of UX sugar:
  // - 'auto' → let the library decide
  // - 'webgpu' with no support → fall back to 'webgl2' + info message
  let engine: Engine = selected

  if (!supportsWebGPU && selected === 'webgpu') {
    setStatus('WebGPU not supported — falling back to WebGL2')
    engine = 'webgl2'
  }

  if (app) {
    app.dispose()
    app = null
  }

  try {
    app = await createHeatmapApp({
      canvas,
      engine, // 'auto' | 'webgpu' | 'webgl2'
      heatmap: {
        gridSize: { width: 1024, height: 1024 },
        kernelRadiusPx: 14,
        extent: { xMin: 0, xMax: 1, yMin: 0, yMax: 1 }
      },
      mode: {
        kind: 'demo',
        demo: demoDefaults
      }
    })

    setStatus(`engine=${engine}, points=${demoDefaults.points}, grid=1024×1024`)
  } catch (e: any) {
    console.error(e)
    setStatus(e?.message ?? 'Init failed')
  }
}

engineSel.addEventListener('change', () => {
  boot()
})

rerenderBtn.addEventListener('click', async () => {
  if (!app?.rerenderDemo) return
  await app.rerenderDemo()
  setStatus(`rerendered • points=${demoDefaults.points}`)
})

// simple resize: just re-render
window.addEventListener('resize', () => {
  if (!app) return
  app.heatmap.render()
})

boot()
