import {
  type Heatmap,
  type HeatmapOptions,
  type HeatmapData,
  buildPointBuffer
} from './shared.js'

/** ---------------------------------------------------------
 *  WebGL2 Implementation (fallback engine)
 * -------------------------------------------------------- */

export class WebGl2Renderer implements Heatmap {
  private canvas: HTMLCanvasElement
  private opts: Required<Pick<HeatmapOptions, 'gridSize'>> & HeatmapOptions
  private gl!: WebGL2RenderingContext

  private pointBuf!: WebGLBuffer | null
  private pointCount = 0

  private accumTex!: WebGLTexture | null
  private accumFbo!: WebGLFramebuffer | null

  private quadVbo!: WebGLBuffer | null

  private pointProgram!: WebGLProgram
  private composeProgram!: WebGLProgram

  private uPointRadius!: WebGLUniformLocation | null
  private uPointViewport!: WebGLUniformLocation | null

  private uComposeTex!: WebGLUniformLocation | null

  private dataExtent = { xMin: 0, xMax: 1, yMin: 0, yMax: 1 }
  private kernelRadiusPx = 12

  constructor(canvas: HTMLCanvasElement, opts: HeatmapOptions) {
    this.canvas = canvas
    this.opts = { gridSize: opts.gridSize ?? { width: 512, height: 512 }, ...opts }
    if (opts.extent) this.dataExtent = opts.extent
    if (opts.kernelRadiusPx != null) this.kernelRadiusPx = opts.kernelRadiusPx

    this.pointBuf = null
    this.accumTex = null
    this.accumFbo = null
    this.quadVbo = null
  }

  async init() {
    const gl = this.canvas.getContext('webgl2', {
      premultipliedAlpha: false,
      antialias: false
    }) as WebGL2RenderingContext | null

    if (!gl) throw new Error('WebGL2 not supported in this browser')

    this.gl = gl

    // Need float render target
    const extColorBufferFloat = gl.getExtension('EXT_color_buffer_float')
    if (!extColorBufferFloat) {
      throw new Error('EXT_color_buffer_float not supported in this browser for WebGL2 heatmap')
    }

    this.createAccumTarget()
    this.createPrograms()
    this.createBuffers()
    this.resizeObserver()
  }

  private createAccumTarget() {
    const gl = this.gl
    const { width, height } = this.opts.gridSize!

    const tex = gl.createTexture()
    if (!tex) throw new Error('Failed to create WebGL texture')
    gl.bindTexture(gl.TEXTURE_2D, tex)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)

    // RGBA16F accumulation, using R channel for density
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA16F,
      width,
      height,
      0,
      gl.RGBA,
      gl.HALF_FLOAT,
      null
    )

    const fbo = gl.createFramebuffer()
    if (!fbo) throw new Error('Failed to create WebGL framebuffer')
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo)
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      tex,
      0
    )

    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER)
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      throw new Error('Incomplete framebuffer for heatmap accum')
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null)

    this.accumTex = tex
    this.accumFbo = fbo
  }

  private createPrograms() {
    const gl = this.gl

    const pointVsSrc = `#version 300 es
layout(location = 0) in vec2 aPos;
layout(location = 1) in float aW;

uniform float uRadiusPx;
uniform vec2 uViewportSize;

out float vW;

void main() {
  // positions in [0,1] -> clip space
  vec2 clip = aPos * 2.0 - 1.0;
  // flip Y so 0 is at top (to roughly match WebGPU behavior)
  clip.y = -clip.y;

  gl_Position = vec4(clip, 0.0, 1.0);
  gl_PointSize = uRadiusPx * 2.0;
  vW = aW;
}
`

    const pointFsSrc = `#version 300 es
precision highp float;

in float vW;
out vec4 outColor;

uniform float uRadiusPx;

void main() {
  // gl_PointCoord in [0,1] across the sprite
  vec2 d = gl_PointCoord - vec2(0.5);
  float pointSize = uRadiusPx * 2.0;
  float distPx = length(d) * pointSize;

  float sigma = max(1.0, uRadiusPx * 0.5);
  float g = exp(- (distPx * distPx) / (2.0 * sigma * sigma));

  float val = g * vW;
  outColor = vec4(val, 0.0, 0.0, 1.0);
}
`

    const composeVsSrc = `#version 300 es
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = (aPos + 1.0) * 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`

    const composeFsSrc = `#version 300 es
precision highp float;

in vec2 vUv;
out vec4 outColor;

uniform sampler2D uTex;

vec3 lerp3(vec3 a, vec3 b, float t) {
  return a + (b - a) * t;
}

// Same CRO-style palette as WGSL, with x clamped < 1.0
vec3 cro_heat_color(float t) {
  float x = clamp(t, 0.0, 0.999999);

  vec3 c0 = vec3(0.0, 0.0, 0.0); // background / very cold
  vec3 c1 = vec3(0.0, 0.0, 1.0); // blue
  vec3 c2 = vec3(0.0, 1.0, 0.0); // green
  vec3 c3 = vec3(1.0, 1.0, 0.0); // yellow
  vec3 c4 = vec3(1.0, 0.2, 0.0); // red-orange hot

  float seg = x * 4.0;
  uint idx = uint(floor(seg));
  float frac = fract(seg);

  if (idx == 0u) return lerp3(c0, c1, frac);
  if (idx == 1u) return lerp3(c1, c2, frac);
  if (idx == 2u) return lerp3(c2, c3, frac);
  return lerp3(c3, c4, frac);
}

void main() {
  float raw = texture(uTex, vUv).r;

  // Simple exposure-like tone mapping instead of explicit global max.
  // This keeps it visually similar to the WebGPU soft-max + gamma curve.
  float scale = 0.4;
  float mapped = 1.0 - exp(-raw * scale);

  float gamma = 0.6;
  float t = pow(clamp(mapped, 0.0, 1.0), gamma);

  vec3 rgb = cro_heat_color(t);
  outColor = vec4(rgb, 1.0);
}
`

    this.pointProgram = this.createProgram(pointVsSrc, pointFsSrc)
    this.composeProgram = this.createProgram(composeVsSrc, composeFsSrc)

    // uniforms
    this.uPointRadius = gl.getUniformLocation(this.pointProgram, 'uRadiusPx')
    this.uPointViewport = gl.getUniformLocation(this.pointProgram, 'uViewportSize')
    this.uComposeTex = gl.getUniformLocation(this.composeProgram, 'uTex')
  }

  private createProgram(vsSrc: string, fsSrc: string): WebGLProgram {
    const gl = this.gl

    const vs = gl.createShader(gl.VERTEX_SHADER)
    if (!vs) throw new Error('Failed to create vertex shader')
    gl.shaderSource(vs, vsSrc)
    gl.compileShader(vs)
    if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(vs) || 'Unknown vertex shader error'
      gl.deleteShader(vs)
      throw new Error(`Vertex shader error: ${log}`)
    }

    const fs = gl.createShader(gl.FRAGMENT_SHADER)
    if (!fs) throw new Error('Failed to create fragment shader')
    gl.shaderSource(fs, fsSrc)
    gl.compileShader(fs)
    if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(fs) || 'Unknown fragment shader error'
      gl.deleteShader(vs)
      gl.deleteShader(fs)
      throw new Error(`Fragment shader error: ${log}`)
    }

    const prog = gl.createProgram()
    if (!prog) throw new Error('Failed to create program')
    gl.attachShader(prog, vs)
    gl.attachShader(prog, fs)
    gl.linkProgram(prog)

    gl.deleteShader(vs)
    gl.deleteShader(fs)

    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog) || 'Unknown program link error'
      gl.deleteProgram(prog)
      throw new Error(`Program link error: ${log}`)
    }

    return prog
  }

  private createBuffers() {
    const gl = this.gl

    // point buffer: vec2 pos, float w
    const pointBuf = gl.createBuffer()
    if (!pointBuf) throw new Error('Failed to create point buffer')
    this.pointBuf = pointBuf

    // fullscreen quad for compose
    const quadVbo = gl.createBuffer()
    if (!quadVbo) throw new Error('Failed to create quad buffer')
    this.quadVbo = quadVbo

    gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo)
    const quad = new Float32Array([
      -1, -1,
       1, -1,
      -1,  1,
      -1,  1,
       1, -1,
       1,  1
    ])
    gl.bufferData(gl.ARRAY_BUFFER, quad, gl.STATIC_DRAW)
    gl.bindBuffer(gl.ARRAY_BUFFER, null)
  }

  setData(data: HeatmapData) {
    const { pts, count } = buildPointBuffer(data, this.dataExtent)
    this.pointCount = count

    if (!this.pointBuf) return
    const gl = this.gl

    gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuf)
    gl.bufferData(gl.ARRAY_BUFFER, pts, gl.STREAM_DRAW)
    gl.bindBuffer(gl.ARRAY_BUFFER, null)
  }

  private ensureCanvasSize() {
    const dpr = Math.max(1, window.devicePixelRatio || 1)
    const w = Math.floor(this.canvas.clientWidth * dpr)
    const h = Math.floor(this.canvas.clientHeight * dpr)
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w
      this.canvas.height = h
    }
  }

  async render() {
    this.ensureCanvasSize()
    const gl = this.gl
    if (!this.accumTex || !this.accumFbo || !this.pointBuf || !this.quadVbo) return

    const { width, height } = this.opts.gridSize!

    // 1) Accumulation pass: draw point sprites into float FBO with additive blending
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.accumFbo)
    gl.viewport(0, 0, width, height)
    gl.disable(gl.DEPTH_TEST)
    gl.enable(gl.BLEND)
    gl.blendFunc(gl.ONE, gl.ONE)

    gl.clearColor(0, 0, 0, 0)
    gl.clear(gl.COLOR_BUFFER_BIT)

    if (this.pointCount > 0) {
      gl.useProgram(this.pointProgram)

      const locPos = 0
      const locW = 1

      gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuf)

      const stride = 3 * 4
      gl.enableVertexAttribArray(locPos)
      gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, stride, 0)

      gl.enableVertexAttribArray(locW)
      gl.vertexAttribPointer(locW, 1, gl.FLOAT, false, stride, 2 * 4)

      if (this.uPointRadius) gl.uniform1f(this.uPointRadius, this.kernelRadiusPx)
      if (this.uPointViewport) gl.uniform2f(this.uPointViewport, width, height)

      gl.drawArrays(gl.POINTS, 0, this.pointCount)

      gl.disableVertexAttribArray(locPos)
      gl.disableVertexAttribArray(locW)
      gl.bindBuffer(gl.ARRAY_BUFFER, null)
    }

    gl.disable(gl.BLEND)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)

    // 2) Compose pass: sample accumTex, apply tone mapping + CRO colormap, draw to canvas
    gl.viewport(0, 0, this.canvas.width, this.canvas.height)
    gl.clearColor(0, 0, 0, 1)
    gl.clear(gl.COLOR_BUFFER_BIT)

    gl.useProgram(this.composeProgram)

    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, this.accumTex)
    if (this.uComposeTex) gl.uniform1i(this.uComposeTex, 0)

    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo)
    const locQuadPos = 0
    gl.enableVertexAttribArray(locQuadPos)
    gl.vertexAttribPointer(locQuadPos, 2, gl.FLOAT, false, 0, 0)

    gl.drawArrays(gl.TRIANGLES, 0, 6)

    gl.disableVertexAttribArray(locQuadPos)
    gl.bindBuffer(gl.ARRAY_BUFFER, null)
    gl.bindTexture(gl.TEXTURE_2D, null)
  }

  dispose() {
    const gl = this.gl
    if (this.pointBuf) gl.deleteBuffer(this.pointBuf)
    if (this.quadVbo) gl.deleteBuffer(this.quadVbo)
    if (this.accumTex) gl.deleteTexture(this.accumTex)
    if (this.accumFbo) gl.deleteFramebuffer(this.accumFbo)
  }

  private resizeObserver() {
    const ro = new ResizeObserver(() => {
      // nothing special to resize accumTex here, but you *could*
      // re-create accum target if you want it to track canvas size
      this.render()
    })
    ro.observe(this.canvas)
  }
}
