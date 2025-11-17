import {
  type Heatmap,
  type HeatmapOptions,
  type HeatmapData,
  buildPointBuffer
} from './shared.js'

/** ---------------- WebGPU Implementation ---------------- */

export class WebGpuRenderer implements Heatmap {
  private canvas: HTMLCanvasElement
  private opts: Required<Pick<HeatmapOptions, 'gridSize'>> & HeatmapOptions
  private device!: GPUDevice
  private context!: GPUCanvasContext
  private format!: GPUTextureFormat

  private gridTex!: GPUTexture
  private gridView!: GPUTextureView

  private pointBuf!: GPUBuffer
  private pointCount = 0

  private paramsBuf!: GPUBuffer
  private sampler!: GPUSampler

  private clearBufPipeline!: GPUComputePipeline
  private splatPipeline!: GPUComputePipeline
  private composePipeline!: GPUComputePipeline
  private drawPipeline!: GPURenderPipeline

  // split layouts & groups to avoid writable+sampled hazards
  private computeBGL!: GPUBindGroupLayout
  private renderBGL!: GPUBindGroupLayout
  private computeBG!: GPUBindGroup
  private renderBG!: GPUBindGroup

  private dataExtent = { xMin: 0, xMax: 1, yMin: 0, yMax: 1 }
  private kernelRadiusPx = 12

  // atomic fixed-point grid buffer (one u32 per pixel)
  private gridBuf!: GPUBuffer
  // atomic max over gridBuf each frame
  private maxBuf!: GPUBuffer

  constructor(canvas: HTMLCanvasElement, opts: HeatmapOptions) {
    this.canvas = canvas
    this.opts = { gridSize: opts.gridSize ?? { width: 512, height: 512 }, ...opts }
    if (opts.extent) this.dataExtent = opts.extent
    if (opts.kernelRadiusPx != null) this.kernelRadiusPx = opts.kernelRadiusPx
  }

  async init() {
    if (!('gpu' in navigator) || !navigator.gpu) {
      throw new Error('WebGPU not supported in this browser')
    }

    const gpu = navigator.gpu
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' })
    if (!adapter) throw new Error('No suitable GPU adapter found')

    this.device = await adapter.requestDevice({})

    this.context = this.canvas.getContext('webgpu') as GPUCanvasContext
    if (!this.context) throw new Error('Failed to get WebGPU canvas context')

    const format = gpu.getPreferredCanvasFormat()
    this.format = format
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: 'premultiplied'
    })

    this.createResources()
    this.createPipelines()
    this.createBindGroups()
    this.resizeObserver()
  }

  private createResources() {
    const { width, height } = this.opts.gridSize!

    this.gridTex = this.device.createTexture({
      size: { width, height },
      format: 'r32float',
      usage:
        GPUTextureUsage.STORAGE_BINDING | // compute writes
        GPUTextureUsage.TEXTURE_BINDING   // fragment samples
    })
    this.gridView = this.gridTex.createView({ dimension: '2d' })

    // storage buffer: one u32 per pixel for fixed-point atomic accum
    this.gridBuf = this.device.createBuffer({
      size: width * height * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    })

    // single u32 tracking the max grid value per frame
    this.maxBuf = this.device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    })

    // params: [gridW, gridH, radiusPx, invScale], [xMin,xMax,yMin,yMax]
    this.paramsBuf = this.device.createBuffer({
      size: 8 * 4,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    })

    // placeholder points buffer to satisfy bind groups before setData()
    this.pointBuf = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    })

    // non-filtering sampler is compatible with r32float sampling
    this.sampler = this.device.createSampler({})
  }

  private createPipelines() {
    const clearBufModule = this.device.createShaderModule({ code: wgslClearBuf })
    const splatBufModule = this.device.createShaderModule({ code: wgslSplatBuf })
    const composeModule  = this.device.createShaderModule({ code: wgslCompose })
    const drawModule     = this.device.createShaderModule({ code: wgslDraw })

    // compute layout: params, gridBuf (rw), gridTex (write), points, maxBuf (rw)
    this.computeBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'r32float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } } // maxBuf
      ]
    })

    // render layout: params, maxBuf, sampled texture, non-filtering sampler
    this.renderBGL = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'storage' } }, // maxBuf
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'non-filtering' } }
      ]
    })

    this.clearBufPipeline = this.device.createComputePipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.computeBGL] }),
      compute: { module: clearBufModule, entryPoint: 'main' }
    })

    this.splatPipeline = this.device.createComputePipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.computeBGL] }),
      compute: { module: splatBufModule, entryPoint: 'main' }
    })

    this.composePipeline = this.device.createComputePipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.computeBGL] }),
      compute: { module: composeModule, entryPoint: 'main' }
    })

    this.drawPipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.renderBGL] }),
      vertex: { module: drawModule, entryPoint: 'vs' },
      fragment: { module: drawModule, entryPoint: 'fs', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' }
    })
  }

  private createBindGroups() {
    if (!this.paramsBuf) throw new Error('paramsBuf missing')
    if (!this.gridBuf) throw new Error('gridBuf missing')
    if (!this.pointBuf) throw new Error('pointBuf missing')
    if (!this.gridView) throw new Error('gridView missing')
    if (!this.sampler) throw new Error('sampler missing')
    if (!this.maxBuf) throw new Error('maxBuf missing')

    this.computeBG = this.device.createBindGroup({
      layout: this.computeBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.gridBuf } },
        { binding: 2, resource: this.gridView },     // storage write
        { binding: 3, resource: { buffer: this.pointBuf } },
        { binding: 4, resource: { buffer: this.maxBuf } }
      ]
    })

    this.renderBG = this.device.createBindGroup({
      layout: this.renderBGL,
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf } },
        { binding: 1, resource: { buffer: this.maxBuf } },
        { binding: 4, resource: this.gridView },     // sampled read
        { binding: 5, resource: this.sampler }
      ]
    })
  }

  setData(data: HeatmapData) {
    const { pts, count } = buildPointBuffer(data, this.dataExtent)
    this.pointCount = count

    // pack into vec4 for GPU (x,y,w,_pad)
    const n = count
    const packed = new Float32Array(n * 4)
    for (let i = 0; i < n; i++) {
      const oSrc = i * 3
      const oDst = i * 4
      packed[oDst + 0] = pts[oSrc + 0]
      packed[oDst + 1] = pts[oSrc + 1]
      packed[oDst + 2] = pts[oSrc + 2]
      packed[oDst + 3] = 0
    }

    if (this.pointBuf.size < packed.byteLength) {
      this.pointBuf.destroy()
      this.pointBuf = this.device.createBuffer({
        size: Math.ceil(packed.byteLength / 65536) * 65536,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
      })
      this.createBindGroups()
    }

    this.device.queue.writeBuffer(this.pointBuf, 0, packed)

    const { width, height } = this.opts.gridSize!
    // Fixed-point scaling factor for atomic accum; tuned for ~1e5–1e6 samples
    const INV_SCALE = 1 / 2048

    const params = new Float32Array([
      width, height, this.kernelRadiusPx, INV_SCALE,
      this.dataExtent.xMin, this.dataExtent.xMax, this.dataExtent.yMin, this.dataExtent.yMax
    ])
    this.device.queue.writeBuffer(this.paramsBuf, 0, params)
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
    const encoder = this.device.createCommandEncoder()
    const { width, height } = this.opts.gridSize!

    // 1) clear grid buffer + reset maxBuf
    {
      const pass = encoder.beginComputePass()
      pass.setPipeline(this.clearBufPipeline)
      pass.setBindGroup(0, this.computeBG)
      pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16), 1)
      pass.end()
    }

    // 2) splat points into atomic grid buffer
    if (this.pointCount > 0) {
      const pass = encoder.beginComputePass()
      pass.setPipeline(this.splatPipeline)
      pass.setBindGroup(0, this.computeBG)
      pass.dispatchWorkgroups(Math.ceil(this.pointCount / 256))
      pass.end()
    }

    // 3) compose: buffer → r32float texture, while tracking max in maxBuf
    {
      const pass = encoder.beginComputePass()
      pass.setPipeline(this.composePipeline)
      pass.setBindGroup(0, this.computeBG)
      pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16), 1)
      pass.end()
    }

    // 4) draw full-screen (fragment reads maxBuf to normalize)
    const view = this.context.getCurrentTexture().createView()
    const rpass = encoder.beginRenderPass({
      colorAttachments: [
        { view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }
      ]
    })
    rpass.setPipeline(this.drawPipeline)
    rpass.setBindGroup(0, this.renderBG)
    rpass.draw(6, 1, 0, 0)
    rpass.end()

    this.device.queue.submit([encoder.finish()])
  }

  dispose() {
    this.gridTex.destroy()
    this.gridBuf.destroy()
    this.pointBuf.destroy()
    this.paramsBuf.destroy()
    this.maxBuf.destroy()
  }

  private resizeObserver() {
    const ro = new ResizeObserver(() => this.render())
    ro.observe(this.canvas)
  }
}

/** ---------------- WGSL shaders ---------------- */

const wgslCommon = /* wgsl */`
struct Params {
  gridW: f32, gridH: f32, radiusPx: f32, invScale: f32,
  xMin: f32, xMax: f32, yMin: f32, yMax: f32
}

struct Point { x: f32, y: f32, w: f32, _pad: f32 }
struct Points { data: array<Point> }

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> gridBuf: array<atomic<u32>>;
@group(0) @binding(2) var gridTex: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var<storage, read> points: Points;
// single-element buffer storing max gridBuf value for this frame
@group(0) @binding(4) var<storage, read_write> maxBuf: array<atomic<u32>>;

fn idx2d(x: i32, y: i32, w: i32) -> i32 { return y * w + x; }
`

const wgslClearBuf = /* wgsl */`
${wgslCommon}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(params.gridW);
  let h = i32(params.gridH);
  if (i32(gid.x) >= w || i32(gid.y) >= h) { return; }
  let i = idx2d(i32(gid.x), i32(gid.y), w);
  atomicStore(&gridBuf[i], 0u);

  // one thread resets maxBuf to 0
  if (gid.x == 0u && gid.y == 0u) {
    atomicStore(&maxBuf[0], 0u);
  }
}
`

const wgslSplatBuf = /* wgsl */`
${wgslCommon}

fn gaussian(dist2: f32, sigma: f32) -> f32 {
  let a = -dist2 / (2.0 * sigma * sigma);
  return exp(a);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= arrayLength(&points.data)) { return; }
  let p = points.data[i];

  let gx = i32(clamp(p.x, 0.0, 1.0) * params.gridW);
  let gy = i32(clamp(p.y, 0.0, 1.0) * params.gridH);

  let r = i32(params.radiusPx);
  let sigma = max(1.0, params.radiusPx * 0.5);
  let w = i32(params.gridW);

  for (var dy = -r; dy <= r; dy = dy + 1) {
    for (var dx = -r; dx <= r; dx = dx + 1) {
      let x = gx + dx;
      let y = gy + dy;
      if (x < 0 || y < 0 || x >= i32(params.gridW) || y >= i32(params.gridH)) { continue; }
      let d2 = f32(dx * dx + dy * dy);
      if (d2 > f32(r * r)) { continue; }
      let k = gaussian(d2, sigma) * p.w;
      // fixed-point atomic add
      let inc = u32(max(0.0, round(k / params.invScale)));
      if (inc == 0u) { continue; }
      let idx = idx2d(x, y, w);
      atomicAdd(&gridBuf[idx], inc);
    }
  }
}
`

const wgslCompose = /* wgsl */`
${wgslCommon}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let w = i32(params.gridW);
  let h = i32(params.gridH);
  if (i32(gid.x) >= w || i32(gid.y) >= h) { return; }
  let idx = idx2d(i32(gid.x), i32(gid.y), w);
  let vU = atomicLoad(&gridBuf[idx]);
  let v = f32(vU) * params.invScale;

  // track global max of vU across the grid
  _ = atomicMax(&maxBuf[0], vU);

  textureStore(gridTex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(v, 0.0, 0.0, 0.0));
}
`

const wgslDraw = /* wgsl */`
struct Params {
  gridW: f32, gridH: f32, radiusPx: f32, invScale: f32,
  xMin: f32, xMax: f32, yMin: f32, yMax: f32
}

@group(0) @binding(0) var<uniform> params: Params;
// atomic in storage must be read_write even if we only load
@group(0) @binding(1) var<storage, read_write> maxBuf: array<atomic<u32>>;
@group(0) @binding(4) var gridTexSampled: texture_2d<f32>;
@group(0) @binding(5) var samp: sampler;

struct VSOut { 
  @builtin(position) pos: vec4<f32>, 
  @location(0) uv: vec2<f32> 
};

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> VSOut {
  var pos = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0)
  );
  var uv = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
    vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0)
  );

  var out: VSOut;
  out.pos = vec4<f32>(pos[vi], 0.0, 1.0);
  out.uv = uv[vi];
  return out;
}

// simple lerp helper
fn lerp(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
  return a + (b - a) * t;
}

// Classic CRO-style heatmap: dark -> blue -> green -> yellow -> red
fn cro_heat_color(t: f32) -> vec3<f32> {
  // Avoid x == 1.0 so we don't wrap back to yellow at the very top
  let x = clamp(t, 0.0, 0.999999);

  let c0 = vec3<f32>(0.0, 0.0, 0.0); // background / very cold
  let c1 = vec3<f32>(0.0, 0.0, 1.0); // blue
  let c2 = vec3<f32>(0.0, 1.0, 0.0); // green
  let c3 = vec3<f32>(1.0, 1.0, 0.0); // yellow
  let c4 = vec3<f32>(1.0, 0.2, 0.0); // red-orange hot

  let seg = x * 4.0;
  let idx = u32(floor(seg));
  let frac = fract(seg);

  if (idx == 0u) { return lerp(c0, c1, frac); }
  if (idx == 1u) { return lerp(c1, c2, frac); }
  if (idx == 2u) { return lerp(c2, c3, frac); }
  return lerp(c3, c4, frac);
}

@fragment
fn fs(inf: VSOut) -> @location(0) vec4<f32> {
  let raw = textureSample(gridTexSampled, samp, inf.uv).r;

  // global max stored in fixed-point units
  let maxU = atomicLoad(&maxBuf[0]);
  let maxV = f32(maxU) * params.invScale;

  var t: f32 = 0.0;
  if (maxV > 0.0) {
    // Soft-cap the max so very tiny super-hot regions don't crush everything else.
    let softMax = maxV * 0.7;               // try 0.7, tweak between 0.5–0.9
    let denom = max(softMax, 1e-6);
    let v = clamp(raw / denom, 0.0, 1.0);

    // gamma < 1 boosts midrange so more greens/yellows show up
    let gamma = 0.6;
    t = pow(v, gamma);
  }

  let rgb = cro_heat_color(t);
  return vec4<f32>(rgb, 1.0);
}
`