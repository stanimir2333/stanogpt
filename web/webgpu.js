// StanoGPT forward pass on WebGPU.
// Mirrors web/gpt.js (pre-LN transformer, tied embeddings, exact GELU,
// KV-cached causal attention) but every matmul,LayerNorm and attention head
// runs as a compute shader, so the logits stay on the GPU until sampling.

// Firefox's WebGPU implementation can hang while requesting an adapter or a
// device (blocklisted drivers, wedged GPU process, ...). Never let that leave
// the page stuck on "loading": time-box every GPU call and fall back to JS.
const GPU_ADAPTER_TIMEOUT = 5000;
const GPU_DEVICE_TIMEOUT = 6000;
const GPU_INIT_TIMEOUT = 15000;
const GPU_SELFTEST_TIMEOUT = 20000;
const GPU_READBACK_TIMEOUT = 20000;

function withTimeout(promise, ms, label) {
  let timer;
  return Promise.race([
    promise,
    new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error(`${label} timed out after ${ms} ms`)), ms);
    }),
  ]).finally(() => clearTimeout(timer));
}

export async function createWebGPUModel(manifest, buffer) {
  if (typeof navigator === "undefined" || !navigator.gpu) return null;
  let device = null;
  try {
    const adapter = await withTimeout(
      navigator.gpu.requestAdapter({ powerPreference: "high-performance" }),
      GPU_ADAPTER_TIMEOUT,
      "WebGPU adapter request",
    );
    if (!adapter) return null;

    device = await withTimeout(adapter.requestDevice(), GPU_DEVICE_TIMEOUT, "WebGPU device request");
    const info = adapter.info || {};
    const label = [info.vendor, info.architecture].filter(Boolean).join(" · ") || "GPU";

    const model = new GPUModel(manifest, buffer, device);
    await withTimeout(model.init(), GPU_INIT_TIMEOUT, "WebGPU pipeline setup");
    await withTimeout(model.selfTest(), GPU_SELFTEST_TIMEOUT, "WebGPU self-test");
    return { model, label };
  } catch (err) {
    device?.destroy?.();
    console.warn("WebGPU unavailable, falling back to JS:", err);
    return null;
  }
}

const GELU_WGSL = /* wgsl */ `
fn erf(x: f32) -> f32 {
  let s = select(-1.0, 1.0, x >= 0.0);
  let a = abs(x);
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return s * y;
}

fn gelu(x: f32) -> f32 {
  return 0.5 * x * (1.0 + erf(x * 0.7071067811865476));
}
`;

const EMBED_WGSL = /* wgsl */ `
struct U { C: u32, id: u32, p: u32, embOff: u32, posOff: u32 };
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<uniform> u: U;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= u.C) { return; }
  x[i] = w[u.embOff + u.id * u.C + i] + w[u.posOff + u.p * u.C + i];
}
`;

const LN_WGSL = /* wgsl */ `
struct U { C: u32, wOff: u32, bOff: u32, eps: f32 };
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> u: U;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  let n = u.C;
  var i = lid;
  var s = 0.0;
  loop {
    if (i >= n) { break; }
    s = s + x[i];
    i = i + 256u;
  }
  red[lid] = s;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (lid < stride) { red[lid] = red[lid] + red[lid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let mean = red[0] / f32(n);
  workgroupBarrier();

  var v = 0.0;
  i = lid;
  loop {
    if (i >= n) { break; }
    let d = x[i] - mean;
    v = v + d * d;
    i = i + 256u;
  }
  red[lid] = v;
  workgroupBarrier();
  stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (lid < stride) { red[lid] = red[lid] + red[lid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let inv = inverseSqrt(red[0] / f32(n) + u.eps);

  i = lid;
  loop {
    if (i >= n) { break; }
    out[i] = (x[i] - mean) * inv * w[u.wOff + i] + w[u.bOff + i];
    i = i + 256u;
  }
}
`;

const MATVEC_WGSL = /* wgsl */ `
struct U { rows: u32, cols: u32, wOff: u32, bOff: u32, hasBias: u32 };
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> u: U;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let row = wid.x;
  let cols = u.cols;
  let base = u.wOff + row * cols;

  var i = lid;
  var s = 0.0;
  loop {
    if (i >= cols) { break; }
    s = s + w[base + i] * x[i];
    i = i + 256u;
  }
  red[lid] = s;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (lid < stride) { red[lid] = red[lid] + red[lid + stride]; }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (lid == 0u) {
    var o = red[0];
    if (u.hasBias == 1u) { o = o + w[u.bOff + row]; }
    out[row] = o;
  }
}
`;

const ATTN_WGSL = /* wgsl */ `
struct U { C: u32, D: u32, p: u32, scale: f32 };
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> kc: array<f32>;
@group(0) @binding(2) var<storage, read_write> vc: array<f32>;
@group(0) @binding(3) var<storage, read_write> att: array<f32>;
@group(0) @binding(4) var<uniform> u: U;
var<workgroup> sc: array<f32, 512>;
var<workgroup> sh: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let head = wid.x;
  let C = u.C;
  let D = u.D;
  let p = u.p;
  let qo = head * D;
  let n = p + 1u;

  // append this position's K/V slice for this head
  if (lid < D) {
    let kb = p * C + qo + lid;
    kc[kb] = qkv[C + qo + lid];
    vc[kb] = qkv[2u * C + qo + lid];
  }
  workgroupBarrier();

  let qv = qkv[qo + lid];

  for (var q: u32 = 0u; q < n; q = q + 1u) {
    var part = 0.0;
    if (lid < D) { part = qv * kc[q * C + qo + lid]; }
    sh[lid] = part;
    workgroupBarrier();
    var stride = 32u;
    loop {
      if (stride == 0u) { break; }
      if (lid < stride) { sh[lid] = sh[lid] + sh[lid + stride]; }
      workgroupBarrier();
      stride = stride >> 1u;
    }
    if (lid == 0u) { sc[q] = sh[0] * u.scale; }
    workgroupBarrier();
  }

  var maxs = -1e30;
  for (var q: u32 = 0u; q < n; q = q + 1u) { maxs = max(maxs, sc[q]); }
  var sum = 0.0;
  for (var q: u32 = 0u; q < n; q = q + 1u) {
    let e = exp(sc[q] - maxs);
    sc[q] = e;
    sum = sum + e;
  }
  let inv = 1.0 / sum;

  if (lid < D) {
    var acc = 0.0;
    for (var q: u32 = 0u; q < n; q = q + 1u) {
      acc = acc + sc[q] * inv * vc[q * C + qo + lid];
    }
    att[qo + lid] = acc;
  }
}
`;

const ADD_WGSL = /* wgsl */ `
struct U { C: u32 };
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> t: array<f32>;
@group(0) @binding(2) var<uniform> u: U;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= u.C) { return; }
  x[i] = x[i] + t[i];
}
`;

const GELU_APPLY_WGSL = /* wgsl */ `
${GELU_WGSL}
struct U { n: u32 };
@group(0) @binding(0) var<storage, read_write> buf: array<f32>;
@group(0) @binding(1) var<uniform> u: U;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= u.n) { return; }
  buf[i] = gelu(buf[i]);
}
`;

// 32-byte uniform block builder: ["u", 12], ["f", 0.5]
function uniform(...parts) {
  const ab = new ArrayBuffer(32);
  const dv = new DataView(ab);
  let o = 0;
  for (const [kind, value] of parts) {
    if (kind === "u") dv.setUint32(o, value >>> 0, true);
    else dv.setFloat32(o, value, true);
    o += 4;
  }
  return ab;
}

export class GPUModel {
  constructor(manifest, buffer, device) {
    this.manifest = manifest;
    this.cfg = manifest.config;
    this.device = device;
    this.bytes = buffer;
    this.lost = null;
    device.lost?.then?.((info) => {
      this.lost = info;
    });

    const { n_embd: C, n_head: H, n_layer: L, block_size: BS, vocab_size: V } = this.cfg;
    if (H <= 0 || C % H !== 0) throw new Error("bad model config");
    this.C = C;
    this.H = H;
    this.D = C / H;
    this.L = L;
    this.BS = BS;
    this.V = V;
    this.pos = 0;
    this.offsets = {};
    for (const [name, info] of Object.entries(manifest.tensors)) this.offsets[name] = info.offset / 4;
  }

  get params() {
    return this.manifest.params;
  }

  reset() {
    this.pos = 0;
  }

  async init() {
    const device = this.device;
    const { C, L, BS, V } = this;

    const hasErrorScope =
      typeof device.pushErrorScope === "function" && typeof device.popErrorScope === "function";
    if (hasErrorScope) device.pushErrorScope("validation");

    this.weights = device.createBuffer({
      label: "weights",
      size: this.bytes.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.weights, 0, this.bytes);

    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const mk = (label, size, usage = storage) => device.createBuffer({ label, size: Math.max(16, size), usage });

    this.buf = {
      x: mk("x", C * 4),
      xn: mk("xn", C * 4),
      qkv: mk("qkv", 3 * C * 4),
      att: mk("att", C * 4),
      tmp: mk("tmp", C * 4),
      ff: mk("ff", 4 * C * 4),
      logits: mk("logits", V * 4),
    };
    this.kc = [];
    this.vc = [];
    for (let l = 0; l < L; l++) {
      this.kc.push(mk(`kc${l}`, BS * C * 4));
      this.vc.push(mk(`vc${l}`, BS * C * 4));
    }

    this.staging = device.createBuffer({
      label: "logits-readback",
      size: V * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const pipe = (label, code) =>
      device.createComputePipeline({ label, layout: "auto", compute: { module: device.createShaderModule({ label, code }), entryPoint: "main" } });

    this.pipes = {
      embed: pipe("embed", EMBED_WGSL),
      ln: pipe("layernorm", LN_WGSL),
      matvec: pipe("matvec", MATVEC_WGSL),
      attn: pipe("attention", ATTN_WGSL),
      add: pipe("residual-add", ADD_WGSL),
      gelu: pipe("gelu", GELU_APPLY_WGSL),
    };

    const uniforms = (name) => device.createBuffer({ label: name, size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uEmbed = uniforms("u-embed");
    this.uGelu = uniforms("u-gelu");
    this.uAdd = uniforms("u-add");
    this.uAttn = [];
    this.uLn1 = [];
    this.uLn2 = [];
    this.uLnFinal = uniforms("u-ln-final");
    this.uLogits = uniforms("u-logits");
    this.uQkv = [];
    this.uProj = [];
    this.uFf0 = [];
    this.uFf2 = [];

    device.queue.writeBuffer(this.uGelu, 0, uniform(["u", 4 * C]));
    device.queue.writeBuffer(this.uAdd, 0, uniform(["u", C]));

    const bg = (pipeline, entries) =>
      device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });

    const o = this.offsets;
    const W = { buffer: this.weights };
    const B = this.buf;

    device.queue.writeBuffer(
      this.uEmbed,
      0,
      uniform(["u", C], ["u", 0], ["u", 0], ["u", o["token_embedding.weight"]], ["u", o["position_embedding.weight"]]),
    );
    this.bgEmbed = bg(this.pipes.embed, [
      { binding: 0, resource: W },
      { binding: 1, resource: { buffer: B.x } },
      { binding: 2, resource: { buffer: this.uEmbed } },
    ]);

    const layers = [];
    for (let l = 0; l < L; l++) {
      const pre = `blocks.${l}.`;
      const ln1U = uniforms(`u-ln1-${l}`);
      const ln2U = uniforms(`u-ln2-${l}`);
      const qkvU = uniforms(`u-qkv-${l}`);
      const projU = uniforms(`u-proj-${l}`);
      const ff0U = uniforms(`u-ff0-${l}`);
      const ff2U = uniforms(`u-ff2-${l}`);
      const attU = uniforms(`u-attn-${l}`);

      device.queue.writeBuffer(ln1U, 0, uniform(["u", C], ["u", o[pre + "ln1.weight"]], ["u", o[pre + "ln1.bias"]], ["f", 1e-5]));
      device.queue.writeBuffer(ln2U, 0, uniform(["u", C], ["u", o[pre + "ln2.weight"]], ["u", o[pre + "ln2.bias"]], ["f", 1e-5]));
      device.queue.writeBuffer(qkvU, 0, uniform(["u", 3 * C], ["u", C], ["u", o[pre + "attention.qkv.weight"]], ["u", 0], ["u", 0]));
      device.queue.writeBuffer(
        projU,
        0,
        uniform(["u", C], ["u", C], ["u", o[pre + "attention.proj.weight"]], ["u", o[pre + "attention.proj.bias"]], ["u", 1]),
      );
      device.queue.writeBuffer(
        ff0U,
        0,
        uniform(["u", 4 * C], ["u", C], ["u", o[pre + "feed_forward.net.0.weight"]], ["u", o[pre + "feed_forward.net.0.bias"]], ["u", 1]),
      );
      device.queue.writeBuffer(
        ff2U,
        0,
        uniform(["u", C], ["u", 4 * C], ["u", o[pre + "feed_forward.net.2.weight"]], ["u", o[pre + "feed_forward.net.2.bias"]], ["u", 1]),
      );
      device.queue.writeBuffer(attU, 0, uniform(["u", C], ["u", this.D], ["u", 0], ["f", 1 / Math.sqrt(this.D)]));

      layers.push({
        pre,
        ln1U,
        ln2U,
        qkvU,
        projU,
        ff0U,
        ff2U,
        attU,
        bgLn1: bg(this.pipes.ln, [
          { binding: 0, resource: W },
          { binding: 1, resource: { buffer: B.x } },
          { binding: 2, resource: { buffer: B.xn } },
          { binding: 3, resource: { buffer: ln1U } },
        ]),
        bgLn2: bg(this.pipes.ln, [
          { binding: 0, resource: W },
          { binding: 1, resource: { buffer: B.x } },
          { binding: 2, resource: { buffer: B.xn } },
          { binding: 3, resource: { buffer: ln2U } },
        ]),
        bgQkv: bg(this.pipes.matvec, [
          { binding: 0, resource: W },
          { binding: 1, resource: { buffer: B.xn } },
          { binding: 2, resource: { buffer: B.qkv } },
          { binding: 3, resource: { buffer: qkvU } },
        ]),
        bgAttn: bg(this.pipes.attn, [
          { binding: 0, resource: { buffer: B.qkv } },
          { binding: 1, resource: { buffer: this.kc[l] } },
          { binding: 2, resource: { buffer: this.vc[l] } },
          { binding: 3, resource: { buffer: B.att } },
          { binding: 4, resource: { buffer: attU } },
        ]),
        bgProj: bg(this.pipes.matvec, [
          { binding: 0, resource: W },
          { binding: 1, resource: { buffer: B.att } },
          { binding: 2, resource: { buffer: B.tmp } },
          { binding: 3, resource: { buffer: projU } },
        ]),
        bgAdd1: bg(this.pipes.add, [
          { binding: 0, resource: { buffer: B.x } },
          { binding: 1, resource: { buffer: B.tmp } },
          { binding: 2, resource: { buffer: this.uAdd } },
        ]),
        bgFf0: bg(this.pipes.matvec, [
          { binding: 0, resource: W },
          { binding: 1, resource: { buffer: B.xn } },
          { binding: 2, resource: { buffer: B.ff } },
          { binding: 3, resource: { buffer: ff0U } },
        ]),
        bgGelu: bg(this.pipes.gelu, [
          { binding: 0, resource: { buffer: B.ff } },
          { binding: 1, resource: { buffer: this.uGelu } },
        ]),
        bgFf2: bg(this.pipes.matvec, [
          { binding: 0, resource: W },
          { binding: 1, resource: { buffer: B.ff } },
          { binding: 2, resource: { buffer: B.tmp } },
          { binding: 3, resource: { buffer: ff2U } },
        ]),
        bgAdd2: bg(this.pipes.add, [
          { binding: 0, resource: { buffer: B.x } },
          { binding: 1, resource: { buffer: B.tmp } },
          { binding: 2, resource: { buffer: this.uAdd } },
        ]),
      });
    }
    this.layers = layers;

    device.queue.writeBuffer(this.uLnFinal, 0, uniform(["u", C], ["u", o["ln.weight"]], ["u", o["ln.bias"]], ["f", 1e-5]));
    device.queue.writeBuffer(this.uLogits, 0, uniform(["u", V], ["u", C], ["u", o["token_embedding.weight"]], ["u", 0], ["u", 0]));

    this.bgLnFinal = bg(this.pipes.ln, [
      { binding: 0, resource: W },
      { binding: 1, resource: { buffer: B.x } },
      { binding: 2, resource: { buffer: B.xn } },
      { binding: 3, resource: { buffer: this.uLnFinal } },
    ]);
    this.bgLogits = bg(this.pipes.matvec, [
      { binding: 0, resource: W },
      { binding: 1, resource: { buffer: B.xn } },
      { binding: 2, resource: { buffer: B.logits } },
      { binding: 3, resource: { buffer: this.uLogits } },
    ]);

    if (hasErrorScope) {
      const error = await device.popErrorScope();
      if (error) throw new Error(`WebGPU validation failed: ${error.message}`);
    }
  }

  // Runs one real forward pass so a GPU that initialises but cannot execute
  // (invalid pipelines, lost device, broken driver) is rejected up front.
  async selfTest() {
    const logits = await this.step(Math.min(1, this.V - 1), { readLogits: true });
    this.reset();
    if (!logits || logits.length !== this.V) throw new Error("WebGPU self-test returned no logits");
    let nonZero = 0;
    for (let i = 0; i < logits.length; i++) {
      if (!Number.isFinite(logits[i])) throw new Error("WebGPU self-test produced non-finite logits");
      if (logits[i] !== 0) nonZero++;
    }
    if (nonZero === 0) throw new Error("WebGPU self-test produced empty logits");
  }

  // Runs one token through the whole network. Returns logits on the CPU only
  // when readLogits is set; otherwise the GPU keeps going without a readback.
  async step(id, { readLogits = true } = {}) {
    const { C, H, V, D, BS } = this;
    const p = this.pos;
    if (p >= BS) throw new Error("context is full; reset the model");
    if (this.lost) throw new Error(`WebGPU device lost: ${this.lost.message || this.lost.reason || "unknown"}`);

    const device = this.device;
    const B = this.buf;
    const o = this.offsets;
    const q = device.queue;

    q.writeBuffer(this.uEmbed, 0, uniform(["u", C], ["u", id], ["u", p], ["u", o["token_embedding.weight"]], ["u", o["position_embedding.weight"]]));
    for (const layer of this.layers) {
      q.writeBuffer(layer.attU, 0, uniform(["u", C], ["u", D], ["u", p], ["f", 1 / Math.sqrt(D)]));
    }

    const enc = device.createCommandEncoder({ label: `token ${id}` });
    const pass = enc.beginComputePass({ label: "forward" });
    const run = (pipeline, group, count) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(count);
    };

    run(this.pipes.embed, this.bgEmbed, Math.ceil(C / 64));

    for (const layer of this.layers) {
      run(this.pipes.ln, layer.bgLn1, 1);
      run(this.pipes.matvec, layer.bgQkv, 3 * C);
      run(this.pipes.attn, layer.bgAttn, H);
      run(this.pipes.matvec, layer.bgProj, C);
      run(this.pipes.add, layer.bgAdd1, Math.ceil(C / 64));
      run(this.pipes.ln, layer.bgLn2, 1);
      run(this.pipes.matvec, layer.bgFf0, 4 * C);
      run(this.pipes.gelu, layer.bgGelu, Math.ceil((4 * C) / 64));
      run(this.pipes.matvec, layer.bgFf2, C);
      run(this.pipes.add, layer.bgAdd2, Math.ceil(C / 64));
    }

    run(this.pipes.ln, this.bgLnFinal, 1);
    run(this.pipes.matvec, this.bgLogits, V);
    pass.end();

    if (readLogits) enc.copyBufferToBuffer(B.logits, 0, this.staging, 0, V * 4);
    q.submit([enc.finish()]);

    this.pos = p + 1;
    if (!readLogits) return null;

    await withTimeout(this.staging.mapAsync(GPUMapMode.READ), GPU_READBACK_TIMEOUT, "WebGPU logits readback");
    let logits;
    try {
      logits = new Float32Array(this.staging.getMappedRange().slice(0));
    } finally {
      this.staging.unmap();
    }
    return logits;
  }

  async prefill(ids) {
    if (!ids.length) return null;
    this.reset();
    // Never fill every KV slot; one slot stays free for the next step().
    const window = ids.length > this.BS - 1 ? ids.slice(-(this.BS - 1)) : ids;
    let logits = null;
    for (let i = 0; i < window.length - 1; i++) await this.step(window[i], { readLogits: false });
    logits = await this.step(window[window.length - 1], { readLogits: true });
    return logits;
  }

  destroy() {
    this.device.destroy?.();
  }
}

// CPU sampler, identical order of operations to StanoGPT.sample in gpt.js.
function sample(logits, V, seen, work, { temperature = 0.8, topK = 40, repeatPenalty = 1.05 } = {}) {
  work.set(logits);

  if (repeatPenalty && repeatPenalty !== 1) {
    const done = new Set();
    for (const id of seen) {
      if (done.has(id)) continue;
      done.add(id);
      const v = work[id];
      work[id] = v < 0 ? v * repeatPenalty : v / repeatPenalty;
    }
  }

  const temp = Math.max(temperature, 1e-2);
  let max = -Infinity;
  for (let i = 0; i < V; i++) {
    work[i] /= temp;
    if (work[i] > max) max = work[i];
  }

  if (topK && topK > 0 && topK < V) {
    const sorted = work.slice().sort();
    const kth = sorted[V - topK];
    for (let i = 0; i < V; i++) if (work[i] < kth) work[i] = -Infinity;
  }

  let sum = 0;
  for (let i = 0; i < V; i++) {
    if (work[i] === -Infinity) continue;
    const e = Math.exp(work[i] - max);
    work[i] = e;
    sum += e;
  }

  let r = Math.random() * sum;
  for (let i = 0; i < V; i++) {
    if (work[i] === -Infinity) continue;
    r -= work[i];
    if (r <= 0) return i;
  }
  return V - 1;
}

export class GPUChatSession {
  constructor(model, bpe) {
    this.model = model;
    this.bpe = bpe;
    this.work = new Float32Array(model.V);
  }

  async reply(prompt, options = {}, hooks = {}) {
    const { maxTokens = 300 } = options;
    const bpe = this.bpe;
    const model = this.model;

    const ids = bpe.encode(prompt);
    const seen = ids.slice();

    // Keep one free slot so the next step() does not overflow the context.
    let logits = null;
    if (ids.length) logits = await model.prefill(ids.slice(-(model.BS - 1)));

    let emitted = [];
    let shown = "";
    let reply = "";

    for (let step = 0; step < maxTokens; step++) {
      if (hooks.stopped && hooks.stopped()) break;
      if (hooks.onStep) await hooks.onStep();

      let next;
      if (!logits) {
        next = 0;
        logits = await model.step(0, { readLogits: true });
      } else {
        next = sample(logits, model.V, seen, this.work, options);
      }

      seen.push(next);
      emitted.push(next);
      if (hooks.onToken) hooks.onToken(next);
      const text = bpe.decode(emitted);
      if (text.length > shown.length) {
        reply += text.slice(shown.length);
        shown = text;
        if (hooks.onText) hooks.onText(reply);
      }

      if (model.pos + 1 >= model.BS) {
        // Slide the window: refill with the newest half so re-prefill is amortised.
        logits = await model.prefill(seen.slice(-Math.max(1, (model.BS >> 1) - 1)));
      } else {
        logits = await model.step(next, { readLogits: true });
      }
    }

    return reply;
  }
}
