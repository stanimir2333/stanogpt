// StanoGPT forward pass + sampler in plain JavaScript.
// Mirrors model.py: pre-LN transformer, tied embeddings, GELU, KV-cached
// causal attention, temperature / top-k / repetition-penalty sampling.

// Imported dynamically so a stale/corrupt cached response can be retried with
// a fresh URL instead of breaking the whole app.
let BPE = null;

async function loadBPE() {
  if (BPE) return BPE;
  let lastError;
  for (let attempt = 0; attempt < 3; attempt++) {
    const url = attempt === 0 ? "./bpe.js" : `./bpe.js?retry=${Date.now()}`;
    try {
      ({ BPE } = await import(url));
      return BPE;
    } catch (err) {
      lastError = err;
      console.warn(`could not load bpe.js (attempt ${attempt + 1}/3):`, err);
      await new Promise((resolve) => setTimeout(resolve, 250 * (attempt + 1)));
    }
  }
  throw lastError;
}

const SQRT1_2 = Math.SQRT1_2;

function erf(x) {
  const sign = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t *
      Math.exp(-a * a);
  return sign * y;
}

function gelu(x) {
  return 0.5 * x * (1 + erf(x * SQRT1_2));
}

function layerNorm(x, w, b, out, eps = 1e-5) {
  const n = x.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i++) {
    const d = x[i] - mean;
    variance += d * d;
  }
  variance /= n;
  const inv = 1 / Math.sqrt(variance + eps);
  for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

// out = W @ x + bias (W is row-major [rows, cols])
function matvec(w, x, out, rows, cols, bias) {
  for (let o = 0; o < rows; o++) {
    const base = o * cols;
    let sum = bias ? bias[o] : 0;
    for (let i = 0; i < cols; i++) sum += w[base + i] * x[i];
    out[o] = sum;
  }
}

export class StanoGPT {
  constructor(manifest, buffer) {
    this.manifest = manifest;
    this.cfg = manifest.config;
    this.data = new Float32Array(buffer);
    this.tensors = {};
    for (const [name, info] of Object.entries(manifest.tensors)) {
      const length = info.shape.reduce((a, b) => a * b, 1);
      const start = info.offset / 4;
      this.tensors[name] = this.data.subarray(start, start + length);
    }

    const { n_embd: C, n_head: H, n_layer: L, block_size: BS, vocab_size: V } = this.cfg;
    if (H <= 0 || C % H !== 0) throw new Error("bad model config");
    this.C = C;
    this.H = H;
    this.D = C / H;
    this.L = L;
    this.BS = BS;
    this.V = V;

    this.buf = {
      x: new Float32Array(C),
      xn: new Float32Array(C),
      qkv: new Float32Array(3 * C),
      att: new Float32Array(C),
      tmp: new Float32Array(C),
      ff: new Float32Array(4 * C),
      scores: new Float32Array(BS),
      logits: new Float32Array(V),
    };

    this.kc = [];
    this.vc = [];
    for (let i = 0; i < L; i++) {
      this.kc.push(new Float32Array(BS * C));
      this.vc.push(new Float32Array(BS * C));
    }
    this.pos = 0;
  }

  get params() {
    return this.manifest.params;
  }

  reset() {
    this.pos = 0;
  }

  tokenTensor() {
    return this.tensors["token_embedding.weight"];
  }

  // One token in, logits out. Uses and grows the KV cache.
  forward(id) {
    const { C, H, D, L, BS, V, buf } = this;
    const t = this.tensors;
    const p = this.pos;
    if (p >= BS) throw new Error("context is full; reset the model");

    const emb = t["token_embedding.weight"];
    const posE = t["position_embedding.weight"];
    const x = buf.x;
    const xn = buf.xn;
    for (let i = 0; i < C; i++) x[i] = emb[id * C + i] + posE[p * C + i];

    const qkv = buf.qkv;
    const att = buf.att;
    const scores = buf.scores;
    const scale = 1 / Math.sqrt(D);

    for (let l = 0; l < L; l++) {
      const pre = `blocks.${l}.`;

      layerNorm(x, t[pre + "ln1.weight"], t[pre + "ln1.bias"], xn);
      matvec(t[pre + "attention.qkv.weight"], xn, qkv, 3 * C, C);

      const kc = this.kc[l];
      const vc = this.vc[l];
      const kb = p * C;
      for (let i = 0; i < C; i++) {
        kc[kb + i] = qkv[C + i];
        vc[kb + i] = qkv[2 * C + i];
      }

      for (let h = 0; h < H; h++) {
        const qo = h * D;
        let max = -Infinity;
        for (let q = 0; q <= p; q++) {
          const vo = q * C + h * D;
          let s = 0;
          for (let d = 0; d < D; d++) s += qkv[qo + d] * kc[vo + d];
          s *= scale;
          scores[q] = s;
          if (s > max) max = s;
        }
        let sum = 0;
        for (let q = 0; q <= p; q++) {
          const e = Math.exp(scores[q] - max);
          scores[q] = e;
          sum += e;
        }
        const inv = 1 / sum;
        const ao = h * D;
        for (let d = 0; d < D; d++) att[ao + d] = 0;
        for (let q = 0; q <= p; q++) {
          const w = scores[q] * inv;
          const vo = q * C + h * D;
          for (let d = 0; d < D; d++) att[ao + d] += w * vc[vo + d];
        }
      }

      matvec(t[pre + "attention.proj.weight"], att, buf.tmp, C, C, t[pre + "attention.proj.bias"]);
      for (let i = 0; i < C; i++) x[i] += buf.tmp[i];

      layerNorm(x, t[pre + "ln2.weight"], t[pre + "ln2.bias"], xn);
      matvec(t[pre + "feed_forward.net.0.weight"], xn, buf.ff, 4 * C, C, t[pre + "feed_forward.net.0.bias"]);
      for (let i = 0; i < 4 * C; i++) buf.ff[i] = gelu(buf.ff[i]);
      matvec(t[pre + "feed_forward.net.2.weight"], buf.ff, buf.tmp, C, 4 * C, t[pre + "feed_forward.net.2.bias"]);
      for (let i = 0; i < C; i++) x[i] += buf.tmp[i];
    }

    layerNorm(x, t["ln.weight"], t["ln.bias"], xn);
    const logits = buf.logits;
    for (let j = 0; j < V; j++) {
      const base = j * C;
      let sum = 0;
      for (let i = 0; i < C; i++) sum += emb[base + i] * xn[i];
      logits[j] = sum;
    }

    this.pos = p + 1;
    return logits;
  }

  prefill(ids) {
    this.reset();
    // Never prefill more than the context can hold; the KV cache has BS slots.
    const window = ids.length > this.BS - 1 ? ids.slice(-(this.BS - 1)) : ids;
    let logits = null;
    for (const id of window) logits = this.forward(id);
    return logits;
  }

  // Mirrors model.py StanoGPT.generate sampling order.
  sample(logits, seen, { temperature = 0.8, topK = 40, repeatPenalty = 1.05 } = {}) {
    const V = this.V;
    const work = this.buf.work || (this.buf.work = new Float32Array(V));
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
      const sorted = this.buf.sorted || (this.buf.sorted = new Float32Array(V));
      sorted.set(work);
      sorted.sort();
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
}

export class ChatSession {
  constructor(model, bpe) {
    this.model = model;
    this.bpe = bpe;
  }

  // Streams text deltas; resolves with the full reply text.
  async reply(prompt, options = {}, hooks = {}) {
    const { maxTokens = 300 } = options;
    const bpe = this.bpe;
    const model = this.model;

    const ids = bpe.encode(prompt);
    const seen = ids.slice();

    // Keep one free slot so the next forward() does not overflow the context.
    let logits = null;
    if (ids.length) {
      logits = model.prefill(ids.slice(-(model.BS - 1)));
    }

    let emitted = [];
    let shown = "";
    let reply = "";

    for (let step = 0; step < maxTokens; step++) {
      if (hooks.stopped && hooks.stopped()) break;
      if (hooks.onStep) await hooks.onStep();

      let next;
      if (!logits) {
        next = 0;
        logits = model.forward(0);
      } else {
        next = model.sample(logits, seen, options);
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
        logits = model.prefill(seen.slice(-Math.max(1, (model.BS >> 1) - 1)));
      } else {
        logits = model.forward(next);
      }
    }

    return reply;
  }
}

// Fetches model.json, tokenizer.json and model.bin (shared with the WebGPU path).
export async function loadAssets(base = "web", onProgress) {
  // no-store: on GitHub Pages the manifest is cached for 10 minutes, and a cached
  // manifest paired with a freshly exported model.bin would misread the weights.
  const [manifest, tok] = await Promise.all([
    fetch(`${base}/model.json`, { cache: "no-store" }).then((r) => {
      if (!r.ok) throw new Error(`model.json: HTTP ${r.status}`);
      return r.json();
    }),
    fetch(`${base}/tokenizer.json`, { cache: "no-store" }).then((r) => {
      if (!r.ok) throw new Error(`tokenizer.json: HTTP ${r.status}`);
      return r.json();
    }),
  ]);

  // Version the weights URL with the export size so a new export never reuses a
  // stale cached copy of model.bin.
  const version = manifest.byteLength || 0;
  let res = await fetch(`${base}/model.bin?v=${version}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`model.bin: HTTP ${res.status} (run: python export_web.py)`);

  let buffer;
  // Content-Length is the *encoded* size when the host serves the weights gzip/
  // brotli-compressed (GitHub Pages does), so collect chunks and size from them.
  const total = Number(res.headers.get("Content-Length") || 0);
  if (onProgress && res.body) {
    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.length;
      onProgress(loaded, Math.max(total, loaded));
    }
    const bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.length;
    }
    buffer = bytes.buffer;
  } else {
    buffer = await res.arrayBuffer();
    if (onProgress) onProgress(buffer.byteLength, buffer.byteLength);
  }

  if (version && buffer.byteLength !== version) {
    // Fetch again past the HTTP cache before giving up.
    res = await fetch(`${base}/model.bin?fresh=${Date.now()}`, { cache: "reload" });
    if (!res.ok) throw new Error(`model.bin: HTTP ${res.status}`);
    buffer = await res.arrayBuffer();
  }
  if (version && buffer.byteLength !== version) {
    throw new Error(`model.bin is ${buffer.byteLength} bytes, model.json expects ${version} - re-run python export_web.py`);
  }
  if (buffer.byteLength % 4 !== 0) {
    throw new Error(`model.bin is ${buffer.byteLength} bytes (not a multiple of 4) - re-run python export_web.py`);
  }

  const Bpe = await loadBPE();
  const bpe = new Bpe(tok);
  return { manifest, bpe, buffer };
}

export async function loadFromURL(base = "web", onProgress) {
  const { manifest, bpe, buffer } = await loadAssets(base, onProgress);
  return { model: new StanoGPT(manifest, buffer), bpe, manifest };
}
