// Byte-level BPE tokenizer for StanoGPT, ported from the HuggingFace
// tokenizers config stored in the checkpoint (model type "BPE", ByteLevel
// pre-tokenizer, 4096 vocab, no normalizer).

const PRETOKENIZE =
  /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

function bytesToUnicode() {
  const bytes = [];
  for (let i = 33; i <= 126; i++) bytes.push(i);
  for (let i = 161; i <= 172; i++) bytes.push(i);
  for (let i = 174; i <= 255; i++) bytes.push(i);

  const chars = bytes.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bytes.includes(b)) {
      bytes.push(b);
      chars.push(256 + n);
      n++;
    }
  }

  const enc = new Map();
  const dec = new Map();
  for (let i = 0; i < bytes.length; i++) {
    const ch = String.fromCodePoint(chars[i]);
    enc.set(bytes[i], ch);
    dec.set(ch, bytes[i]);
  }
  return { enc, dec };
}

const { enc: byteToChar, dec: charToByte } = bytesToUnicode();

function mergeRanks(merges) {
  const ranks = new Map();
  merges.forEach((m, i) => {
    const pair = Array.isArray(m) ? m.join(" ") : m;
    if (!ranks.has(pair)) ranks.set(pair, i);
  });
  return ranks;
}

function bpeSymbols(symbols, ranks) {
  while (symbols.length > 1) {
    let best = Infinity;
    let at = -1;
    for (let i = 0; i < symbols.length - 1; i++) {
      const rank = ranks.get(symbols[i] + " " + symbols[i + 1]);
      if (rank !== undefined && rank < best) {
        best = rank;
        at = i;
      }
    }
    if (at < 0) break;
    symbols.splice(at, 2, symbols[at] + symbols[at + 1]);
  }
  return symbols;
}

export class BPE {
  constructor(tokenizerJson) {
    const spec = typeof tokenizerJson === "string" ? JSON.parse(tokenizerJson) : tokenizerJson;
    const model = spec.model || {};
    this.vocab = new Map(Object.entries(model.vocab || {}));
    this.ranks = mergeRanks(model.merges || []);
    this.idToToken = [];
    for (const [token, id] of this.vocab) this.idToToken[id] = token;

    this.special = new Set();
    for (const added of spec.added_tokens || []) {
      if (added.special) {
        this.special.add(added.id);
        if (this.idToToken[added.id] === undefined) this.idToToken[added.id] = added.content;
      }
    }
    this.encoder = new TextEncoder();
    this.decoder = new TextDecoder("utf-8", { fatal: false });
  }

  encode(text, { addSpecialTokens = false } = {}) {
    const ids = [];
    if (addSpecialTokens) ids.push(0);
    const pieces = String(text).match(PRETOKENIZE) || [];
    for (const piece of pieces) {
      let encoded = "";
      for (const byte of this.encoder.encode(piece)) encoded += byteToChar.get(byte);
      const symbols = [];
      for (const ch of encoded) symbols.push(ch);
      for (const symbol of bpeSymbols(symbols, this.ranks)) {
        const id = this.vocab.get(symbol);
        if (id !== undefined) ids.push(id);
      }
    }
    return ids;
  }

  decode(ids, { skipSpecialTokens = true } = {}) {
    const bytes = [];
    for (const id of ids) {
      if (skipSpecialTokens && this.special.has(id)) continue;
      const token = this.idToToken[id];
      if (token === undefined) continue;
      for (const ch of token) {
        const byte = charToByte.get(ch);
        if (byte === undefined) continue;
        bytes.push(byte);
      }
    }
    return this.decoder.decode(Uint8Array.from(bytes));
  }
}
