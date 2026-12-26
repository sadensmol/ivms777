// Hashes one file at a time and posts the digest back. Runs off the main thread
// so a 5,000-file selection never freezes the tab.
//
// Each file is read in fixed-size slices and fed to an incremental SHA-256, so
// memory stays bounded by one slice even for a multi-gigabyte video (design §3.2b).
// WebCrypto (`crypto.subtle`) has no incremental digest and exists only in a
// secure context, while the app is often reached over plain HTTP on the LAN. So
// the pure-JS digest is used everywhere. It is byte-identical to the server's
// `hashlib.sha256(...)`, which content-addressing and server-side verification need.

const CHUNK_BYTES = 2 * 1024 * 1024;

const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
  0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
  0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
  0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
  0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
  0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
  0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
  0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
  0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

function rotr(x, n) {
  return ((x >>> n) | (x << (32 - n))) >>> 0;
}

function createSha256() {
  const h = new Uint32Array([
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ]);
  const w = new Uint32Array(64);
  const block = new Uint8Array(64);
  const blockView = new DataView(block.buffer);
  let filled = 0;
  let length = 0;

  function compress(view, off) {
    for (let i = 0; i < 16; i += 1) w[i] = view.getUint32(off + i * 4);
    for (let i = 16; i < 64; i += 1) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (let i = 0; i < 64; i += 1) {
      const s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const ch = (e & f) ^ (~e & g);
      const t1 = (hh + s1 + ch + K[i] + w[i]) >>> 0;
      const s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (s0 + maj) >>> 0;
      hh = g; g = f; f = e; e = (d + t1) >>> 0;
      d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    h[0] = (h[0] + a) >>> 0; h[1] = (h[1] + b) >>> 0; h[2] = (h[2] + c) >>> 0;
    h[3] = (h[3] + d) >>> 0; h[4] = (h[4] + e) >>> 0; h[5] = (h[5] + f) >>> 0;
    h[6] = (h[6] + g) >>> 0; h[7] = (h[7] + hh) >>> 0;
  }

  function update(bytes) {
    length += bytes.length;
    let pos = 0;
    if (filled > 0) {
      const take = Math.min(64 - filled, bytes.length);
      block.set(bytes.subarray(0, take), filled);
      filled += take;
      pos = take;
      if (filled < 64) return;
      compress(blockView, 0);
      filled = 0;
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (; pos + 64 <= bytes.length; pos += 64) compress(view, pos);
    block.set(bytes.subarray(pos), 0);
    filled = bytes.length - pos;
  }

  function hex() {
    const bits = length * 8; // exact up to 2^53, well beyond any uploaded file
    block[filled] = 0x80;
    block.fill(0, filled + 1);
    if (filled + 1 > 56) {
      compress(blockView, 0);
      block.fill(0);
    }
    blockView.setUint32(56, Math.floor(bits / 0x100000000));
    blockView.setUint32(60, bits >>> 0);
    compress(blockView, 0);
    return Array.from(h, (x) => x.toString(16).padStart(8, '0')).join('');
  }

  return { update, hex };
}

async function hashFile(file) {
  const digest = createSha256();
  for (let start = 0; start < file.size; start += CHUNK_BYTES) {
    const slice = file.slice(start, Math.min(start + CHUNK_BYTES, file.size));
    digest.update(new Uint8Array(await slice.arrayBuffer()));
  }
  return digest.hex();
}

self.onmessage = async (event) => {
  const { files } = event.data;
  for (let index = 0; index < files.length; index += 1) {
    const entry = files[index];
    try {
      const hash = await hashFile(entry.file);
      self.postMessage({ type: 'hashed', index, hash });
    } catch (error) {
      self.postMessage({ type: 'error', index, message: String(error) });
    }
  }
  self.postMessage({ type: 'done' });
};
