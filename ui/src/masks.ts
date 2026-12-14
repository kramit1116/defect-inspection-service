// Mask helpers shared by the page and the tests. Masks are H x W bytes, row-major in memory.
// RLE is the competition format: column-major, 1-based starts.
export const W = 800;
export const H = 128;
export const CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"] as const;
export type ClassName = (typeof CLASSES)[number];

export function decodeRle(rle: string): Uint8Array {
  const out = new Uint8Array(W * H);
  const nums = rle.trim() === "" ? [] : rle.trim().split(/\s+/).map(Number);
  if (nums.length % 2 !== 0) throw new Error("odd number of values in RLE");
  for (let i = 0; i < nums.length; i += 2) {
    const start = nums[i] - 1;
    const len = nums[i + 1];
    if (!(start >= 0 && len >= 1 && start + len <= W * H)) throw new Error("run outside the image");
    for (let p = start; p < start + len; p++) {
      const x = Math.floor(p / H);
      const y = p % H;
      out[y * W + x] = 1;
    }
  }
  return out;
}

export function encodeRle(mask: Uint8Array): string {
  const runs: number[] = [];
  let prev = 0;
  let start = 0;
  for (let p = 0; p < W * H; p++) {
    const x = Math.floor(p / H);
    const y = p % H;
    const v = mask[y * W + x] ? 1 : 0;
    if (v !== prev) {
      if (v) start = p + 1;
      else runs.push(start, p + 1 - start);
      prev = v;
    }
  }
  if (prev) runs.push(start, W * H + 1 - start);
  return runs.join(" ");
}

// Stamp a filled circle (value 1 paints, 0 erases). Returns the number of pixels changed.
export function stamp(mask: Uint8Array, cx: number, cy: number, radius: number, value: 0 | 1): number {
  let changed = 0;
  const r2 = radius * radius;
  const y0 = Math.max(0, Math.floor(cy - radius));
  const y1 = Math.min(H - 1, Math.ceil(cy + radius));
  const x0 = Math.max(0, Math.floor(cx - radius));
  const x1 = Math.min(W - 1, Math.ceil(cx + radius));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      if ((x - cx) ** 2 + (y - cy) ** 2 <= r2 && mask[y * W + x] !== value) {
        mask[y * W + x] = value;
        changed++;
      }
    }
  }
  return changed;
}

// Stamp along a segment so fast pointer moves leave no gaps.
export function stroke(mask: Uint8Array, x0: number, y0: number, x1: number, y1: number, radius: number, value: 0 | 1): void {
  const steps = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) / Math.max(1, radius / 2)));
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    stamp(mask, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, radius, value);
  }
}

export function area(mask: Uint8Array): number {
  let n = 0;
  for (let i = 0; i < mask.length; i++) n += mask[i];
  return n;
}
