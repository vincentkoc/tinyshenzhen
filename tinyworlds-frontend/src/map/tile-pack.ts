import { dataUrl, tileUrl } from "./data";
import type { Manifest } from "./manifest";
import { Pyramid } from "./tiles";

const MEMORY_BUDGET = 32 * 1024 * 1024; // compressed bytes, separate from the renderer's bitmaps
const WORKERS = 4;

async function fetchWebp(url: string, signal: AbortSignal): Promise<Blob> {
  const res = await fetch(url, { signal, priority: "low" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const blob = await res.blob();
  // A static host may answer a missing file with its HTML fallback and status 200.
  const header = await blob.slice(0, 12).arrayBuffer();
  const bytes = new DataView(header);
  if (
    header.byteLength < 12 ||
    bytes.getUint32(0) !== 0x52494646 ||
    bytes.getUint32(8) !== 0x57454250 ||
    bytes.getUint32(4, true) < 12 ||
    bytes.getUint32(4, true) + 8 > blob.size
  )
    throw new Error("Not a complete WebP container");
  return blob;
}

/** The complete set of tile files for one render, not decoded images or an offline app shell. */
export class TilePack {
  readonly total: number;
  private readonly pyramid: Pyramid;
  private readonly dirs: string[];
  private readonly cache: Promise<Cache | undefined>;
  private readonly prefix: string;
  private readonly name: string;
  private readonly memory = new Map<string, Blob>();
  private bytes = 0;

  constructor(
    private readonly manifest: Manifest,
    private readonly dataBase?: string,
    private readonly budget = MEMORY_BUDGET,
  ) {
    this.pyramid = new Pyramid(manifest);
    this.dirs = [...new Set([manifest.restyle?.dir ?? "tiles", "tiles"])];
    this.total =
      manifest.levels.reduce((sum, { z }) => sum + this.pyramid.count(z), 0) * this.dirs.length;
    const root = new URL(dataUrl("", undefined, dataBase), location.href).href;
    this.prefix = `tinyworlds:tile-pack:v1:${encodeURIComponent(root)}:`;
    this.name = this.prefix + encodeURIComponent(manifest.build);
    // Never persist tiles from an unversioned render. Cache Storage may also be denied or absent.
    this.cache = Promise.resolve()
      .then(() => (manifest.build ? caches.open(this.name) : undefined))
      .catch(() => undefined);
  }

  private *urls() {
    for (let z = this.pyramid.maxZ; z >= this.pyramid.minZ; z--)
      for (const { tx, ty } of this.pyramid.all(z))
        for (const dir of this.dirs)
          yield tileUrl(dir, z, tx, ty, this.manifest.build, this.dataBase);
  }

  /** Viewport requests can still go straight to the network while the pack is incomplete. */
  read = async (url: string, init: RequestInit): Promise<Response> => {
    init.signal?.throwIfAborted();
    const blob = this.memory.get(url);
    if (blob) return new Response(blob);
    const cache = await this.cache;
    const hit = await cache?.match(url).catch(() => undefined);
    init.signal?.throwIfAborted();
    return hit ?? fetch(url, init);
  };

  async warm(
    signal: AbortSignal,
    report: (ready: number) => void,
  ): Promise<{ ready: number; phase: "ready" | "partial" | "limited" }> {
    const cache = await this.cache;
    const keys = new Set(((await cache?.keys().catch(() => [])) ?? []).map((r) => r.url));
    const urls = this.urls(); // shared cursor, so at most four downloads are in flight
    let ready = 0;
    let limited = false;
    const worker = async () => {
      while (!signal.aborted) {
        const next = urls.next();
        if (next.done) return;
        const url = next.value;
        if (!this.memory.has(url) && !keys.has(new URL(url, location.href).href)) {
          if (limited) continue;
          try {
            const blob = await fetchWebp(url, signal);
            if (signal.aborted) return;
            const stored = await cache?.put(url, new Response(blob)).then(
              () => true,
              () => false,
            );
            if (signal.aborted) return;
            if (!stored) {
              if (this.bytes + blob.size > this.budget) {
                limited = true;
                continue;
              }
              this.memory.set(url, blob);
              this.bytes += blob.size;
            }
          } catch {
            continue; // a missing or invalid tile is not ready; a later pass can retry it
          }
        }
        if (!signal.aborted) report(++ready);
      }
    };
    await Promise.all(Array.from({ length: WORKERS }, worker));
    if (!signal.aborted && cache && ready === this.total && !this.memory.size) {
      // Cache names are in creation order. Keep the previous render and any newer tabs' packs.
      const names = (await caches.keys().catch(() => [])).filter((key) =>
        key.startsWith(this.prefix),
      );
      for (const old of names.slice(0, Math.max(0, names.indexOf(this.name) - 1)))
        await caches.delete(old).catch(() => false);
    }
    return {
      ready,
      phase: limited ? "limited" : ready === this.total ? "ready" : "partial",
    };
  }
}
