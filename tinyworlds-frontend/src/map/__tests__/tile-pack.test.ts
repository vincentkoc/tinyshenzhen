import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TilePack } from "../tile-pack";
import type { Manifest } from "../manifest";

const world = {
  build: "a&b",
  tileSize: 512,
  origin: { x: 0, y: 0 },
  levels: [
    { z: 0, cols: 3, rows: 1, tiles: "BQ==" }, // x=0,2; the hole at x=1 has no file
    { z: 1, cols: 1, rows: 1, tiles: "AQ==" },
  ],
  restyle: { dir: "ink" },
} as Manifest;
const root = "/atlas/data";
// A one-pixel lossless WebP.
const tile = Buffer.from("UklGRhwAAABXRUJQVlA4TA8AAAAvAAAAAAcQ/Y/+ByKi/wEA", "base64");
const image = () => new Response(tile, { headers: { "content-type": "image/webp" } });
const warm = (pack: TilePack) => pack.warm(new AbortController().signal, vi.fn());

function cacheStorage() {
  const stores = new Map<string, Map<string, Response>>();
  const absolute = (url: string) => new URL(url, location.href).href;
  return {
    keys: async () => [...stores.keys()],
    delete: async (name: string) => stores.delete(name),
    open: vi.fn(async (name: string) => {
      const entries = stores.get(name) ?? new Map<string, Response>();
      stores.set(name, entries);
      return {
        keys: async () => [...entries.keys()].map((url) => new Request(url)),
        match: async (url: string) => entries.get(absolute(url))?.clone(),
        put: async (url: string, response: Response) => entries.set(absolute(url), response),
      };
    }),
  };
}

describe("tile preload", () => {
  beforeEach(() => {
    vi.stubGlobal("location", new URL("https://example.com/atlas/"));
    vi.stubGlobal("caches", cacheStorage());
  });
  afterEach(() => vi.unstubAllGlobals());

  it("warms both sparse layers coarse first, and serves their bytes after reopening with no network", async () => {
    const network = vi.fn<(url: string, init: RequestInit) => Promise<Response>>(async () =>
      image(),
    );
    vi.stubGlobal("fetch", network);
    const pack = new TilePack(world, root);
    const progress = vi.fn();
    const signal = new AbortController().signal;
    expect(await pack.warm(signal, progress)).toEqual({ ready: 6, phase: "ready" });
    expect(progress.mock.calls.flat()).toEqual([1, 2, 3, 4, 5, 6]);
    const urls = network.mock.calls.map(([url]) => url);
    expect(urls).toEqual([
      "/atlas/data/ink/1/0_0.webp?v=a%26b",
      "/atlas/data/tiles/1/0_0.webp?v=a%26b",
      "/atlas/data/ink/0/0_0.webp?v=a%26b",
      "/atlas/data/tiles/0/0_0.webp?v=a%26b",
      "/atlas/data/ink/0/2_0.webp?v=a%26b",
      "/atlas/data/tiles/0/2_0.webp?v=a%26b",
    ]);
    for (const [, init] of network.mock.calls)
      expect(init).toMatchObject({ priority: "low", signal });
    network.mockClear().mockRejectedValue(new Error("offline"));
    const reopened = new TilePack(world, root);
    expect(await warm(reopened)).toEqual({ ready: 6, phase: "ready" });
    for (const url of urls)
      expect(Buffer.from(await (await reopened.read(url, {})).arrayBuffer())).toEqual(tile);
    expect(network).not.toHaveBeenCalled();
  });

  it("leaves HTTP errors, HTML fallbacks and truncated tiles missing; retries just those files", async () => {
    const network = vi
      .fn<(url: string) => Promise<Response>>(async () => image())
      .mockResolvedValueOnce(new Response(null, { status: 503 }))
      .mockResolvedValueOnce(new Response("<!doctype html>"))
      .mockResolvedValueOnce(new Response(tile.subarray(0, 19)));
    vi.stubGlobal("fetch", network);
    const pack = new TilePack(world, root);
    expect(await warm(pack)).toEqual({ ready: 3, phase: "partial" });
    const missing = network.mock.calls.slice(0, 3).map(([url]) => url);
    network.mockClear();
    expect(await warm(pack)).toEqual({ ready: 6, phase: "ready" });
    expect(network.mock.calls.map(([url]) => url)).toEqual(missing);
  });

  it("aborts in-flight requests without scheduling more tiles or reporting progress", async () => {
    const started = Promise.withResolvers<void>();
    const abort = new AbortController();
    const progress = vi.fn();
    let pending = 0;
    const network = vi.fn(
      (_url: string, init: RequestInit) =>
        new Promise<Response>((_, reject) => {
          if (++pending === 4) started.resolve();
          init.signal!.addEventListener("abort", () => reject(init.signal!.reason), { once: true });
        }),
    );
    vi.stubGlobal("fetch", network);
    const pack = new TilePack(world, root);
    const result = pack.warm(abort.signal, progress);
    await started.promise;
    abort.abort();
    expect(await result).toEqual({ ready: 0, phase: "partial" });
    expect(network).toHaveBeenCalledTimes(4);
    expect(progress).not.toHaveBeenCalled();
    await expect(pack.read("/tile", { signal: abort.signal })).rejects.toMatchObject({
      name: "AbortError",
    });
  });

  it.each(["unavailable", "quota"])(
    "bounds the tab fallback when persistent storage is %s; other tiles still load on demand",
    async (failure) => {
      if (failure === "unavailable") vi.stubGlobal("caches", undefined);
      else
        vi.stubGlobal("caches", {
          open: async () => ({
            keys: async () => [],
            match: async () => undefined,
            put: async () => {
              throw new Error("quota");
            },
          }),
        });
      const network = vi.fn<(url: string, init: RequestInit) => Promise<Response>>(async () =>
        image(),
      );
      vi.stubGlobal("fetch", network);
      const large = {
        ...world,
        restyle: undefined,
        levels: [{ z: 0, cols: 32, rows: 1, tiles: "/////w==" }],
      };
      const pack = new TilePack(large, root, tile.length * 2);
      expect(await warm(pack)).toEqual({ ready: 2, phase: "limited" });
      expect(network.mock.calls.length).toBeLessThan(pack.total);
      const held = network.mock.calls[0][0];
      network.mockClear();
      expect(Buffer.from(await (await pack.read(held, {})).arrayBuffer())).toEqual(tile);
      expect(network).not.toHaveBeenCalled();
      const url = "/atlas/data/tiles/0/31_0.webp?v=a%26b";
      await pack.read(url, { priority: "high" });
      expect(network).toHaveBeenCalledExactlyOnceWith(url, { priority: "high" });
    },
  );

  it("does not persist unversioned tiles or fetch the procedural directory twice", async () => {
    const network = vi.fn(async () => image());
    vi.stubGlobal("fetch", network);
    const manifest = { ...world, build: "", restyle: { dir: "tiles" } };
    expect(await warm(new TilePack(manifest, root))).toEqual({ ready: 3, phase: "ready" });
    expect(caches.open).not.toHaveBeenCalled();
    expect(network).toHaveBeenCalledTimes(3);
  });

  it("cleans only older renders of the same data root after a complete persistent preload", async () => {
    const network = vi.fn(async () => image());
    vi.stubGlobal("fetch", network);
    const version = (build: string, base = root) => new TilePack({ ...world, build }, base);
    await warm(version("first"));
    const second = version("second");
    await warm(second);
    await caches.open("another-app");
    await warm(version("first", "/atlas/other"));
    const before = await caches.keys();
    network.mockResolvedValueOnce(new Response(null, { status: 404 }));
    const third = version("third");
    expect((await warm(third)).phase).toBe("partial");
    expect(await caches.keys()).toEqual(expect.arrayContaining(before));
    expect((await warm(third)).phase).toBe("ready");
    const after = await caches.keys();
    expect(after).not.toContain(before[0]);
    expect(after).toEqual(expect.arrayContaining(before.slice(1)));
    expect(after).toHaveLength(before.length);
    await warm(second); // an older tab must not delete the new pack
    expect(await caches.keys()).toEqual(after);
  });
});
