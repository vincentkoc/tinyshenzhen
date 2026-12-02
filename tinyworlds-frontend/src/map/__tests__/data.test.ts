import { afterEach, describe, expect, it, vi } from "vitest";
import {
  dataUrl,
  hasMapLife,
  loadSights,
  loadSightTexts,
  parseBirds,
  parseFlights,
  parseLife,
  parseTraffic,
  resolveDataBase,
} from "../data";
import { parseManifest } from "../manifest";

const TOWER = {
  title: "Ping An Finance Center",
  url: "https://en.wikipedia.org/wiki/Ping_An_Finance_Center",
  text: "A supertall skyscraper in Futian.",
  lang: "en",
};

describe("loading the sights", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });
  const answer = (status: number, body: unknown) =>
    vi.fn(async (url: string) => {
      void url;
      return new Response(JSON.stringify(body), { status });
    });

  it("reads a data set without sights as none", async () => {
    vi.stubGlobal("fetch", answer(404, {}));
    await expect(loadSights("b1")).resolves.toEqual([]);
    await expect(loadSightTexts("b1", "pt-BR")).resolves.toEqual({});
  });

  it("asks for the language's own file, with the build id", async () => {
    const fetchMock = answer(200, {});
    vi.stubGlobal("fetch", fetchMock);
    await loadSightTexts("b7", "es-ES");
    expect(fetchMock.mock.calls[0][0]).toBe("/data/tinysz-core/sights.es-ES.json?v=b7");
  });

  it("reads the English file for a language the data set was built without", async () => {
    const fetchMock = vi.fn(async (url: string) =>
      url.includes(".en-US.")
        ? new Response(JSON.stringify({ b1: TOWER }))
        : new Response("", { status: 404 }),
    );
    vi.stubGlobal("fetch", fetchMock);
    await expect(loadSightTexts("b7", "zh-CN")).resolves.toEqual({ b1: TOWER });
    expect(fetchMock.mock.calls.map((call) => call[0])).toEqual([
      "/data/tinysz-core/sights.zh-CN.json?v=b7",
      "/data/tinysz-core/sights.en-US.json?v=b7",
    ]);
  });

  it("asks only once for English, and has nothing when that is missing too", async () => {
    const fetchMock = answer(404, {});
    vi.stubGlobal("fetch", fetchMock);
    await expect(loadSightTexts("b7", "en-US")).resolves.toEqual({});
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});

describe("resolveDataBase", () => {
  it("defaults to the world's folder under the base path", () => {
    expect(resolveDataBase({ world: "tinynyc" })).toBe("/data/tinynyc");
    expect(resolveDataBase({ world: "tinyrao", basePath: "/tinyrao/" })).toBe(
      "/tinyrao/data/tinyrao",
    );
    expect(resolveDataBase({ world: "tinyrao", dataBase: "  " })).toBe("/data/tinyrao");
  });

  it("lets NEXT_PUBLIC_DATA_BASE put the data anywhere", () => {
    expect(
      resolveDataBase({ world: "tinyrao", basePath: "/tinyrao", dataBase: "/tinyrao/data/" }),
    ).toBe("/tinyrao/data");
    expect(resolveDataBase({ world: "tinyrao", dataBase: "https://cdn.example.com/rao" })).toBe(
      "https://cdn.example.com/rao",
    );
  });
});

describe("dataUrl", () => {
  it("sits in the data folder and carries the build id", () => {
    expect(dataUrl("tiles/2/3_4.webp", "b17", "/tinynyc/data")).toBe(
      "/tinynyc/data/tiles/2/3_4.webp?v=b17",
    );
    expect(dataUrl("/places.json", "a b", "/data/tinynyc")).toBe(
      "/data/tinynyc/places.json?v=a%20b",
    );
  });

  it("uses the active world's folder by default", () => {
    expect(dataUrl("manifest.json")).toBe("/data/tinysz-core/manifest.json");
  });
});

describe("parseFlights", () => {
  const path = [-47.8, -21.1, 300, -47.77, -21.13, 0];

  it("treats a file without flights as having none", () => {
    expect(parseFlights(undefined)).toEqual([]);
    expect(parseFlights("nope")).toEqual([]);
  });

  it("keeps what can be flown and drops the rest", () => {
    const flights = parseFlights([
      { kind: "plane", path, loop: false, speed: 80, pause: 12 },
      { kind: "helicopter", path, loop: true },
      { kind: "zeppelin", path, loop: true },
      { kind: "plane", path: [1, 2, 3], loop: false },
      { kind: "plane", path: [1, 2, 3, 4, 5], loop: false },
      { kind: "plane", path: [1, 2, 3, 4, "5", 6], loop: false },
      null,
    ]);
    expect(flights).toEqual([
      { kind: "plane", path, loop: false, speed: 80, pause: 12 },
      { kind: "helicopter", path, loop: true, speed: undefined, pause: undefined },
    ]);
  });

  it("ignores a speed or pause that makes no sense", () => {
    const [flight] = parseFlights([{ kind: "plane", path, loop: "yes", speed: -3, pause: -1 }]);
    expect(flight).toEqual({
      kind: "plane",
      path,
      loop: false,
      speed: undefined,
      pause: undefined,
    });
  });
});

const valid = {
  name: "tinynyc",
  build: "t1",
  tileSize: 512,
  origin: { x: 0, y: 0 },
  levels: [
    { z: 1, cols: 1, rows: 1, tiles: "AQ==" },
    { z: 0, cols: 2, rows: 2, tiles: "Dw==" },
  ],
  bounds: { minX: 0, minY: 0, maxX: 1024, maxY: 1024 },
  start: { lon: -73.98, lat: 40.75, scale: 1 },
  maxScale: 3,
  northDeg: 30,
  geo: { lon0: -73.98, lat0: 40.75, betaDeg: 28.9, k: 2, kz: 2.45 },
  overview: { src: "overview.webp", width: 256, height: 256 },
  attribution: ["© OpenStreetMap contributors"],
};

describe("parseManifest", () => {
  it("accepts a manifest and sorts its levels finest first", () => {
    const m = parseManifest(valid);
    expect(m.levels.map((l) => l.z)).toEqual([0, 1]);
    expect(m.attribution).toEqual(["© OpenStreetMap contributors"]);
  });

  it("names what is wrong with a broken one", () => {
    expect(() => parseManifest(null)).toThrow(/not an object/);
    expect(() => parseManifest({ ...valid, tileSize: 0 })).toThrow(/tileSize/);
    expect(() => parseManifest({ ...valid, levels: [] })).toThrow(/levels/);
    expect(() =>
      parseManifest({ ...valid, bounds: { minX: 5, minY: 0, maxX: 5, maxY: 9 } }),
    ).toThrow(/bounds/);
    expect(() => parseManifest({ ...valid, geo: { ...valid.geo, k: 0 } })).toThrow(/geo/);
    expect(() => parseManifest({ ...valid, start: {} })).toThrow(/start/);
  });

  it("versions the indexes on their own when it says so, else with the tiles", () => {
    expect(parseManifest({ ...valid, build: "t1" }).indexes).toBe("t1");
    expect(parseManifest({ ...valid, build: "t1", indexes: "i2" }).indexes).toBe("i2");
    expect(parseManifest({ ...valid, build: "t1", indexes: "" }).indexes).toBe("t1");
    expect(parseManifest({ ...valid, build: "t1", indexes: 7 }).indexes).toBe("t1");
  });

  it("keeps a restyle layer when the manifest names one", () => {
    expect(parseManifest(valid).restyle).toBeUndefined();
    expect(parseManifest({ ...valid, restyle: { dir: "tiles-restyled" } }).restyle).toEqual({
      dir: "tiles-restyled",
    });
    expect(parseManifest({ ...valid, restyle: { dir: 4 } }).restyle).toBeUndefined();
  });
});

describe("hasMapLife", () => {
  it("is false when the file has no ferries, flights, traffic or birds", () => {
    expect(hasMapLife({ ferries: [], flights: [] })).toBe(false);
    expect(hasMapLife({ ferries: [] })).toBe(false);
  });

  it("is true when there is at least one ferry or one flight", () => {
    expect(
      hasMapLife({
        ferries: [{ name: "Shekou ferry", path: [113.913, 22.478, 113.925, 22.478] }],
        flights: [],
      }),
    ).toBe(true);
    expect(
      hasMapLife({
        ferries: [],
        flights: [
          { kind: "helicopter", path: [114.068, 22.545, 240, 114.058, 22.538, 260], loop: true },
        ],
      }),
    ).toBe(true);
  });

  it("is true when there is traffic or a bird path and nothing else", () => {
    expect(
      hasMapLife({
        ferries: [],
        traffic: [{ kind: "car", path: [114.06, 22.54, 114.07, 22.54] }],
      }),
    ).toBe(true);
    expect(
      hasMapLife({
        ferries: [],
        birds: [{ path: [114.06, 22.54, 40, 114.07, 22.55, 50], loop: true }],
      }),
    ).toBe(true);
  });
});

describe("parseLife", () => {
  it("keeps a traffic route and a bird path, and drops broken ones", () => {
    const life = parseLife({
      ferries: [{ name: "Shekou ferry", path: [113.913, 22.478, 113.925, 22.478] }],
      traffic: [
        { kind: "car", path: [114.06, 22.54, 114.07, 22.54], speed: 14 },
        { kind: "train", path: [114.06, 22.54, 114.07, 22.54] },
        { kind: "bus", path: [114.06] },
        { kind: "bike", path: [114.0, 22.5, 114.01, 22.51] },
      ],
      birds: [
        { path: [114.06, 22.54, 40, 114.07, 22.55, 50], loop: true, speed: 12 },
        { path: [114.06, 22.54] },
      ],
    });
    expect(life.ferries).toHaveLength(1);
    expect(parseTraffic(life.traffic)).toEqual(life.traffic);
    expect(life.traffic).toEqual([
      { kind: "car", path: [114.06, 22.54, 114.07, 22.54], speed: 14 },
      { kind: "bike", path: [114.0, 22.5, 114.01, 22.51] },
    ]);
    expect(parseBirds(life.birds)).toEqual(life.birds);
    expect(life.birds).toEqual([
      { path: [114.06, 22.54, 40, 114.07, 22.55, 50], loop: true, speed: 12 },
    ]);
  });

  it("returns empty lists when the body is not a life file", () => {
    expect(parseLife(null)).toEqual({ ferries: [], flights: [], traffic: [], birds: [] });
    expect(parseLife({})).toEqual({ ferries: [], flights: [], traffic: [], birds: [] });
  });
});
