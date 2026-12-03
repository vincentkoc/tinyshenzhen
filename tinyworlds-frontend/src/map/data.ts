import {
  parseManifest,
  type Hood,
  type HoodsFile,
  type Manifest,
  type Place,
  type PlacesFile,
} from "./manifest";

import { activeStrings } from "@/i18n";
import { DEFAULT_LOCALE, type Locale } from "@/i18n/locale";
import { WORLD } from "@/worlds";
import type { BirdPath, Flight, LifeFile, TrafficKind, TrafficRoute } from "./life";
import { parseLifeGround, type LifeGround } from "./life-ground";
import { parseSights, parseSightTexts, type Sight, type SightTexts } from "./sights";
import { parseQuiz, type QuizQuestion } from "./quiz";

const trimSlashes = (value: string | undefined): string => (value ?? "").trim().replace(/\/+$/, "");

/**
 * Where a world's data folder is served from: NEXT_PUBLIC_DATA_BASE when it is set, otherwise
 * `<base path>/data/<world>`, which is where the pipeline writes it under public/.
 */
export function resolveDataBase(env: {
  dataBase?: string;
  basePath?: string;
  world: string;
}): string {
  return trimSlashes(env.dataBase) || `${trimSlashes(env.basePath)}/data/${env.world}`;
}

const DATA_BASE = resolveDataBase({
  dataBase: process.env.NEXT_PUBLIC_DATA_BASE,
  basePath: process.env.NEXT_PUBLIC_BASE_PATH,
  world: WORLD.id,
});

/** URL of a file in the world's data folder, with the build id as a cache key. */
export function dataUrl(path: string, build?: string, dataBase = DATA_BASE): string {
  const url = `${dataBase}/${path.replace(/^\/+/, "")}`;
  return build ? `${url}?v=${encodeURIComponent(build)}` : url;
}

/** The renderer and the optional full-map preload must use the same versioned tile URL. */
export function tileUrl(
  dir: string,
  z: number,
  tx: number,
  ty: number,
  build: string,
  dataBase?: string,
): string {
  return dataUrl(`${dir}/${z}/${tx}_${ty}.webp`, build, dataBase);
}

async function getJson(url: string, init?: RequestInit): Promise<unknown> {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(activeStrings().errors.answered(url, res.status));
  return res.json();
}

/** The manifest names the build, so it is the one file always revalidated with the server. */
export async function loadManifest(signal?: AbortSignal): Promise<Manifest> {
  return parseManifest(await getJson(dataUrl("manifest.json"), { cache: "no-cache", signal }));
}

export async function loadPlaces(build: string, signal?: AbortSignal): Promise<Place[]> {
  const file = (await getJson(dataUrl("places.json", build), { signal })) as Partial<PlacesFile>;
  if (!Array.isArray(file?.places)) throw new Error("places.json has no places");
  return file.places.filter(
    (p) => p && typeof p.n === "string" && Number.isFinite(p.lon) && Number.isFinite(p.lat),
  );
}

/** Keeps the flights of a life.json that can actually be flown; a data set without any is fine. */
export function parseFlights(value: unknown): Flight[] {
  if (!Array.isArray(value)) return [];
  const flights: Flight[] = [];
  for (const f of value as Partial<Flight>[]) {
    if (!f || (f.kind !== "helicopter" && f.kind !== "plane")) continue;
    const path = f.path;
    if (!Array.isArray(path) || path.length < 6 || path.length % 3 !== 0) continue;
    if (!path.every((n) => typeof n === "number" && Number.isFinite(n))) continue;
    const positive = (n: unknown): number | undefined =>
      typeof n === "number" && Number.isFinite(n) && n > 0 ? n : undefined;
    flights.push({
      kind: f.kind,
      path,
      loop: f.loop === true,
      speed: positive(f.speed),
      pause: typeof f.pause === "number" && f.pause >= 0 ? f.pause : undefined,
    });
  }
  return flights;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function finiteNumbers(value: unknown, min: number, stride: number): number[] | null {
  if (!Array.isArray(value) || value.length < min || value.length % stride !== 0) return null;
  const path: number[] = [];
  for (const n of value) {
    if (typeof n !== "number" || !Number.isFinite(n)) return null;
    path.push(n);
  }
  return path;
}

const TRAFFIC_KINDS: ReadonlySet<string> = new Set(["car", "bus", "bike"]);

function isTrafficKind(value: unknown): value is TrafficKind {
  return typeof value === "string" && TRAFFIC_KINDS.has(value);
}

/** Keeps traffic routes that have a kind and a path of lon/lat pairs. */
export function parseTraffic(value: unknown): TrafficRoute[] {
  if (!Array.isArray(value)) return [];
  const routes: TrafficRoute[] = [];
  for (const item of value) {
    if (!isRecord(item) || !isTrafficKind(item.kind)) continue;
    const path = finiteNumbers(item.path, 4, 2);
    if (!path) continue;
    const route: TrafficRoute = { kind: item.kind, path };
    if (typeof item.speed === "number" && Number.isFinite(item.speed) && item.speed > 0) {
      route.speed = item.speed;
    }
    routes.push(route);
  }
  return routes;
}

/** Keeps bird paths that are [lon, lat, alt, ...] triples. */
export function parseBirds(value: unknown): BirdPath[] {
  if (!Array.isArray(value)) return [];
  const birds: BirdPath[] = [];
  for (const item of value) {
    if (!isRecord(item)) continue;
    const path = finiteNumbers(item.path, 6, 3);
    if (!path) continue;
    const bird: BirdPath = { path, loop: item.loop === true };
    if (typeof item.speed === "number" && Number.isFinite(item.speed) && item.speed > 0) {
      bird.speed = item.speed;
    }
    if (typeof item.pause === "number" && item.pause >= 0) bird.pause = item.pause;
    birds.push(bird);
  }
  return birds;
}

function parseFerries(value: unknown): LifeFile["ferries"] {
  if (!Array.isArray(value)) return [];
  const ferries: LifeFile["ferries"] = [];
  for (const item of value) {
    if (!isRecord(item)) continue;
    const path = finiteNumbers(item.path, 4, 2);
    if (!path) continue;
    const name = item.name;
    ferries.push({ name: typeof name === "string" ? name : "", path });
  }
  return ferries;
}

/** Turns a life.json body into a LifeFile; missing traffic or birds is fine. */
export function parseLife(value: unknown): LifeFile {
  const file = isRecord(value) ? value : {};
  return {
    ferries: parseFerries(file.ferries),
    flights: parseFlights(file.flights),
    traffic: parseTraffic(file.traffic),
    birds: parseBirds(file.birds),
  };
}

/** Routes for the life layer. Optional: an older data set simply has no ferries or flights. */
export async function loadLife(build: string, signal?: AbortSignal): Promise<LifeFile> {
  return parseLife(await getJson(dataUrl("life.json", build), { signal }));
}

/** Road/building mask used to hide ground movers behind facades. Missing is fine. */
export async function loadLifeGround(
  build: string,
  signal?: AbortSignal,
): Promise<LifeGround | null> {
  const res = await fetch(dataUrl("life-ground.bin.gz", build), { signal });
  if (res.status === 404) return null;
  if (!res.ok)
    throw new Error(
      activeStrings().errors.answered(dataUrl("life-ground.bin.gz", build), res.status),
    );
  const buf = await res.arrayBuffer();
  const ds = new DecompressionStream("gzip");
  const raw = await new Response(new Blob([buf]).stream().pipeThrough(ds)).arrayBuffer();
  return parseLifeGround(new Uint8Array(raw));
}

/** True when the world has something for the "Life on the map" setting to show. */
export function hasMapLife(life: LifeFile): boolean {
  return (
    life.ferries.length > 0 ||
    (life.flights?.length ?? 0) > 0 ||
    (life.traffic?.length ?? 0) > 0 ||
    (life.birds?.length ?? 0) > 0
  );
}

/** A data file that may not exist: null for a 404, the parsed JSON otherwise. */
async function getOptionalJson(url: string, signal?: AbortSignal): Promise<unknown> {
  const res = await fetch(url, { signal });
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(activeStrings().errors.answered(url, res.status));
  return res.json();
}

/** The structures that light up under the pointer. A data set without them has none. */
export async function loadSights(build: string, signal?: AbortSignal): Promise<Sight[]> {
  return parseSights(await getOptionalJson(dataUrl("sights.json", build), signal));
}

/**
 * A data file written once per interface language (`sights.pt-BR.json`). A language the data set
 * was built without (a newer one than the data) reads the English file rather than nothing.
 */
async function getLocalizedJson(
  name: string,
  build: string,
  locale: Locale,
  signal?: AbortSignal,
): Promise<unknown> {
  const own = await getOptionalJson(dataUrl(`${name}.${locale}.json`, build), signal);
  if (own !== null || locale === DEFAULT_LOCALE) return own;
  return getOptionalJson(dataUrl(`${name}.${DEFAULT_LOCALE}.json`, build), signal);
}

/** What Wikipedia says of the sights, in one interface language (else English). None when missing. */
export async function loadSightTexts(
  build: string,
  locale: Locale,
  signal?: AbortSignal,
): Promise<SightTexts> {
  return parseSightTexts(await getLocalizedJson("sights", build, locale, signal));
}

/** Guess the building's questions in one interface language (else English). None when missing. */
export async function loadQuiz(
  build: string,
  locale: Locale,
  signal?: AbortSignal,
): Promise<QuizQuestion[]> {
  return parseQuiz(await getLocalizedJson("quiz", build, locale, signal));
}

export async function loadHoods(build: string, signal?: AbortSignal): Promise<Hood[]> {
  const file = (await getJson(dataUrl("hoods.json", build), { signal })) as Partial<HoodsFile>;
  // an empty list is a legitimate answer: a city with no outlines to draw
  if (!Array.isArray(file?.hoods)) throw new Error("hoods.json has no hoods");
  return file.hoods.filter((h) => h && typeof h.name === "string" && Array.isArray(h.rings));
}
