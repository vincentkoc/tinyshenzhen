"use client";

import { useEffect, useState, useSyncExternalStore } from "react";
import { useI18n } from "@/hooks/use-i18n";
import type { TilePack } from "@/map/tile-pack";

function connection() {
  return (navigator as Navigator & { connection?: EventTarget & { saveData?: boolean } })
    .connection;
}
function subscribe(listener: () => void) {
  const conn = connection();
  conn?.addEventListener("change", listener);
  return () => conn?.removeEventListener("change", listener);
}

type Phase = "working" | "ready" | "partial" | "limited";

export function TilePreloadBadge({ pack }: { pack: TilePack }) {
  const { t } = useI18n();
  const saveData = useSyncExternalStore(
    subscribe,
    () => !!connection()?.saveData,
    () => false,
  );
  const [attempt, setAttempt] = useState(0);
  const [count, setCount] = useState(0);
  const [phase, setPhase] = useState<Phase>("working");
  const paused = saveData && attempt === 0;
  useEffect(() => {
    if (paused) return;
    const abort = new AbortController();
    // Let the visible map get a head start. Manual requests need not wait.
    const timer = setTimeout(
      () => {
        void pack
          .warm(abort.signal, (ready) => {
            if (ready % 8 === 0) setCount(ready);
          })
          .then((result) => {
            if (!abort.signal.aborted) {
              setCount(result.ready);
              setPhase(result.phase);
            }
          })
          .catch(() => {
            if (!abort.signal.aborted) setPhase("partial");
          });
      },
      attempt ? 0 : 1000,
    );
    return () => {
      clearTimeout(timer);
      abort.abort();
    };
  }, [pack, attempt, paused]);

  const state = paused && phase !== "ready" ? "paused" : phase;
  return (
    <div
      data-tile-pack={state}
      className="sign fixed right-(--edge-r) bottom-[calc(var(--edge-b)+2.1rem)] z-10 rounded-full px-3 py-1 text-xs text-paper"
    >
      <span role="status">{t.tilePack[state]}</span>
      {state !== "paused" && (
        <span className="tabular-nums">
          {" "}
          · {count}/{pack.total}
        </span>
      )}
      {(state === "paused" || state === "partial") && (
        <button
          type="button"
          className="ml-2 underline focus-visible:text-taxi"
          onClick={() => {
            setPhase("working");
            setAttempt((n) => n + 1);
          }}
        >
          {state === "paused" ? t.tilePack.start : t.loadError.retry}
        </button>
      )}
    </div>
  );
}
