"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Camera, CameraOff, Database, Loader2, Radio, ShieldCheck, WifiOff } from "lucide-react";
import {
  fetchHealth,
  fetchLiveCameraStatus,
  startLiveCamera,
  stopLiveCamera,
  type HealthResponse,
} from "@/lib/apiClient";

export interface LiveDefenseRoomToggleProps {
  liveDefenseMode: boolean;
  onToggle: (enabled: boolean) => void;
  externalTrackletCount?: number | null;
  onHealthUpdate?: (health: HealthResponse) => void;
  onLiveCameraStatusChange?: (active: boolean) => void;
}

export function LiveDefenseRoomToggle({
  liveDefenseMode,
  onToggle,
  externalTrackletCount = null,
  onHealthUpdate,
  onLiveCameraStatusChange,
}: LiveDefenseRoomToggleProps) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState<boolean>(false);

  // Live camera state
  const [cameraActive, setCameraActive] = useState<boolean>(false);
  const [cameraLoading, setCameraLoading] = useState<boolean>(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [finalizing, setFinalizing] = useState<boolean>(false);

  // Poll /health every 5 s
  useEffect(() => {
    let active = true;

    const pollHealth = async () => {
      try {
        const data = await fetchHealth();
        if (!active) return;
        setHealth(data);
        setOffline(false);
        onHealthUpdate?.(data);
      } catch {
        if (!active) return;
        setOffline(true);
      }
    };

    void pollHealth();
    const timer = setInterval(() => { void pollHealth(); }, 5000);
    return () => { active = false; clearInterval(timer); };
  }, [onHealthUpdate]);

  // Sync live camera status on mount and every 3 s
  useEffect(() => {
    let active = true;

    const syncStatus = async () => {
      try {
        const status = await fetchLiveCameraStatus();
        if (!active) return;
        setCameraActive(status.active);
        onLiveCameraStatusChange?.(status.active);
      } catch {
        // API may be offline; keep last known state
      }
    };

    void syncStatus();
    const timer = setInterval(() => { void syncStatus(); }, 3000);
    return () => { active = false; clearInterval(timer); };
  }, [onLiveCameraStatusChange]);

  const handleStartCamera = useCallback(async () => {
    setCameraLoading(true);
    setCameraError(null);
    try {
      await startLiveCamera();
      setCameraActive(true);
      onLiveCameraStatusChange?.(true);
      // Switch UI to Live Defense Room mode automatically
      onToggle(true);
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : "Failed to start camera.");
    } finally {
      setCameraLoading(false);
    }
  }, [onLiveCameraStatusChange, onToggle]);

  const handleStopCamera = useCallback(async () => {
    setCameraLoading(true);
    setFinalizing(true);
    setCameraError(null);
    try {
      await stopLiveCamera();
      setCameraActive(false);
      onLiveCameraStatusChange?.(false);
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : "Failed to stop camera.");
    } finally {
      setCameraLoading(false);
      setFinalizing(false);
    }
  }, [onLiveCameraStatusChange]);

  const indexedCount = externalTrackletCount ?? health?.total_indexed_tracklets ?? null;

  return (
    <div className="flex flex-wrap items-center gap-3">
      {/* Live FAISS Index Counter */}
      <div className="inline-flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/90 px-3 py-1.5 text-xs">
        <Database className="h-3.5 w-3.5 text-cyan-400" />
        <span className="text-slate-400">Indexed Tracklets:</span>
        <span className="font-mono font-semibold text-slate-100">
          {indexedCount !== null ? indexedCount.toLocaleString() : "--"}
        </span>
      </div>

      {/* Backend Health / Model Status Pill */}
      <div
        className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 font-mono text-xs ${
          offline
            ? "border-rose-500/40 bg-rose-950/50 text-rose-300"
            : "border-emerald-500/30 bg-emerald-950/40 text-emerald-300"
        }`}
      >
        {offline ? (
          <>
            <WifiOff className="h-3.5 w-3.5" />
            <span>API OFFLINE</span>
          </>
        ) : (
          <>
            <ShieldCheck className="h-3.5 w-3.5" />
            <span>{health ? health.model_status.toUpperCase() : "CONNECTING"}</span>
          </>
        )}
      </div>

      {/* Campus vs. Live Defense Room Mode Toggle */}
      <div
        role="group"
        aria-label="Camera scope selector"
        className="inline-flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs"
      >
        <button
          type="button"
          onClick={() => onToggle(false)}
          className={`rounded-md px-3 py-1.5 font-medium transition ${
            !liveDefenseMode
              ? "bg-cyan-500/20 text-cyan-200"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          All Campus Cameras
        </button>
        <button
          type="button"
          onClick={() => onToggle(true)}
          className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
            liveDefenseMode
              ? "bg-rose-500/20 text-rose-200"
              : "text-slate-400 hover:text-slate-200"
          }`}
        >
          <Radio
            className={`h-3.5 w-3.5 ${
              liveDefenseMode ? "animate-pulse text-rose-400" : "text-slate-500"
            }`}
          />
          <span>Live Defense Room</span>
        </button>
      </div>

      {/* Live Camera Start / Stop Controls */}
      {cameraActive ? (
        <button
          type="button"
          onClick={() => void handleStopCamera()}
          disabled={cameraLoading}
          className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/50 bg-rose-950/50 px-3 py-1.5 text-xs font-semibold text-rose-300 transition hover:bg-rose-900/60 disabled:opacity-60"
          title="Stop live camera and finalise webcam_0.mp4"
        >
          {cameraLoading && finalizing ? (
            <>
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              <span>Finalizing MP4…</span>
            </>
          ) : cameraLoading ? (
            <>
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              <span>Stopping…</span>
            </>
          ) : (
            <>
              <CameraOff className="h-3.5 w-3.5" />
              <span>Stop Live Camera</span>
            </>
          )}
        </button>
      ) : (
        <button
          type="button"
          onClick={() => void handleStartCamera()}
          disabled={cameraLoading || offline}
          className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/50 bg-emerald-950/50 px-3 py-1.5 text-xs font-semibold text-emerald-300 transition hover:bg-emerald-900/60 disabled:opacity-60"
          title="Start live webcam (source 0) and stream to FAISS"
        >
          {cameraLoading ? (
            <>
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              <span>Starting…</span>
            </>
          ) : (
            <>
              <Camera className="h-3.5 w-3.5" />
              <span>Start Live Camera</span>
            </>
          )}
        </button>
      )}

      {/* Camera error notice */}
      {cameraError && (
        <span className="max-w-xs truncate rounded border border-rose-500/30 bg-rose-950/40 px-2 py-1 font-mono text-[11px] text-rose-300">
          {cameraError}
        </span>
      )}
    </div>
  );
}
