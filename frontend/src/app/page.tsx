"use client";

import { useState, useEffect } from "react";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";
import { createGame } from "@/lib/api";

export default function Home() {
  const router = useRouter();
  const [loading, setLoading] = useState(false);
  const [bootPhase, setBootPhase] = useState(0);
  const [showRules, setShowRules] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  useEffect(() => {
    const timers = [
      setTimeout(() => setBootPhase(1), 200),
      setTimeout(() => setBootPhase(2), 600),
      setTimeout(() => setBootPhase(3), 1000),
      setTimeout(() => setBootPhase(4), 1400),
    ];
    return () => timers.forEach(clearTimeout);
  }, []);

  const startGame = async (vsComputer: boolean) => {
    setErrorMessage(null);
    setLoading(true);
    try {
      const result = await createGame(vsComputer);
      router.push(`/game/${result.gameId}`);
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Unable to reach the game service."
      );
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col items-center justify-center relative overflow-hidden">
      {/* Background grid pattern */}
      <div
        className="absolute inset-0 pointer-events-none opacity-[0.03]"
        style={{
          backgroundImage:
            "linear-gradient(var(--phosphor-ghost) 1px, transparent 1px), linear-gradient(90deg, var(--phosphor-ghost) 1px, transparent 1px)",
          backgroundSize: "40px 40px",
        }}
      />

      {/* Radar display */}
      <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
        {[160, 260, 380].map((size, i) => (
          <div
            key={size}
            className="absolute rounded-full border"
            style={{
              width: size,
              height: size,
              borderColor: `rgba(0, 255, 65, ${0.06 - i * 0.015})`,
            }}
          />
        ))}
        {/* Crosshairs */}
        <div
          className="absolute w-[380px] h-px"
          style={{ background: "linear-gradient(90deg, transparent, rgba(0,255,65,0.04), transparent)" }}
        />
        <div
          className="absolute h-[380px] w-px"
          style={{ background: "linear-gradient(180deg, transparent, rgba(0,255,65,0.04), transparent)" }}
        />
        {/* Sweep */}
        <div
          className="absolute w-48 h-0.5 origin-left animate-radar"
          style={{
            background: "linear-gradient(90deg, rgba(0,255,65,0.2), transparent)",
          }}
        />
      </div>

      {/* Terminal content */}
      <div className="z-10 w-full max-w-lg px-6">
        {/* System header */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: bootPhase >= 1 ? 1 : 0 }}
          className="mb-8"
        >
          <div className="flex items-center gap-2 mb-1">
            <div className="w-1.5 h-1.5 rounded-full bg-[var(--phosphor)] animate-pulse-glow" />
            <span
              className="text-[10px] uppercase tracking-[0.4em]"
              style={{ color: "var(--phosphor-dim)" }}
            >
              Naval Command Terminal v2.1.0
            </span>
          </div>
          <div className="h-px" style={{ background: "linear-gradient(90deg, var(--phosphor-faint), transparent)" }} />
        </motion.div>

        {/* Title block */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: bootPhase >= 2 ? 1 : 0 }}
          className="mb-10"
        >
          <h1
            className="text-5xl md:text-7xl font-bold tracking-tight leading-none mb-2 glow-green"
            style={{
              fontFamily: "'Orbitron', sans-serif",
              color: "var(--phosphor)",
            }}
          >
            BATTLESHIP
          </h1>
          <div className="flex items-center gap-3 mt-3">
            <div className="h-px flex-1" style={{ background: "var(--crt-border)" }} />
            <span
              className="text-[9px] uppercase tracking-[0.3em]"
              style={{ color: "var(--text-dim)" }}
            >
              Tactical Warfare System
            </span>
            <div className="h-px flex-1" style={{ background: "var(--crt-border)" }} />
          </div>
        </motion.div>

        {/* Boot log */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: bootPhase >= 3 ? 1 : 0 }}
          className="mb-8 text-[11px] leading-6"
          style={{ color: "var(--phosphor-dim)" }}
        >
          <p>{bootPhase >= 3 && ">"} SYSTEMS CHECK .............. <span style={{ color: "var(--phosphor)" }}>OK</span></p>
          <p>{bootPhase >= 3 && ">"} WEAPONS ONLINE ............. <span style={{ color: "var(--phosphor)" }}>OK</span></p>
          <p>{bootPhase >= 3 && ">"} SONAR ARRAY ................ <span style={{ color: "var(--phosphor)" }}>OK</span></p>
          <p>{bootPhase >= 4 && ">"} AWAITING COMMAND<span className="animate-blink">_</span></p>
        </motion.div>

        {/* Action buttons */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: bootPhase >= 4 ? 1 : 0 }}
          className="flex flex-col gap-3"
        >
          <motion.button
            onClick={() => startGame(true)}
            disabled={loading}
            className="w-full py-4 text-left px-5 text-sm uppercase tracking-wider transition-all duration-200 disabled:opacity-40"
            style={{
              background: "var(--crt-surface)",
              border: "1px solid var(--phosphor-ghost)",
              color: "var(--phosphor)",
            }}
            whileHover={{
              borderColor: "var(--phosphor-dim)",
              boxShadow: "0 0 15px rgba(0, 255, 65, 0.1), inset 0 0 15px rgba(0, 255, 65, 0.03)",
            }}
            whileTap={{ scale: 0.99 }}
          >
            <span className="flex items-center justify-between">
              <span className="flex items-center gap-3">
                <span style={{ color: "var(--phosphor-faint)" }}>[1]</span>
                {loading ? "Deploying Fleet..." : "Battle vs Computer"}
              </span>
              <span style={{ color: "var(--phosphor-faint)" }}>&gt;</span>
            </span>
          </motion.button>

          <motion.button
            onClick={() => startGame(false)}
            disabled={loading}
            className="w-full py-4 text-left px-5 text-sm uppercase tracking-wider transition-all duration-200 disabled:opacity-40"
            style={{
              background: "var(--crt-surface)",
              border: "1px solid var(--crt-border)",
              color: "var(--text-dim)",
            }}
            whileHover={{
              borderColor: "var(--phosphor-ghost)",
              color: "var(--phosphor-dim)",
              boxShadow: "0 0 10px rgba(0, 255, 65, 0.05)",
            }}
            whileTap={{ scale: 0.99 }}
          >
            <span className="flex items-center justify-between">
              <span className="flex items-center gap-3">
                <span style={{ color: "var(--text-ghost)" }}>[2]</span>
                Local Multiplayer
              </span>
              <span style={{ color: "var(--text-ghost)" }}>&gt;</span>
            </span>
          </motion.button>
        </motion.div>

        {errorMessage && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: bootPhase >= 4 ? 1 : 0 }}
            className="mt-4 border px-4 py-3 text-[11px] leading-5"
            style={{
              background: "rgba(255, 90, 90, 0.08)",
              borderColor: "rgba(255, 90, 90, 0.28)",
              color: "#ff8e8e",
            }}
          >
            {errorMessage}
          </motion.div>
        )}

        {/* Rules toggle */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: bootPhase >= 4 ? 1 : 0 }}
          className="mt-6"
        >
          <button
            onClick={() => setShowRules((v) => !v)}
            className="w-full py-2.5 px-4 text-left text-[11px] uppercase tracking-wider transition-all duration-200 flex items-center justify-between"
            style={{
              background: "var(--crt-surface)",
              border: "1px solid var(--crt-border)",
              color: "var(--text-dim)",
            }}
          >
            <span className="flex items-center gap-3">
              <span style={{ color: "var(--text-ghost)" }}>[?]</span>
              Rules &amp; Manual
            </span>
            <span
              className="transition-transform duration-200"
              style={{
                color: "var(--text-ghost)",
                transform: showRules ? "rotate(90deg)" : "rotate(0deg)",
              }}
            >
              &gt;
            </span>
          </button>

          {showRules && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              className="overflow-hidden"
              style={{
                background: "var(--crt-bg)",
                border: "1px solid var(--crt-border)",
                borderTop: "none",
              }}
            >
              <div className="p-4 text-[10px] leading-5" style={{ color: "var(--text-dim)" }}>
                {/* Fleet */}
                <div className="mb-4">
                  <p className="uppercase tracking-[0.2em] mb-2" style={{ color: "var(--phosphor-faint)" }}>
                    Fleet Composition
                  </p>
                  <div className="grid grid-cols-2 gap-x-4 gap-y-1 ml-2">
                    <span><span style={{ color: "var(--sub-cyan)" }}>S</span> Submarine ×2</span>
                    <span>2 cells · Rectangle</span>
                    <span><span style={{ color: "var(--des-green)" }}>D</span> Destroyer ×3</span>
                    <span>3 cells · Rectangle</span>
                    <span><span style={{ color: "var(--bat-magenta)" }}>B</span> Battleship ×3</span>
                    <span>4 cells · T-Shape</span>
                    <span><span style={{ color: "var(--car-amber)" }}>C</span> Carrier ×2</span>
                    <span>7 cells · Z-Shape</span>
                  </div>
                </div>

                <div className="h-px mb-4" style={{ background: "var(--crt-border)" }} />

                {/* Actions */}
                <div className="mb-4">
                  <p className="uppercase tracking-[0.2em] mb-2" style={{ color: "var(--phosphor-faint)" }}>
                    Actions Per Turn
                  </p>
                  <div className="space-y-2 ml-2">
                    <div>
                      <span style={{ color: "var(--hit-red)" }}>FIRE</span>
                      {" — "}Select a coordinate on the enemy grid. Reports hit or miss.
                      If you hit a ship, it shows the ship type. Sink all enemy ships to win.
                    </div>
                    <div>
                      <span style={{ color: "var(--amber)" }}>MOVE</span>
                      {" — "}Relocate one of your ships to a new position.
                      Select the ship, then choose a destination and orientation.
                      Hit squares on the ship stay hit after moving. Limited uses (3 per game).
                    </div>
                    <div>
                      <span style={{ color: "var(--phosphor)" }}>SONAR</span>
                      {" — "}Scan a region centered on any coordinate.
                      Reports the count of squares occupied by each ship type
                      in a diamond pattern (radius 3). Limited uses (1 per game).
                    </div>
                  </div>
                </div>

                <div className="h-px mb-4" style={{ background: "var(--crt-border)" }} />

                {/* Sonar diagram */}
                <div className="mb-4">
                  <p className="uppercase tracking-[0.2em] mb-2" style={{ color: "var(--phosphor-faint)" }}>
                    Sonar Scan Pattern
                  </p>
                  <pre
                    className="text-[9px] leading-4 flex justify-center"
                    style={{ color: "var(--phosphor-ghost)" }}
                  >
{`   *
  ***
 *****
***C***
 *****
  ***
   *`}
                  </pre>
                  <p className="mt-1.5 ml-2" style={{ color: "var(--text-ghost)" }}>
                    C = center coordinate. Reports ship square counts, not positions.
                  </p>
                </div>

                <div className="h-px mb-4" style={{ background: "var(--crt-border)" }} />

                {/* Board info */}
                <div>
                  <p className="uppercase tracking-[0.2em] mb-2" style={{ color: "var(--phosphor-faint)" }}>
                    Board
                  </p>
                  <p className="ml-2">
                    10 columns (0–9) × 20 rows (A–T). Players take turns.
                    Each turn you choose one action: Fire, Move, or Sonar.
                    First to sink all enemy ships wins.
                  </p>
                </div>
              </div>
            </motion.div>
          )}
        </motion.div>

        {/* Footer specs */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: bootPhase >= 4 ? 1 : 0 }}
          className="mt-6 flex items-center justify-between text-[9px]"
          style={{ color: "var(--text-ghost)" }}
        >
          <span>10×20 GRID</span>
          <span>10 VESSELS</span>
          <span>FIRE / MOVE / SONAR</span>
        </motion.div>
      </div>
    </div>
  );
}
