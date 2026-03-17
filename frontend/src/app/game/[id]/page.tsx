"use client";

import { useEffect, useState, useCallback } from "react";
import { useParams, useRouter } from "next/navigation";
import { motion, AnimatePresence } from "framer-motion";
import Board from "@/components/Board";
import ShipPlacer from "@/components/ShipPlacer";
import PlacementBoard from "@/components/PlacementBoard";
import GameLog from "@/components/GameLog";
import {
  GameState,
  BoardData,
  ShipName,
  FireResult,
  SonarResult,
  MoveResult,
  ComputerTurnResult,
  SHIP_CATALOG,
  coordStr,
} from "@/lib/types";
import * as api from "@/lib/api";

/** Compute all cells in sonar diamond (Manhattan distance <= 3) around center */
function getSonarCells(centerRow: number, centerCol: number, rows: number, cols: number): Set<string> {
  const cells = new Set<string>();
  for (let r = centerRow - 3; r <= centerRow + 3; r++) {
    for (let c = centerCol - 3; c <= centerCol + 3; c++) {
      if (r >= 0 && r < rows && c >= 0 && c < cols) {
        if (Math.abs(r - centerRow) + Math.abs(c - centerCol) <= 3) {
          cells.add(`${r},${c}`);
        }
      }
    }
  }
  return cells;
}

function describeComputerTurn(turn: ComputerTurnResult): string {
  if (turn.actionType === "sonar") {
    return `Enemy used sonar at ${turn.coordinate} (Sub ${turn.submarines ?? 0}, Des ${turn.destroyers ?? 0}, Bat ${turn.battleships ?? 0}, Car ${turn.carriers ?? 0})`;
  }
  return turn.hit
    ? `Enemy hit your ${turn.shipName} at ${turn.coordinate}!${turn.sunk ? " SUNK!" : ""}`
    : `Enemy fired at ${turn.coordinate} — Miss`;
}

export default function GamePage() {
  const params = useParams();
  const router = useRouter();
  const gameId = Number(params.id);

  const [gameState, setGameState] = useState<GameState | null>(null);
  const [myBoard, setMyBoard] = useState<BoardData | null>(null);
  const [enemyBoard, setEnemyBoard] = useState<BoardData | null>(null);
  const [message, setMessage] = useState("");
  const [logMessages, setLogMessages] = useState<string[]>([]);
  const [action, setAction] = useState<"fire" | "move" | "sonar">("fire");
  const [moveStep, setMoveStep] = useState<"selectShip" | "selectDest">(
    "selectShip"
  );
  const [moveFrom, setMoveFrom] = useState("");
  const [moveOrientation, setMoveOrientation] = useState("V");
  const [sonarHighlight, setSonarHighlight] = useState<Set<string>>(new Set());
  const [sonarResultData, setSonarResultData] = useState<{
    coord: string;
    submarines: number;
    destroyers: number;
    battleships: number;
    carriers: number;
  } | null>(null);

  // Placement state
  const [nextShip, setNextShip] = useState<ShipName | null>(null);
  const [orientation, setOrientation] = useState("V");
  const [placedCount, setPlacedCount] = useState(0);

  const player = "A";

  const addLog = useCallback((msg: string) => {
    setLogMessages((prev) => [...prev, msg]);
  }, []);

  const refreshState = useCallback(async () => {
    const [state, myB, enemyB] = await Promise.all([
      api.getGameState(gameId),
      api.getBoard(gameId, player, "self"),
      api.getBoard(gameId, "B", "enemy"),
    ]);
    setGameState(state);
    setMyBoard(myB);
    setEnemyBoard(enemyB);

    if (state.phase === "placement") {
      const ships = await api.getShipsToPlace(gameId, player);
      setNextShip((ships.nextShip as ShipName) || null);
      setPlacedCount(ships.placedCount);
      if (ships.nextShip) {
        const info = SHIP_CATALOG[ships.nextShip as ShipName];
        if (info) {
          setOrientation(info.orientations[0]);
        }
      }
    }
  }, [gameId]);

  useEffect(() => {
    const timeoutId = window.setTimeout(() => {
      void refreshState();
    }, 0);
    return () => window.clearTimeout(timeoutId);
  }, [refreshState]);

  const handlePlace = async (row: number, col: number) => {
    if (!nextShip) return;
    const placement = coordStr(row, col) + orientation;
    const result = await api.placeShip(gameId, player, nextShip, placement);
    if (result.error) {
      setMessage(result.error);
    } else {
      setMessage(`${nextShip} deployed at ${coordStr(row, col)}`);
      addLog(`Deployed ${nextShip} at ${coordStr(row, col)} (${orientation})`);
      await refreshState();
    }
  };

  const handleFire = async (row: number, col: number) => {
    const coord = coordStr(row, col);
    const result: FireResult = await api.fireAt(gameId, player, coord);
    if (result.error) {
      setMessage(result.error);
      return;
    }
    if (result.hit) {
      const sunkMsg = result.sunk ? " — SUNK!" : "";
      setMessage(`Direct hit on ${result.shipName}!${sunkMsg}`);
      addLog(`FIRE ${coord}: Hit ${result.shipName}!${sunkMsg}`);
    } else {
      setMessage(`Shot at ${coord} — Miss`);
      addLog(`FIRE ${coord}: Miss`);
    }
    if (result.computerTurn) {
      const ct = result.computerTurn;
      const ctMsg = describeComputerTurn(ct);
      setTimeout(() => {
        setMessage(ctMsg);
        addLog(`ENEMY: ${ctMsg}`);
      }, 600);
      if (ct.gameOver) {
        setTimeout(() => refreshState(), 800);
        return;
      }
    }
    if (result.gameOver) {
      setTimeout(() => refreshState(), 400);
      return;
    }
    await refreshState();
  };

  const handleMoveSelect = (row: number, col: number) => {
    if (moveStep === "selectShip") {
      setMoveFrom(coordStr(row, col));
      setMoveStep("selectDest");
      setMessage(
        `Selected ship at ${coordStr(row, col)}. Choose destination.`
      );
    }
  };

  const handleMoveDest = async (row: number, col: number) => {
    const newPlacement = coordStr(row, col) + moveOrientation;
    const result: MoveResult = await api.moveShip(
      gameId,
      player,
      moveFrom,
      newPlacement
    );
    if (result.error) {
      setMessage(result.error);
      setMoveStep("selectShip");
      return;
    }
    setMessage(`${result.shipName} relocated successfully`);
    addLog(
      `MOVE: ${result.shipName} → ${coordStr(row, col)} (${moveOrientation})`
    );
    setMoveStep("selectShip");
    setAction("fire");

    if (result.computerTurn) {
      const ct = result.computerTurn;
      const ctMsg = describeComputerTurn(ct);
      setTimeout(() => {
        setMessage(ctMsg);
        addLog(`ENEMY: ${ctMsg}`);
      }, 600);
    }
    await refreshState();
  };

  const handleSonar = async (row: number, col: number) => {
    const coord = coordStr(row, col);
    const result: SonarResult = await api.sonarScan(gameId, player, coord);
    if (result.error) {
      setMessage(result.error);
      return;
    }

    // Highlight sonar area on enemy board
    const boardRows = enemyBoard?.grid.length || 20;
    const boardCols = enemyBoard?.grid[0]?.length || 10;
    setSonarHighlight(getSonarCells(row, col, boardRows, boardCols));

    // Store result for prominent display panel
    setSonarResultData({
      coord,
      submarines: result.submarines ?? 0,
      destroyers: result.destroyers ?? 0,
      battleships: result.battleships ?? 0,
      carriers: result.carriers ?? 0,
    });

    // Full-name messages
    const lines = [
      `Submarines occupy ${result.submarines} square${result.submarines !== 1 ? "s" : ""}`,
      `Destroyers occupy ${result.destroyers} square${result.destroyers !== 1 ? "s" : ""}`,
      `Battleships occupy ${result.battleships} square${result.battleships !== 1 ? "s" : ""}`,
      `Carriers occupy ${result.carriers} square${result.carriers !== 1 ? "s" : ""}`,
    ];
    setMessage(`Sonar scan at ${coord} complete`);
    addLog(`SONAR ${coord}:`);
    lines.forEach((l) => addLog(`  ${l}`));
    setAction("fire");

    // Auto-clear highlight after 5 seconds
    setTimeout(() => {
      setSonarHighlight(new Set());
      setSonarResultData(null);
    }, 8000);

    if (result.computerTurn) {
      const ct = result.computerTurn;
      const ctMsg = describeComputerTurn(ct);
      setTimeout(() => {
        setMessage(ctMsg);
        addLog(`ENEMY: ${ctMsg}`);
      }, 600);
    }
    await refreshState();
  };

  // ═══════════════════════════════════
  // LOADING
  // ═══════════════════════════════════
  if (!gameState || !myBoard) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <div className="text-center">
          <div
            className="w-10 h-10 border rounded-full animate-spin mx-auto mb-4"
            style={{
              borderColor: "var(--crt-border)",
              borderTopColor: "var(--phosphor)",
            }}
          />
          <p
            className="text-[10px] uppercase tracking-[0.3em]"
            style={{ color: "var(--phosphor-faint)" }}
          >
            Initializing<span className="animate-blink">_</span>
          </p>
        </div>
      </div>
    );
  }

  // ═══════════════════════════════════
  // PLACEMENT PHASE
  // ═══════════════════════════════════
  if (gameState.phase === "placement" && nextShip) {
    return (
      <div className="min-h-screen p-4 md:p-6">
        <div className="max-w-4xl mx-auto">
          {/* Header */}
          <div className="mb-5">
            <div className="flex items-center gap-2 mb-1">
              <div className="w-1.5 h-1.5 rounded-full bg-[var(--amber)] animate-pulse-glow" />
              <span
                className="text-[9px] uppercase tracking-[0.3em]"
                style={{ color: "var(--amber-dim)" }}
              >
                Fleet Deployment Phase
              </span>
            </div>
            <h1
              className="text-xl font-bold tracking-tight"
              style={{ color: "var(--amber)", fontFamily: "'Orbitron', sans-serif" }}
            >
              POSITION YOUR SHIPS
            </h1>
          </div>

          {/* Message */}
          <AnimatePresence>
            {message && (
              <motion.div
                initial={{ opacity: 0, x: -10 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0 }}
                className="text-[11px] mb-4 py-2 px-3 terminal-panel"
                style={{
                  color:
                    message.includes("Invalid") || message.includes("error")
                      ? "var(--hit-red)"
                      : "var(--phosphor-dim)",
                }}
              >
                &gt; {message}
              </motion.div>
            )}
          </AnimatePresence>

          {/* Layout: placer panel + board */}
          <div className="flex gap-6 justify-center items-start flex-wrap">
            <ShipPlacer
              shipName={nextShip}
              selectedOrientation={orientation}
              onOrientationChange={setOrientation}
              placedCount={placedCount}
              totalShips={10}
            />
            <PlacementBoard
              grid={myBoard.grid}
              shipName={nextShip}
              orientation={orientation}
              onPlace={handlePlace}
            />
          </div>
        </div>
      </div>
    );
  }

  // ═══════════════════════════════════
  // PLAYING PHASE
  // ═══════════════════════════════════
  if (gameState.phase === "playing") {
    const movesRemaining = gameState.movesRemainingA;
    const sonarRemaining = gameState.sonarRemainingA;
    const isMyTurn = gameState.currentTurn === player;

    return (
      <div className="min-h-screen p-3 md:p-4">
        <div className="max-w-5xl mx-auto">
          {/* Top status bar */}
          <div
            className="flex items-center justify-between mb-3 pb-2"
            style={{ borderBottom: "1px solid var(--crt-border)" }}
          >
            <div className="flex items-center gap-2">
              <div
                className="w-2 h-2 rounded-full"
                style={{
                  background: isMyTurn ? "var(--phosphor)" : "var(--hit-red)",
                  boxShadow: isMyTurn
                    ? "0 0 8px var(--phosphor)"
                    : "0 0 8px var(--hit-red)",
                }}
              />
              <span
                className={`text-[11px] uppercase tracking-[0.2em] font-bold ${
                  isMyTurn ? "glow-green" : "glow-red"
                }`}
                style={{
                  color: isMyTurn ? "var(--phosphor)" : "var(--hit-red)",
                }}
              >
                {isMyTurn ? "Your Turn" : "Enemy Turn"}
              </span>
            </div>

            {/* Resource counters */}
            <div className="flex gap-4 text-[9px]" style={{ color: "var(--text-dim)" }}>
              <span>
                MOV{" "}
                <span style={{ color: movesRemaining > 0 ? "var(--amber)" : "var(--text-ghost)" }}>
                  {movesRemaining}
                </span>
              </span>
              <span>
                SNR{" "}
                <span style={{ color: sonarRemaining > 0 ? "var(--phosphor-dim)" : "var(--text-ghost)" }}>
                  {sonarRemaining}
                </span>
              </span>
            </div>
          </div>

          {/* Message line */}
          <AnimatePresence mode="wait">
            {message && (
              <motion.div
                key={message}
                initial={{ opacity: 0, x: -8 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0 }}
                className="text-[11px] mb-3 py-1.5 px-3 terminal-panel"
                style={{
                  color:
                    message.includes("Hit") || message.includes("hit") || message.includes("Enemy hit")
                      ? "var(--hit-red)"
                      : message.includes("Miss") || message.includes("miss")
                      ? "var(--text-dim)"
                      : message.includes("Sonar")
                      ? "var(--phosphor)"
                      : "var(--amber-dim)",
                }}
              >
                &gt; {message}
              </motion.div>
            )}
          </AnimatePresence>

          {/* Action bar */}
          <div className="flex items-center gap-1.5 mb-3">
            <span className="text-[8px] mr-1" style={{ color: "var(--text-ghost)" }}>
              CMD:
            </span>
            <ActionButton
              label="FIRE"
              shortcut="F"
              active={action === "fire"}
              activeColor="var(--hit-red)"
              onClick={() => {
                setAction("fire");
                setMoveStep("selectShip");
              }}
            />
            {movesRemaining > 0 && (
              <ActionButton
                label={`MOVE ×${movesRemaining}`}
                shortcut="M"
                active={action === "move"}
                activeColor="var(--amber)"
                onClick={() => {
                  setAction("move");
                  setMoveStep("selectShip");
                  setMessage("Select one of your ships to relocate");
                }}
              />
            )}
            {sonarRemaining > 0 && (
              <ActionButton
                label={`SONAR ×${sonarRemaining}`}
                shortcut="S"
                active={action === "sonar"}
                activeColor="var(--phosphor)"
                onClick={() => {
                  setAction("sonar");
                  setMessage("Select a cell on enemy grid for sonar scan");
                }}
              />
            )}
          </div>

          {/* Move orientation selector */}
          {action === "move" && moveStep === "selectDest" && (
            <div className="flex items-center gap-1.5 mb-3">
              <span className="text-[8px] mr-1" style={{ color: "var(--text-ghost)" }}>
                ORI:
              </span>
              {["H", "V", "U", "R", "D", "L"].map((o) => (
                <button
                  key={o}
                  onClick={() => setMoveOrientation(o)}
                  className="px-2 py-1 text-[9px] font-bold tracking-wider transition-all duration-100"
                  style={{
                    background:
                      moveOrientation === o ? "var(--amber)" : "var(--crt-surface)",
                    color:
                      moveOrientation === o ? "var(--crt-black)" : "var(--text-dim)",
                    border: `1px solid ${
                      moveOrientation === o ? "var(--amber)" : "var(--crt-border)"
                    }`,
                  }}
                >
                  {o}
                </button>
              ))}
            </div>
          )}

          {/* Boards + Sonar Panel */}
          <div className="flex gap-4 justify-center items-start flex-wrap">
            <Board
              grid={myBoard.grid}
              title="Your Fleet"
              isEnemy={false}
              onClick={
                !isMyTurn
                  ? undefined
                  : action === "move" && moveStep === "selectShip"
                  ? handleMoveSelect
                  : action === "move" && moveStep === "selectDest"
                  ? handleMoveDest
                  : undefined
              }
              disabled={!isMyTurn}
            />
            <Board
              grid={enemyBoard?.grid || []}
              title="Enemy Waters"
              isEnemy={true}
              onClick={
                !isMyTurn
                  ? undefined
                  : action === "fire"
                  ? handleFire
                  : action === "sonar"
                  ? handleSonar
                  : undefined
              }
              highlightCells={sonarHighlight.size > 0 ? sonarHighlight : undefined}
              disabled={!isMyTurn}
            />

            {/* Sonar Result Panel */}
            <AnimatePresence>
              {sonarResultData && (
                <motion.div
                  initial={{ opacity: 0, x: 20 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: 20 }}
                  className="terminal-panel p-4 w-56 border-glow-green"
                >
                  <div className="flex items-center gap-2 mb-3 pb-2" style={{ borderBottom: "1px solid var(--crt-border)" }}>
                    <div className="w-1.5 h-1.5 rounded-full bg-[var(--phosphor)] animate-pulse-glow" />
                    <span
                      className="text-[9px] uppercase tracking-[0.25em] font-bold"
                      style={{ color: "var(--phosphor)" }}
                    >
                      Sonar Report
                    </span>
                  </div>

                  <p className="text-[10px] mb-3" style={{ color: "var(--text-dim)" }}>
                    Scan center: <span style={{ color: "var(--phosphor)" }}>{sonarResultData.coord}</span>
                  </p>

                  <div className="space-y-2 text-[11px]">
                    <div className="flex justify-between items-center">
                      <span style={{ color: "var(--sub-cyan)" }}>Submarines</span>
                      <span
                        className="font-bold text-sm"
                        style={{
                          fontFamily: "'Orbitron', sans-serif",
                          color: sonarResultData.submarines > 0 ? "var(--sub-cyan)" : "var(--text-ghost)",
                        }}
                      >
                        {sonarResultData.submarines}
                      </span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span style={{ color: "var(--des-green)" }}>Destroyers</span>
                      <span
                        className="font-bold text-sm"
                        style={{
                          fontFamily: "'Orbitron', sans-serif",
                          color: sonarResultData.destroyers > 0 ? "var(--des-green)" : "var(--text-ghost)",
                        }}
                      >
                        {sonarResultData.destroyers}
                      </span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span style={{ color: "var(--bat-magenta)" }}>Battleships</span>
                      <span
                        className="font-bold text-sm"
                        style={{
                          fontFamily: "'Orbitron', sans-serif",
                          color: sonarResultData.battleships > 0 ? "var(--bat-magenta)" : "var(--text-ghost)",
                        }}
                      >
                        {sonarResultData.battleships}
                      </span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span style={{ color: "var(--car-amber)" }}>Carriers</span>
                      <span
                        className="font-bold text-sm"
                        style={{
                          fontFamily: "'Orbitron', sans-serif",
                          color: sonarResultData.carriers > 0 ? "var(--car-amber)" : "var(--text-ghost)",
                        }}
                      >
                        {sonarResultData.carriers}
                      </span>
                    </div>
                  </div>

                  <p className="text-[8px] mt-3 pt-2" style={{ borderTop: "1px solid var(--crt-border)", color: "var(--text-ghost)" }}>
                    Squares occupied in scan area
                  </p>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* Battle log */}
          <div className="mt-4 max-w-md mx-auto">
            <GameLog messages={logMessages} />
          </div>
        </div>
      </div>
    );
  }

  // ═══════════════════════════════════
  // FINISHED PHASE
  // ═══════════════════════════════════
  const won = gameState.winner === player;

  return (
    <div className="min-h-screen flex items-center justify-center relative overflow-hidden">
      {/* Grid background */}
      <div
        className="absolute inset-0 pointer-events-none opacity-[0.02]"
        style={{
          backgroundImage:
            "linear-gradient(var(--phosphor-ghost) 1px, transparent 1px), linear-gradient(90deg, var(--phosphor-ghost) 1px, transparent 1px)",
          backgroundSize: "40px 40px",
        }}
      />

      <motion.div
        className="text-center z-10 px-6"
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.6 }}
      >
        {/* Status label */}
        <p
          className="text-[9px] uppercase tracking-[0.5em] mb-4"
          style={{ color: "var(--text-dim)" }}
        >
          Mission {won ? "Complete" : "Failed"}
        </p>

        {/* Result */}
        <h1
          className={`text-5xl md:text-7xl font-bold tracking-tight mb-4 ${
            won ? "glow-green" : "glow-red"
          }`}
          style={{
            fontFamily: "'Orbitron', sans-serif",
            color: won ? "var(--phosphor)" : "var(--hit-red)",
          }}
        >
          {won ? "VICTORY" : "DEFEATED"}
        </h1>

        <p
          className="text-[11px] mb-8"
          style={{ color: "var(--text-dim)" }}
        >
          {won
            ? "All enemy vessels have been eliminated."
            : "Your fleet has been destroyed."}
        </p>

        <motion.button
          onClick={() => router.push("/")}
          className="px-8 py-3 text-[11px] uppercase tracking-[0.2em] transition-all duration-200"
          style={{
            background: "var(--crt-surface)",
            border: `1px solid ${won ? "var(--phosphor-ghost)" : "var(--crt-border)"}`,
            color: won ? "var(--phosphor-dim)" : "var(--text-dim)",
          }}
          whileHover={{
            borderColor: won ? "var(--phosphor-faint)" : "var(--text-ghost)",
            boxShadow: won
              ? "0 0 15px rgba(0,255,65,0.1)"
              : "0 0 10px rgba(255,255,255,0.03)",
          }}
          whileTap={{ scale: 0.98 }}
        >
          New Campaign
        </motion.button>

        {/* Game log for review */}
        {logMessages.length > 0 && (
          <div className="mt-8 max-w-md mx-auto text-left">
            <GameLog messages={logMessages} />
          </div>
        )}
      </motion.div>
    </div>
  );
}

// ═══════════════════════════════════
// Sub-component: Action Button
// ═══════════════════════════════════
function ActionButton({
  label,
  shortcut,
  active,
  activeColor,
  onClick,
}: {
  label: string;
  shortcut: string;
  active: boolean;
  activeColor: string;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className="px-3 py-1.5 text-[10px] font-bold uppercase tracking-wider transition-all duration-100"
      style={{
        background: active ? activeColor : "var(--crt-surface)",
        color: active ? "var(--crt-black)" : "var(--text-dim)",
        border: `1px solid ${active ? activeColor : "var(--crt-border)"}`,
        boxShadow: active ? `0 0 10px ${activeColor}30` : "none",
      }}
    >
      <span style={{ opacity: active ? 0.6 : 0.3 }}>[{shortcut}]</span> {label}
    </button>
  );
}
