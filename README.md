# Battleship

Battleship project built with Java and Gradle, including player interaction, computer player logic, ship placement and rotation, rule validation, and unit tests.

## Game Rules

### Overview

Two players each place ships on a 10x20 grid (columns A-J, rows 0-19). Players take turns choosing actions until one player sinks all of the opponent's ships.

### Ships

Each player places the following 10 ships:

| Ship | Count | Shape | Size | Orientation |
|------|-------|-------|------|-------------|
| Submarine | 2 | Rectangle (1x2) | 2 cells | H (horizontal) / V (vertical) |
| Destroyer | 3 | Rectangle (1x3) | 3 cells | H / V |
| Battleship | 3 | T-shaped | 4 cells | U / R / D / L |
| Carrier | 2 | Z-shaped | 7 cells | U / R / D / L |

- Submarines and Destroyers are placed with **H** or **V** orientation.
- Battleships (T-shaped) and Carriers (Z-shaped) are placed with **U** (up), **R** (right), **D** (down), or **L** (left) orientation.
- Ships cannot overlap or extend beyond the board.

### Turn Actions

On each turn, a player chooses one of the following:

- **F (Fire)** - Fire at a coordinate on the opponent's board. A hit is marked with `*`, a miss with `X`.
- **M (Move)** - Move one of your ships to a new position (3 uses per game). The ship's hit/miss state is preserved after moving.
- **S (Sonar Scan)** - Scan a diamond-shaped area (Manhattan distance 3) centered on a coordinate of the opponent's board (3 uses per game). Reports how many squares are occupied by each ship type in that area.

### Winning

The first player to sink all 10 of the opponent's ships wins.

### Game Modes

The game supports Human vs Human, Human vs Computer, and Computer vs Computer.

## Requirements

- Java 21 (Gradle)
- Python 3 with the RL dependencies in `rl/requirements.txt` for the web computer opponent

## Common Commands

```bash
# Run tests
./gradlew test

# Run the game 
./gradlew run

# Generate Clover coverage report
./gradlew cloverGenerateReport

# Install RL dependencies used by the web computer opponent
cd rl/
pip install -r requirements.txt
```

## Web Computer Opponent

The Spring/Next.js web game now uses a PPO-backed computer turn service instead of the old row-by-row firing logic.

- Java entrypoint: `GameController` -> `ComputerOpponentService`
- Primary selector: `RlComputerActionSelector`
- Bridge: long-lived Python subprocess at `rl/serving/predict_action.py`
- Default model: `Hanks1234/battleship-ppo-phase3`
- Fallback: if the Python RL path is unavailable or returns an invalid action, the backend falls back to the first available fire action so the game remains playable

### RL Config

The Spring backend reads these properties from `src/main/resources/application.properties`:

- `battleship.rl.enabled`
- `battleship.rl.python-command`
- `battleship.rl.repo-id`
- `battleship.rl.filename`
- `battleship.rl.model-path`
- `battleship.rl.script-path`

## Autoresearch-Style RL Experiments

The repository now includes an `autoresearch`-inspired loop for Battleship PPO training:

- fixed wall-clock budgets via `rl/training/train.py --max_wall_time_seconds`
- machine-readable run summaries via `--summary_path`
- an experiment runner at `rl/research/run_experiment.py`
- a reusable agent/human workflow in `rl/research_program.md`

For this Windows workstation, prefer the local setup and runner documented in
`rl/WINDOWS_AUTORESEARCH.md` instead of the legacy `AutoDL` shell scripts.

Example baseline run:

```bash
cd rl
python research/run_experiment.py --tag baseline -- --n_envs 8 --total_timesteps 500000
```

Outputs are written under `rl/research/`:

- `results.tsv` for the experiment ledger
- `runs/<experiment-id>/train.log` for raw training output
- `runs/<experiment-id>/summary.json` for parsed metrics
- `best_run.json` for the current best experiment

## Legacy Heuristic AI

The heuristic strategy in `ComputerPlayer.java` is still kept in the repository for the CLI game and compatibility tests:

1. `Move` special action
- Tries this only in `SEARCH` mode and only when `movesRemaining > 0`.
- Only considers own ships that are not sunk and have exactly 1 HP left, preferring smaller ships.
- Temporarily removes the ship, enumerates all legal placements/orientations, and computes `moveScore`:
- For each square of the candidate ship, +1 if its Manhattan distance from every known enemy-hit square is greater than 1.
- Chooses the highest-scoring placement.

1. `Sonar` special action (if no move is used)
- Trigger conditions: `sonarRemaining > 0`, current mode is `SEARCH`, `consecutiveMisses >= 8`, and `remainingShipSizes.size() <= 4`.
- Uses the probability map to choose a center whose Manhattan-radius-3 diamond has the highest probability sum over unfired squares.
- If sonar detects 0 total enemy ship squares, all unfired squares in that diamond are added to `sonarZeroZones`, which are avoided by later probability calculations.

1. Normal firing
- `SEARCH` mode:
    - Builds a probability map from `remainingShipSizes`: for each remaining ship length, it enumerates all legal horizontal and vertical placements and accumulates scores.
    - Legal placements avoid out-of-bounds cells, `sunkCoords`, `sonarZeroZones`, and enemy cells already confirmed.
    - Applies parity filtering first: only cells where `(r + c) % minRemainingShipSize == 0`.
- `TARGET` mode:
    - Tracks `activeHits` (hit but not sunk ships) and a `targetQueue`.
    - For a single hit, enqueue 4-neighbors; for multiple collinear hits, prioritize extension at both ends.
    - If `targetQueue` is empty but `activeHits` exists, regenerate it
    - If no active track remains, switch back to `SEARCH`.

## Project Structure

```text
src/main/java/edu/duke/hc413/battleship/   # Core game logic
src/test/java/edu/duke/hc413/battleship/   # Unit tests
src/test/resources/                         # Test input/output samples
```

## Main Entry

- `edu.duke.hc413.battleship.App`
