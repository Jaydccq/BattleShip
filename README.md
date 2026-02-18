# ece651-sp25-hc413-battleship

Battleship project built with Java and Gradle, including player interaction, computer player logic, ship placement and rotation, rule validation, and unit tests.

## Requirements

- Java 21 (Gradle)

## Common Commands

```bash
# Run tests
./gradlew test

# Run the game 
./gradlew run

# Generate Clover coverage report
./gradlew cloverGenerateReport
```

## ComputerPlayer AI Strategy

The AI strategy currently implemented in `ComputerPlayer.java` is:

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