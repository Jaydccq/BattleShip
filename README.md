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

## Common Commands

```bash
# Run tests
./gradlew test

# Run the game 
./gradlew run

# Generate Clover coverage report
./gradlew cloverGenerateReport
```

## Project Structure

```text
src/main/java/edu/duke/hc413/battleship/   # Core game logic
src/test/java/edu/duke/hc413/battleship/   # Unit tests
src/test/resources/                         # Test input/output samples
```

## Main Entry

- `edu.duke.hc413.battleship.App`
