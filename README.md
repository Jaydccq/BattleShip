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

## Project Structure

```text
src/main/java/edu/duke/hc413/battleship/   # Core game logic
src/test/java/edu/duke/hc413/battleship/   # Unit tests
src/test/resources/                         # Test input/output samples
```

## Main Entry

- `edu.duke.hc413.battleship.App`
