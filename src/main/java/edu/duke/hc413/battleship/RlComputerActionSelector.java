package edu.duke.hc413.battleship;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

@Component
public class RlComputerActionSelector implements ComputerActionSelector {
    private final PythonRlAgentClient client;
    private final boolean enabled;

    public RlComputerActionSelector(
            PythonRlAgentClient client,
            @Value("${battleship.rl.enabled:true}") boolean enabled
    ) {
        this.client = client;
        this.enabled = enabled;
    }

    @Override
    public ComputerAction selectAction(GameService.GameSession game, ComputerAiState state) throws Exception {
        if (!enabled) {
            throw new IllegalStateException("RL computer selector is disabled");
        }

        Board<Character> enemyBoard = game.boardA;
        PythonRlAgentClient.PredictionRequest request = new PythonRlAgentClient.PredictionRequest(
                enemyBoard.getWidth(),
                enemyBoard.getHeight(),
                collectShips(enemyBoard),
                collectEnemyHits(enemyBoard),
                collectEnemyMisses(enemyBoard),
                state.getSonarScanned(),
                state.getSonarDensity(),
                state.getSonarSub(),
                state.getSonarDes(),
                state.getSonarBat(),
                state.getSonarCar(),
                state.getSonarRemaining(),
                state.getTotalSonars(),
                true
        );

        PythonRlAgentClient.PredictionResponse response = client.predict(request);
        ComputerActionType actionType = parseActionType(response.actionType);
        return new ComputerAction(actionType, response.row, response.col);
    }

    private List<PythonRlAgentClient.ShipState> collectShips(Board<Character> board) {
        List<PythonRlAgentClient.ShipState> ships = new ArrayList<>();
        Set<Ship<Character>> seen = new HashSet<>();
        for (int r = 0; r < board.getHeight(); r++) {
            for (int c = 0; c < board.getWidth(); c++) {
                Ship<Character> ship = board.getShipAt(new Coordinate(r, c));
                if (ship == null || !seen.add(ship)) {
                    continue;
                }
                List<PythonRlAgentClient.Cell> coordinates = new ArrayList<>();
                List<PythonRlAgentClient.Cell> hitCoordinates = new ArrayList<>();
                for (Coordinate coordinate : ship.getCoordinates()) {
                    PythonRlAgentClient.Cell cell = new PythonRlAgentClient.Cell(
                            coordinate.getRow(),
                            coordinate.getColumn()
                    );
                    coordinates.add(cell);
                    if (ship.wasHitAt(coordinate)) {
                        hitCoordinates.add(cell);
                    }
                }
                ships.add(new PythonRlAgentClient.ShipState(ship.getName(), coordinates, hitCoordinates));
            }
        }
        return ships;
    }

    private List<PythonRlAgentClient.Cell> collectEnemyHits(Board<Character> board) {
        List<PythonRlAgentClient.Cell> hits = new ArrayList<>();
        for (int r = 0; r < board.getHeight(); r++) {
            for (int c = 0; c < board.getWidth(); c++) {
                Character cell = board.whatIsAtForEnemy(new Coordinate(r, c));
                if (cell != null && cell != 'X') {
                    hits.add(new PythonRlAgentClient.Cell(r, c));
                }
            }
        }
        return hits;
    }

    private List<PythonRlAgentClient.Cell> collectEnemyMisses(Board<Character> board) {
        List<PythonRlAgentClient.Cell> misses = new ArrayList<>();
        for (int r = 0; r < board.getHeight(); r++) {
            for (int c = 0; c < board.getWidth(); c++) {
                Character cell = board.whatIsAtForEnemy(new Coordinate(r, c));
                if (cell != null && cell == 'X') {
                    misses.add(new PythonRlAgentClient.Cell(r, c));
                }
            }
        }
        return misses;
    }

    private ComputerActionType parseActionType(String actionType) {
        if (actionType == null) {
            throw new IllegalArgumentException("RL predictor returned null action type");
        }
        String normalized = actionType.toLowerCase();
        if (normalized.equals("fire")) {
            return ComputerActionType.FIRE;
        }
        if (normalized.equals("sonar")) {
            return ComputerActionType.SONAR;
        }
        throw new IllegalArgumentException("Unknown RL action type: " + actionType);
    }
}
