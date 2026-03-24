package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;

import java.util.HashSet;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

public class GameControllerTest {

    @Test
    void test_create_game_vs_computer_places_all_ai_ships() {
        GameService gameService = new GameService();
        ComputerOpponentService computerOpponentService = new ComputerOpponentService(
                (session, state) -> new ComputerAction(ComputerActionType.FIRE, 0, 0),
                new FirstAvailableFireActionSelector()
        );
        GameController controller = new GameController(gameService, computerOpponentService);

        Map<String, Object> result = controller.createGame(Map.of("vsComputer", true));

        long gameId = ((Number) result.get("gameId")).longValue();
        GameService.GameSession game = gameService.getGame(gameId);
        assertNotNull(game);
        assertEquals("placement", game.phase);
        assertEquals(10, game.placedShipsB);
        assertEquals(10, countDistinctShips(game.boardB));
    }

    private int countDistinctShips(Board<Character> board) {
        Set<Ship<Character>> ships = new HashSet<>();
        for (int r = 0; r < board.getHeight(); r++) {
            for (int c = 0; c < board.getWidth(); c++) {
                Ship<Character> ship = board.getShipAt(new Coordinate(r, c));
                if (ship != null) {
                    ships.add(ship);
                }
            }
        }
        return ships.size();
    }
}
