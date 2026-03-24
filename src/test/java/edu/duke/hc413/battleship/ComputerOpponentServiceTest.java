package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

public class ComputerOpponentServiceTest {

    @Test
    void test_take_turn_fire_hit() {
        GameService.GameSession game = new GameService.GameSession(1L);
        game.phase = "playing";
        game.currentTurn = "B";
        game.isComputerB = true;
        game.computerStateB = new ComputerAiState(game.boardA.getHeight(), game.boardA.getWidth());

        Ship<Character> submarine = new RectangleShip<>("Submarine", new Coordinate(0, 0), 2, 1, 's', '*');
        assertNull(game.boardA.tryAddShip(submarine));

        ComputerOpponentService service = new ComputerOpponentService(
                (session, state) -> new ComputerAction(ComputerActionType.FIRE, 0, 0),
                new FirstAvailableFireActionSelector()
        );

        Map<String, Object> result = service.takeTurn(game);

        assertEquals("fire", result.get("actionType"));
        assertEquals("A0", result.get("coordinate"));
        assertEquals(Boolean.TRUE, result.get("hit"));
        assertEquals("Submarine", result.get("shipName"));
        assertEquals(Boolean.FALSE, result.get("sunk"));
        assertEquals("A", game.currentTurn);
    }

    @Test
    void test_take_turn_sonar_updates_ai_state() {
        GameService.GameSession game = new GameService.GameSession(2L);
        game.phase = "playing";
        game.currentTurn = "B";
        game.isComputerB = true;
        game.computerStateB = new ComputerAiState(game.boardA.getHeight(), game.boardA.getWidth());

        Ship<Character> submarine = new RectangleShip<>("Submarine", new Coordinate(0, 0), 2, 1, 's', '*');
        assertNull(game.boardA.tryAddShip(submarine));

        ComputerOpponentService service = new ComputerOpponentService(
                (session, state) -> new ComputerAction(ComputerActionType.SONAR, 0, 0),
                new FirstAvailableFireActionSelector()
        );

        Map<String, Object> result = service.takeTurn(game);

        assertEquals("sonar", result.get("actionType"));
        assertEquals("A0", result.get("coordinate"));
        assertEquals(2, result.get("submarines"));
        assertEquals(0, result.get("destroyers"));
        assertEquals(2, game.computerStateB.getSonarRemaining());
        assertEquals(1, game.computerStateB.getTotalSonars());
        assertEquals(1.0f, game.computerStateB.getSonarScanned()[0][0]);
        assertTrue(game.computerStateB.getSonarDensity()[0][0] > 0.0f);
        assertEquals("A", game.currentTurn);
    }

    @Test
    void test_take_turn_invalid_rl_action_falls_back_to_first_available_fire() {
        GameService.GameSession game = new GameService.GameSession(3L);
        game.phase = "playing";
        game.currentTurn = "B";
        game.isComputerB = true;
        game.computerStateB = new ComputerAiState(game.boardA.getHeight(), game.boardA.getWidth());

        Ship<Character> submarine = new RectangleShip<>("Submarine", new Coordinate(1, 0), 2, 1, 's', '*');
        assertNull(game.boardA.tryAddShip(submarine));
        game.boardA.fireAt(new Coordinate(0, 0));

        ComputerOpponentService service = new ComputerOpponentService(
                (session, state) -> new ComputerAction(ComputerActionType.FIRE, 0, 0),
                new FirstAvailableFireActionSelector()
        );

        Map<String, Object> result = service.takeTurn(game);

        assertEquals("fire", result.get("actionType"));
        assertEquals("A1", result.get("coordinate"));
        assertEquals(Boolean.FALSE, result.get("hit"));
        assertEquals("A", game.currentTurn);
    }

    @Test
    void test_take_turn_primary_selector_exception_falls_back_to_first_available_fire() {
        GameService.GameSession game = new GameService.GameSession(4L);
        game.phase = "playing";
        game.currentTurn = "B";
        game.isComputerB = true;
        game.computerStateB = new ComputerAiState(game.boardA.getHeight(), game.boardA.getWidth());

        Ship<Character> submarine = new RectangleShip<>("Submarine", new Coordinate(1, 0), 2, 1, 's', '*');
        assertNull(game.boardA.tryAddShip(submarine));

        ComputerOpponentService service = new ComputerOpponentService(
                (session, state) -> {
                    throw new IOException("predictor warming up");
                },
                new FirstAvailableFireActionSelector()
        );

        Map<String, Object> result = service.takeTurn(game);

        assertEquals("fire", result.get("actionType"));
        assertEquals("A0", result.get("coordinate"));
        assertEquals(Boolean.FALSE, result.get("hit"));
        assertEquals("A", game.currentTurn);
    }
}
