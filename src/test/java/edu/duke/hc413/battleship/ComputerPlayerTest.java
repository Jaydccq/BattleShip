package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.util.HashMap;
import java.util.HashSet;

import static org.junit.jupiter.api.Assertions.*;
/**
 *
 * @author HongxiChen
 * @version 1.0 2/11/26
 */
public class ComputerPlayerTest {


    @Test
    void test_play_one_turn_hit() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b= new BattleShipBoard<>(1, 1, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(1, 1, 'X');
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 1, 1, 's', '*')));

        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());
        BoardTextView enemyView = new BoardTextView(enemyBoard);
        player.playOneTurn(enemyBoard, enemyView, "A");

        String output = bytes.toString();
        assertTrue(output.contains("Player B hit your submarine at A0!\n"));
        assertFalse(output.contains("Player B's turn:\n"));
        assertFalse(output.contains("where do you want to fire at"));
    }

    @Test
    void test_play_one_turn_miss() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b= new BattleShipBoard<>(2, 2, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');

        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());
        BoardTextView enemyView = new BoardTextView(enemyBoard);
        player.playOneTurn(enemyBoard, enemyView, "A");
        String output = bytes.toString();
        assertTrue(output.contains("Player B missed at "));
        player.playOneTurn(enemyBoard, enemyView, "A");
        output = bytes.toString();
        assertEquals(2, output.split("Player B missed at ", -1).length - 1);
    }

    @Test
    void test_play_one_turn_all_fired() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b= new BattleShipBoard<>(1, 1, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(1, 1, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());
        BoardTextView enemyView = new BoardTextView(enemyBoard);

        player.playOneTurn(enemyBoard, enemyView, "A");
        String First = bytes.toString();
        player.playOneTurn(enemyBoard, enemyView, "A");

        assertEquals(First, bytes.toString());
    }

    @Test
    void test_play_one_turn_uses_predictable_cycle() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b = new BattleShipBoard<>(2, 2, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());
        BoardTextView enemyView = new BoardTextView(enemyBoard);

        player.playOneTurn(enemyBoard, enemyView, "A");
        player.playOneTurn(enemyBoard, enemyView, "A");
        player.playOneTurn(enemyBoard, enemyView, "A");
        player.playOneTurn(enemyBoard, enemyView, "A");

        String output = bytes.toString();
        assertTrue(output.contains("Player B missed at A0!\n"));
        assertTrue(output.contains("Player B missed at A1!\n"));
        assertTrue(output.contains("Player B missed at B0!\n"));
        assertTrue(output.contains("Player B missed at B1!\n"));
        assertTrue(output.indexOf("Player B missed at A0!\n") < output.indexOf("Player B missed at A1!\n"));
        assertTrue(output.indexOf("Player B missed at A1!\n") < output.indexOf("Player B missed at B0!\n"));
        assertTrue(output.indexOf("Player B missed at B0!\n") < output.indexOf("Player B missed at B1!\n"));

        String allFiredOutput = bytes.toString();
        player.playOneTurn(enemyBoard, enemyView, "A");
        assertEquals(allFiredOutput, bytes.toString());
    }


    @Test
    void test_do_placement_phase_count_ships() throws IOException {
        Board<Character> b= new BattleShipBoard<>(10, 10, 'X');
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(bytes, true), new V2ShipFactory());

        player.doPlacementPhase();

        HashSet<Ship<Character>> ships = new HashSet<>();
        for (int r = 0; r < b.getHeight(); r++) {
            for (int c = 0; c < b.getWidth(); c++) {
                Ship<Character> s = b.getShipAt(new Coordinate(r, c));
                if (s != null) {
                    ships.add(s);
                }
            }
        }

        assertEquals(10, ships.size());
        HashMap<String, Integer> byName = new HashMap<>();
        for (Ship<Character> ship : ships) {
            byName.merge(ship.getName(), 1, Integer::sum);
        }
        HashMap<String, Integer> expected = new HashMap<>();
        expected.put("Submarine", 2);
        expected.put("Destroyer", 3);
        expected.put("Battleship", 3);
        expected.put("Carrier", 2);
        assertEquals(expected, byName);
    }

    @Test
    void test_do_placement_phase_throws() {
        Board<Character> b= new BattleShipBoard<>(10, 10, 'X');
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(bytes, true), new V1ShipFactory());

        assertThrows(IllegalStateException.class, player::doPlacementPhase);
    }


    @Test
    void test_getters_and_announce() {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b= new BattleShipBoard<>(2, 2, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());

        assertEquals("B", player.getName());
        assertSame(b, player.getBoard());
        assertNotNull(player.getView());

        player.announceWin();
        assertTrue(bytes.toString().contains("Player B wins!\n"));
    }
}
