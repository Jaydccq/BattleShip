package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;

import static org.junit.jupiter.api.Assertions.*;
/**
 *
 * @author HongxiChen
 * @version 1.0 2/11/26
 */
public class ComputerPlayerTest {
    private static class FailOnThirdAddBoard implements Board<Character> {
        private final int width;
        private final int height;
        private int tryAddShipCalls;

        FailOnThirdAddBoard(int width, int height) {
            this.width = width;
            this.height = height;
            this.tryAddShipCalls = 0;
        }

        @Override
        public int getWidth() {
            return width;
        }

        @Override
        public int getHeight() {
            return height;
        }

        @Override
        public String tryAddShip(Ship<Character> toAdd) {
            tryAddShipCalls++;
            if (tryAddShipCalls == 3) {
                return "forced final placement failure";
            }
            return null;
        }

        @Override
        public Character whatIsAtForSelf(Coordinate where) {
            return null;
        }

        @Override
        public Character whatIsAtForEnemy(Coordinate where) {
            return null;
        }

        @Override
        public Ship<Character> fireAt(Coordinate c) {
            return null;
        }

        @Override
        public boolean playerAllShipsSunk() {
            return false;
        }

        @Override
        public Ship<Character> getShipAt(Coordinate where) {
            return null;
        }

        @Override
        public boolean removeShip(Ship<Character> toRemove) {
            return true;
        }
    }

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
    void test_do_placement_phase_throws_when_fails() {
        Board<Character> b = new FailOnThirdAddBoard(1, 1);
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(bytes, true), new V1ShipFactory());

        IllegalStateException ex = assertThrows(IllegalStateException.class, player::doPlacementPhase);
        assertTrue(ex.getMessage().contains("Could not place Submarine for computer player C: forced final placement failure"));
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


    @Test
    void test_get_ship_size_mapping() {
        Board<Character> b = new BattleShipBoard<>(2, 2, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        assertEquals(2, player.getShipSize("Submarine"));
        assertEquals(3, player.getShipSize("Destroyer"));
        assertEquals(4, player.getShipSize("Battleship"));
        assertEquals(7, player.getShipSize("Carrier"));
        assertEquals(0, player.getShipSize("Unknown"));
    }

    @Test
    void test_is_in_bounds() {
        Board<Character> myBoard = new BattleShipBoard<>(2, 2, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        ComputerPlayer player = new ComputerPlayer("B", myBoard, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        assertEquals(true, player.isInBounds(new Coordinate(0, 0), enemyBoard));
        assertEquals(true, player.isInBounds(new Coordinate(1, 1), enemyBoard));
        assertEquals(false, player.isInBounds(new Coordinate(-1, 0), enemyBoard));
        assertEquals(false, player.isInBounds(new Coordinate(3, 0), enemyBoard));
    }

    @Test
    void test_can_place_line_respects_known_blocks() {
        Board<Character> myBoard = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", myBoard, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        HashSet<Coordinate> confirmedSunk = player.getConfirmedSunkCoords();
        HashSet<Coordinate> sonarCleared = player.getSonarClearedZones();
        confirmedSunk.add(new Coordinate(1, 1));
        sonarCleared.add(new Coordinate(2, 2));
        enemyBoard.fireAt(new Coordinate(0, 0));

        assertEquals(false, player.canPlaceLine(0, 2, 0, 1, 2, enemyBoard));
        assertEquals(false, player.canPlaceLine(1, 0, 0, 1, 2, enemyBoard));
        assertEquals(false, player.canPlaceLine(2, 1, 0, 1, 2, enemyBoard));
        assertEquals(false, player.canPlaceLine(0, 0, 0, 1, 2, enemyBoard));
    }

    @Test
    void test_compute_probability_map() {
        Board<Character> myBoard = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", myBoard, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        ArrayList<Integer> shipSizes = player.getRemainingShipSizes();
        shipSizes.clear();
        shipSizes.add(2);

        HashSet<Coordinate> firedShots = player.getFiredShots();
        firedShots.add(new Coordinate(0, 1));

        int[][] probMap = player.computeProbabilityMap(enemyBoard);
        assertEquals(0, probMap[0][1]);
    }

    @Test
    void test_pick_search_mode_shot() {
        Board<Character> myBoard = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", myBoard, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        ArrayList<Integer> shipSizes = player.getRemainingShipSizes();
        shipSizes.clear();
        shipSizes.add(2);

        Coordinate shot = player.pickSearchModeShot(enemyBoard);
        assertEquals(new Coordinate(1, 1), shot);
    }

    @Test
    void test_pick_search_mode_shot_falls_back_stride_cells() {
        Board<Character> myBoard = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", myBoard, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        ArrayList<Integer> shipSizes = player.getRemainingShipSizes();
        shipSizes.clear();
        shipSizes.add(2);

        HashSet<Coordinate> firedShots = player.getFiredShots();
        firedShots.add(new Coordinate(0, 0));
        firedShots.add(new Coordinate(0, 2));
        firedShots.add(new Coordinate(1, 1));
        firedShots.add(new Coordinate(2, 0));
        firedShots.add(new Coordinate(2, 2));

        Coordinate shot = player.pickSearchModeShot(enemyBoard);
        assertEquals(new Coordinate(0, 1), shot);
    }

    @Test
    void test_pick_search_mode_shot_no_cells_left() {
        Board<Character> myBoard = new BattleShipBoard<>(2, 2, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        ComputerPlayer player = new ComputerPlayer("B", myBoard, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        HashSet<Coordinate> firedShots = player.getFiredShots();
        firedShots.add(new Coordinate(0, 0));
        firedShots.add(new Coordinate(0, 1));
        firedShots.add(new Coordinate(1, 0));
        firedShots.add(new Coordinate(1, 1));

        assertNull(player.pickSearchModeShot(enemyBoard));
    }

    @Test
    void test_pick_search_mode_shot_with_empty() {
        Board<Character> myBoard = new BattleShipBoard<>(2, 2, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        ComputerPlayer player = new ComputerPlayer("B", myBoard, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());
        player.getRemainingShipSizes().clear();
        Coordinate shot = player.pickSearchModeShot(enemyBoard);
        assertEquals(new Coordinate(0, 0), shot);
    }


}
