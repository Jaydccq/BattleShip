package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PrintStream;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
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

        String allFiredOutput = bytes.toString();
        player.playOneTurn(enemyBoard, enemyView, "A");
        assertEquals(allFiredOutput, bytes.toString());
    }

    @Test
    void test_play_one_turn_uses_sonar() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());
        BoardTextView enemyView = new BoardTextView(enemyBoard);

        player.getRemainingShipSizes().clear();
        player.getRemainingShipSizes().add(2);
        player.getRemainingShipSizes().add(3);
        player.getRemainingShipSizes().add(4);
        player.getRemainingShipSizes().add(4);
        for (int i = 0; i < 8; i++) {
            player.debugProcessFire(new Coordinate(0, 0), null, enemyBoard);
        }

        int sonarBefore = player.getSonarRemainingForTest();
        player.playOneTurn(enemyBoard, enemyView, "A");

        assertTrue(bytes.toString().contains("Player B used a special action"));
        assertEquals(sonarBefore - 1, player.getSonarRemainingForTest());
        assertTrue(player.getFiredShots().isEmpty());
    }

    @Test
    void test_play_one_turn_sonar_center_null() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());
        BoardTextView enemyView = new BoardTextView(enemyBoard);

        player.getRemainingShipSizes().clear();
        player.getRemainingShipSizes().add(2);
        player.getRemainingShipSizes().add(3);
        player.getRemainingShipSizes().add(4);
        player.getRemainingShipSizes().add(4);
        for (int i = 0; i < 8; i++) {
            player.debugProcessFire(new Coordinate(0, 0), null, enemyBoard);
        }
        for (int r = 0; r < enemyBoard.getHeight(); r++) {
            for (int c = 0; c < enemyBoard.getWidth(); c++) {
                player.getFiredShots().add(new Coordinate(r, c));
            }
        }

        int sonarBefore = player.getSonarRemainingForTest();
        player.playOneTurn(enemyBoard, enemyView, "A");

        assertEquals(sonarBefore, player.getSonarRemainingForTest());
        assertFalse(bytes.toString().contains("used sonar at"));
    }

    @Test
    void test_play_one_turn_target_mode_uses_target_shot() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());
        BoardTextView enemyView = new BoardTextView(enemyBoard);

        Ship<Character> trackingShip = new RectangleShip<Character>("Destroyer", new Coordinate(1, 1), 1, 2, 'd', '*');
        player.debugProcessFire(new Coordinate(1, 1), trackingShip, enemyBoard);

        player.playOneTurn(enemyBoard, enemyView, "A");

        assertTrue(player.getFiredShots().contains(new Coordinate(0, 1)));
        assertTrue(bytes.toString().contains("Player B missed at A1!"));
    }

    @Test
    void test_play_one_turn_returns_after_move_action() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b = new BattleShipBoard<>(5, 5, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(5, 5, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());
        BoardTextView enemyView = new BoardTextView(enemyBoard);

        Ship<Character> submarine = new RectangleShip<>("Submarine", new Coordinate(0, 0), 2, 1, 's', '*');
        assertNull(b.tryAddShip(submarine));
        submarine.recordHitAt(new Coordinate(0, 0));

        int before = player.getSonarRemainingForTest();
        player.playOneTurn(enemyBoard, enemyView, "A");

        assertTrue(bytes.toString().contains("Player B used a special action.\n"));
        assertTrue(player.getFiredShots().isEmpty());
        assertEquals(before, player.getSonarRemainingForTest());
        assertNull(enemyBoard.whatIsAtForEnemy(new Coordinate(0, 0)));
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
    void test_do_placement_phase_is_stable_over_multiple_runs() throws IOException {
        for (int i = 0; i < 20; i++) {
            Board<Character> board = new BattleShipBoard<>(10, 20, 'X');
            ComputerPlayer player = new ComputerPlayer(
                    "C",
                    board,
                    new PrintStream(new ByteArrayOutputStream(), true),
                    new V2ShipFactory()
            );

            player.doPlacementPhase();

            HashSet<Ship<Character>> ships = new HashSet<>();
            for (int r = 0; r < board.getHeight(); r++) {
                for (int c = 0; c < board.getWidth(); c++) {
                    Ship<Character> ship = board.getShipAt(new Coordinate(r, c));
                    if (ship != null) {
                        ships.add(ship);
                    }
                }
            }

            assertEquals(10, ships.size());
        }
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
        Board<Character> b = new BattleShipBoard<>(2, 2, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        assertEquals(true, player.isInBounds(new Coordinate(0, 0), enemyBoard));
        assertEquals(true, player.isInBounds(new Coordinate(1, 1), enemyBoard));
        assertEquals(false, player.isInBounds(new Coordinate(-1, 0), enemyBoard));
        assertEquals(false, player.isInBounds(new Coordinate(3, 0), enemyBoard));
    }

    @Test
    void test_count_hits() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Ship<Character> ship = new RectangleShip<>("Submarine", new Coordinate(0, 0), 3, 1, 'd', '*');
        ship.recordHitAt(new Coordinate(0, 0));
        ship.recordHitAt(new Coordinate(0, 2));

        assertEquals(2, player.debugCountHits(ship));
    }

    @Test
    void test_count_size() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Ship<Character> ship = new RectangleShip<>("Submarine", new Coordinate(0, 0), 3, 1, 'd', '*');
        assertEquals(3, player.debugCountSize(ship));
    }

    @Test
    void test_get_ships_on_board() {
        Board<Character> b = new BattleShipBoard<>(5, 5, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Ship<Character> destroyer = new RectangleShip<>("Destroyer", new Coordinate(0, 0), 3, 1, 'd', '*');
        Ship<Character> submarine = new RectangleShip<>("Submarine", new Coordinate(1, 1), 1, 2, 's', '*');
        assertNull(b.tryAddShip(destroyer));
        assertNull(b.tryAddShip(submarine));

        ArrayList<Ship<Character>> ships = player.debugGetShipsOnBoard();
        assertEquals(2, ships.size());
        assertEquals(true, ships.contains(destroyer));
        assertEquals(true, ships.contains(submarine));
    }

    @Test
    void test_get_enemy_hit_coords() {
        Board<Character> b = new BattleShipBoard<>(5, 5, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Ship<Character> destroyer = new RectangleShip<>("Destroyer", new Coordinate(0, 0), 3, 1, 'd', '*');
        Ship<Character> submarine = new RectangleShip<>("Submarine", new Coordinate(3, 3), 1, 2, 's', '*');
        assertNull(b.tryAddShip(destroyer));
        assertNull(b.tryAddShip(submarine));

        destroyer.recordHitAt(new Coordinate(0, 1));
        submarine.recordHitAt(new Coordinate(3, 3));

        HashSet<Coordinate> hits = player.debugGetEnemyHitCoords();
        assertEquals(2, hits.size());
        assertEquals(true, hits.contains(new Coordinate(0, 1)));
        assertEquals(true, hits.contains(new Coordinate(3, 3)));
        assertEquals(false, hits.contains(new Coordinate(0, 0)));
    }

    @Test
    void test_pick_move_ship() {
        Board<Character> b = new BattleShipBoard<>(5, 5, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Ship<Character> destroyer = new RectangleShip<>("Destroyer", new Coordinate(0, 0), 3, 1, 'd', '*');
        Ship<Character> submarine = new RectangleShip<>("Submarine", new Coordinate(3, 3), 1, 2, 's', '*');
        Ship<Character> healthySubmarine = new RectangleShip<>("Submarine", new Coordinate(4, 0), 2, 1, 's', '*');
        assertNull(b.tryAddShip(submarine));
        assertNull(b.tryAddShip(destroyer));
        assertNull(b.tryAddShip(healthySubmarine));

        submarine.recordHitAt(new Coordinate(3, 3));
        destroyer.recordHitAt(new Coordinate(0, 0));
        destroyer.recordHitAt(new Coordinate(0, 1));
        assertEquals(submarine, player.debugPickMoveShip());
    }

    @Test
    void test_pick_move_ship_skips_sunk_ship() {
        Board<Character> b = new BattleShipBoard<>(5, 5, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Ship<Character> sunkSubmarine = new RectangleShip<>("Submarine", new Coordinate(0, 0), 2, 1, 's', '*');
        Ship<Character> destroyer = new RectangleShip<>("Destroyer", new Coordinate(2, 0), 3, 1, 'd', '*');
        assertNull(b.tryAddShip(sunkSubmarine));
        assertNull(b.tryAddShip(destroyer));

        sunkSubmarine.recordHitAt(new Coordinate(0, 0));
        sunkSubmarine.recordHitAt(new Coordinate(0, 1));
        destroyer.recordHitAt(new Coordinate(2, 0));
        destroyer.recordHitAt(new Coordinate(2, 1));

        assertEquals(destroyer, player.debugPickMoveShip());
    }

    @Test
    void test_pick_move_ship_keeps_same_hp_smaller_ship() {
        Board<Character> b = new BattleShipBoard<>(5, 5, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Ship<Character> submarine = new RectangleShip<>("Submarine", new Coordinate(0, 0), 2, 1, 's', '*');
        Ship<Character> destroyer = new RectangleShip<>("Destroyer", new Coordinate(2, 0), 3, 1, 'd', '*');
        assertNull(b.tryAddShip(submarine));
        assertNull(b.tryAddShip(destroyer));

        submarine.recordHitAt(new Coordinate(0, 0));
        destroyer.recordHitAt(new Coordinate(2, 0));
        destroyer.recordHitAt(new Coordinate(2, 1));

        assertEquals(submarine, player.debugPickMoveShip());
    }

    @Test
    void test_move_score() {
        Board<Character> b = new BattleShipBoard<>(5, 5, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Ship<Character> candidate = new RectangleShip<>("Destroyer", new Coordinate(3, 3), 3, 1, 'd', '*');
        HashSet<Coordinate> enemyHits = new HashSet<>();
        enemyHits.add(new Coordinate(3, 2));
        enemyHits.add(new Coordinate(0, 0));

        assertEquals(2, player.debugMoveScore(candidate, enemyHits));
    }

    @Test
    void test_try_move_action_success() {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b = new BattleShipBoard<>(5, 5, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());

        Ship<Character> submarine = new RectangleShip<>("Submarine", new Coordinate(0, 0), 2, 1, 's', '*');
        assertNull(b.tryAddShip(submarine));
        submarine.recordHitAt(new Coordinate(0, 0));

        assertEquals(true, player.debugTryMoveAction());
        assertEquals(2, player.getMovesRemainingForTest());
        assertTrue(bytes.toString().contains("Player B used a special action.\n"));

        ArrayList<Ship<Character>> ships = player.debugGetShipsOnBoard();
        assertEquals(1, ships.size());
        assertEquals("Submarine", ships.get(0).getName());
        assertEquals(1, player.debugCountHits(ships.get(0)));
        assertEquals(2, player.debugCountSize(ships.get(0)));
    }

    @Test
    void test_try_move_action_no_candidate() {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b = new BattleShipBoard<>(5, 5, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());

        Ship<Character> submarine = new RectangleShip<>("Submarine", new Coordinate(0, 0), 2, 1, 's', '*');
        assertNull(b.tryAddShip(submarine));

        assertEquals(false, player.debugTryMoveAction());
        assertEquals(3, player.getMovesRemainingForTest());
        assertEquals(1, player.debugGetShipsOnBoard().size());
        assertEquals("", bytes.toString());
    }

    @Test
    void test_try_move_action_create_fn_null() {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b = new BattleShipBoard<>(5, 5, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());

        Ship<Character> UnknownShip = new RectangleShip<>("UnknownShip", new Coordinate(0, 0), 2, 1, 's', '*');
        assertNull(b.tryAddShip(UnknownShip));
        UnknownShip.recordHitAt(new Coordinate(0, 0));

        assertEquals(false, player.debugTryMoveAction());
        assertEquals(3, player.getMovesRemainingForTest());
        assertEquals(1, player.debugGetShipsOnBoard().size());
        assertEquals("", bytes.toString());
    }

    @Test
    void test_try_move_action_no_valid() {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b = new BattleShipBoard<>(5, 5, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(bytes, true), new V1ShipFactory());

        Ship<Character> battleship = new RectangleShip<>("Battleship", new Coordinate(0, 0), 2, 1, 'b', '*');
        assertNull(b.tryAddShip(battleship));
        battleship.recordHitAt(new Coordinate(0, 0));

        assertFalse(player.debugTryMoveAction());
        assertEquals(3, player.getMovesRemainingForTest());
        assertEquals(1, player.debugGetShipsOnBoard().size());
        assertSame(battleship, b.getShipAt(new Coordinate(0, 0)));
        assertEquals("", bytes.toString());
    }



    @Test
    void test_can_place_line_respects_known_blocks() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        HashSet<Coordinate> confirmedSunk = player.getSunkCoords();
        HashSet<Coordinate> sonarCleared = player.getSonarZeroZones();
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
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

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
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        ArrayList<Integer> shipSizes = player.getRemainingShipSizes();
        shipSizes.clear();
        shipSizes.add(2);

        Coordinate shot = player.debugPickSearchModeShot(enemyBoard);
        assertEquals(new Coordinate(1, 1), shot);
    }

    @Test
    void test_pick_search_mode_shot_falls_back_stride_cells() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        ArrayList<Integer> shipSizes = player.getRemainingShipSizes();
        shipSizes.clear();
        shipSizes.add(2);

        HashSet<Coordinate> firedShots = player.getFiredShots();
        firedShots.add(new Coordinate(0, 0));
        firedShots.add(new Coordinate(0, 2));
        firedShots.add(new Coordinate(1, 1));
        firedShots.add(new Coordinate(2, 0));
        firedShots.add(new Coordinate(2, 2));

        Coordinate shot = player.debugPickSearchModeShot(enemyBoard);
        assertEquals(new Coordinate(0, 1), shot);
    }

    @Test
    void test_pick_search_mode_shot_no_cells_left() {
        Board<Character> b = new BattleShipBoard<>(2, 2, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        HashSet<Coordinate> firedShots = player.getFiredShots();
        firedShots.add(new Coordinate(0, 0));
        firedShots.add(new Coordinate(0, 1));
        firedShots.add(new Coordinate(1, 0));
        firedShots.add(new Coordinate(1, 1));

        assertNull(player.debugPickSearchModeShot(enemyBoard));
    }

    @Test
    void test_pick_search_mode_shot_with_empty() {
        Board<Character> b = new BattleShipBoard<>(2, 2, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());
        player.getRemainingShipSizes().clear();
        Coordinate shot = player.debugPickSearchModeShot(enemyBoard);
        assertEquals(new Coordinate(0, 0), shot);
    }

    @Test
    void test_enqueue_valid_invalid() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());
        ArrayDeque<Coordinate> queue = player.getTargetQueueForTest();

        player.debugEnqueueValid(new Coordinate(1, 1), enemyBoard, false);
        player.debugEnqueueValid(new Coordinate(0, 1), enemyBoard, true);
        player.debugEnqueueValid(new Coordinate(1, 1), enemyBoard, true);
        player.debugEnqueueValid(new Coordinate(-1, 0), enemyBoard, false);

        player.getFiredShots().add(new Coordinate(2, 2));
        player.debugEnqueueValid(new Coordinate(2, 2), enemyBoard, false);

        assertEquals(2, queue.size());
        assertEquals(new Coordinate(0, 1), queue.pollFirst());
        assertEquals(new Coordinate(1, 1), queue.pollFirst());
    }

    @Test
    void test_add_adjacent_targets() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());
        ArrayDeque<Coordinate> queue = player.getTargetQueueForTest();

        player.getFiredShots().add(new Coordinate(1, 2));
        player.debugAddAdjacentTargets(new Coordinate(1, 1), enemyBoard);

        assertEquals(3, queue.size());
        assertEquals(new Coordinate(0, 1), queue.pollFirst());
        assertEquals(new Coordinate(2, 1), queue.pollFirst());
    }

    @Test
    void test_collinear_targets_row_hits() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());
        ArrayDeque<Coordinate> queue = player.getTargetQueueForTest();

        ArrayList<Coordinate> rowHits = new ArrayList<>();
        rowHits.add(new Coordinate(1, 0));
        rowHits.add(new Coordinate(1, 1));
        player.debugCollinearTargets(rowHits, enemyBoard);
        assertEquals(new Coordinate(1, 2), queue.pollFirst());
        assertTrue(queue.isEmpty());
    }

    @Test
    void test_collinear_targets_col_hits() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());
        ArrayDeque<Coordinate> queue = player.getTargetQueueForTest();

        ArrayList<Coordinate> colHits = new ArrayList<>();
        colHits.add(new Coordinate(0, 1));
        colHits.add(new Coordinate(1, 1));
        player.debugCollinearTargets(colHits, enemyBoard);
        assertEquals(new Coordinate(2, 1), queue.pollFirst());
        assertTrue(queue.isEmpty());
    }

    @Test
    void test_collinear_targets_non_hits() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());
        ArrayDeque<Coordinate> queue = player.getTargetQueueForTest();

        ArrayList<Coordinate> nonCollinearHits = new ArrayList<>();
        nonCollinearHits.add(new Coordinate(1, 1));
        nonCollinearHits.add(new Coordinate(2, 2));
        player.debugCollinearTargets(nonCollinearHits, enemyBoard);

        assertEquals(4, queue.size());
        assertEquals(new Coordinate(0, 1), queue.pollFirst());
        assertEquals(new Coordinate(2, 1), queue.pollFirst());
        assertEquals(new Coordinate(1, 0), queue.pollFirst());
        assertEquals(new Coordinate(1, 2), queue.pollFirst());
    }



    @Test
    void test_regenerate_target_queue_hit() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());
        ArrayDeque<Coordinate> queue = player.getTargetQueueForTest();
        HashMap<Ship<Character>, ArrayList<Coordinate>> activeHits = player.getActiveHitsForTest();

        Ship<Character> ship = new RectangleShip<>("S1", new Coordinate(0, 0), 1, 1, 's', '*');
        ArrayList<Coordinate> hits = new ArrayList<>();
        hits.add(new Coordinate(0, 1));
        hits.add(new Coordinate(1, 1));
        activeHits.put(ship, hits);

        player.debugRegenerateTargetQueue(enemyBoard);

        assertEquals(1, queue.size());
        assertEquals(new Coordinate(2, 1), queue.pollFirst());
    }

    @Test
    void test_regenerate_target_queue_empty_hits() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());
        ArrayDeque<Coordinate> queue = player.getTargetQueueForTest();
        HashMap<Ship<Character>, ArrayList<Coordinate>> activeHits = player.getActiveHitsForTest();

        queue.addLast(new Coordinate(2, 2));
        Ship<Character> ship = new RectangleShip<>("S1", new Coordinate(0, 0), 1, 1, 's', '*');
        activeHits.put(ship, new ArrayList<>());

        player.debugRegenerateTargetQueue(enemyBoard);

        assertTrue(queue.isEmpty());
    }

    @Test
    void test_pick_target_mode_shot_existing_queue() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());
        ArrayDeque<Coordinate> queue = player.getTargetQueueForTest();

        queue.addLast(new Coordinate(0, 0));
        queue.addLast(new Coordinate(0, 1));
        player.getFiredShots().add(new Coordinate(0, 0));
        assertEquals(new Coordinate(0, 1), player.debugPickTargetModeShot(enemyBoard));
    }

    @Test
    void test_pick_target_mode_shot_regenerated_queue() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("B", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());
        HashMap<Ship<Character>, ArrayList<Coordinate>> activeHits = player.getActiveHitsForTest();

        Ship<Character> s1 = new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 1, 1, 's', '*');
        ArrayList<Coordinate> hits = new ArrayList<>();
        hits.add(new Coordinate(1, 1));
        activeHits.put(s1, hits);

        player.getFiredShots().add(new Coordinate(0, 1));
        player.getFiredShots().add(new Coordinate(2, 1));
        player.getFiredShots().add(new Coordinate(1, 0));
        assertEquals(new Coordinate(1, 2), player.debugPickTargetModeShot(enemyBoard));
    }

    @Test
    void test_pick_target_mode_queue_empty() {
        Board<Character> myBoard2 = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard2 = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer fallbackPlayer = new ComputerPlayer("C", myBoard2, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());
        HashMap<Ship<Character>, ArrayList<Coordinate>> activeHits = fallbackPlayer.getActiveHitsForTest();

        Ship<Character> s1 = new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 1, 1, 's', '*');
        activeHits.put(s1, new ArrayList<>());

        fallbackPlayer.getFiredShots().add(new Coordinate(0, 0));
        fallbackPlayer.getFiredShots().add(new Coordinate(0, 1));
        fallbackPlayer.getFiredShots().add(new Coordinate(1, 0));

        assertEquals(new Coordinate(1, 1), fallbackPlayer.debugPickTargetModeShot(enemyBoard2));
        assertEquals(AIMode.SEARCH, fallbackPlayer.getCurrentModeForTest());
    }

    @Test
    void test_pick_target_mode_active_hits_empty_map() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        player.getFiredShots().add(new Coordinate(0, 0));
        player.getFiredShots().add(new Coordinate(0, 1));
        player.getFiredShots().add(new Coordinate(1, 0));
        assertEquals(new Coordinate(1, 1), player.debugPickTargetModeShot(enemyBoard));
    }

    @Test
    void test_check_if_adjacent_explored() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        ArrayList<Coordinate> hits = new ArrayList<>();
        hits.add(new Coordinate(1, 1));
        assertFalse(player.debugCheckIfAdjacentExplored(hits, enemyBoard));

        player.getFiredShots().add(new Coordinate(0, 1));
        player.getFiredShots().add(new Coordinate(2, 1));
        player.getFiredShots().add(new Coordinate(1, 0));
        player.getFiredShots().add(new Coordinate(1, 2));
        assertTrue(player.debugCheckIfAdjacentExplored(hits, enemyBoard));
    }



    @Test
    void test_handle_ship_sunk_null_hits() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Ship<Character> ship = new RectangleShip<Character>("Submarine", new Coordinate(1, 1), 1, 1, 's', '*');
        assertFalse(player.getActiveHitsForTest().containsKey(ship));
        assertTrue(player.getSunkCoords().isEmpty());

        player.debugHandleShipSunk(ship, enemyBoard);

        assertTrue(player.getSunkCoords().isEmpty());
        assertEquals(AIMode.SEARCH, player.getCurrentModeForTest());
    }

    @Test
    void test_handle_ship_sunk_active_hits() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Ship<Character> sunkShip = new RectangleShip<Character>("Submarine", new Coordinate(1, 1), 1, 1, 's', '*');
        ArrayList<Coordinate> sunkHits = new ArrayList<>();
        sunkHits.add(new Coordinate(1, 1));
        player.getActiveHitsForTest().put(sunkShip, sunkHits);

        Ship<Character> remainingShip = new RectangleShip<Character>("Destroyer", new Coordinate(0, 0), 1, 1, 'd', '*');
        ArrayList<Coordinate> remainingHits = new ArrayList<>();
        remainingHits.add(new Coordinate(0, 0));
        player.getActiveHitsForTest().put(remainingShip, remainingHits);
        player.getTargetQueueForTest().addLast(new Coordinate(2, 2));

        player.debugHandleShipSunk(sunkShip, enemyBoard);

        assertFalse(player.getActiveHitsForTest().containsKey(sunkShip));
        assertTrue(player.getActiveHitsForTest().containsKey(remainingShip));
        assertEquals(AIMode.TARGET, player.getCurrentModeForTest());
        assertFalse(player.getTargetQueueForTest().isEmpty());
    }



    @Test
    void test_process_fire_hit_sunk() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Coordinate target = new Coordinate(1, 1);
        Ship<Character> ship = new RectangleShip<Character>("Submarine", new Coordinate(1, 1), 1, 1, 's', '*');
        ship.recordHitAt(target);

        player.debugProcessFire(target, ship, enemyBoard);

        assertFalse(player.getActiveHitsForTest().containsKey(ship));
        assertTrue(player.getSunkCoords().contains(target));
        assertEquals(AIMode.SEARCH, player.getCurrentModeForTest());
    }

    @Test
    void test_process_fire_explored_active_hits() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Coordinate hit = new Coordinate(1, 1);
        Ship<Character> ship = new RectangleShip<Character>("Submarine", new Coordinate(1, 1), 1, 1, 's', '*');
        player.debugProcessFire(hit, ship, enemyBoard);
        assertEquals(AIMode.TARGET, player.getCurrentModeForTest());

        player.getFiredShots().add(new Coordinate(0, 1));
        player.getFiredShots().add(new Coordinate(2, 1));
        player.getFiredShots().add(new Coordinate(1, 0));
        player.getFiredShots().add(new Coordinate(1, 2));

        player.debugProcessFire(new Coordinate(0, 0), null, enemyBoard);

        assertTrue(player.getActiveHitsForTest().isEmpty());
        assertTrue(player.getTargetQueueForTest().isEmpty());
        assertEquals(AIMode.SEARCH, player.getCurrentModeForTest());
    }

    @Test
    void test_process_fire_miss_in_target_mode() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Coordinate hit = new Coordinate(1, 1);
        Ship<Character> ship = new RectangleShip<Character>("Submarine", new Coordinate(1, 1), 1, 1, 's', '*');
        player.debugProcessFire(hit, ship, enemyBoard);
        assertEquals(AIMode.TARGET, player.getCurrentModeForTest());

        player.getFiredShots().add(new Coordinate(0, 1));
        player.getFiredShots().add(new Coordinate(2, 1));
        player.getFiredShots().add(new Coordinate(1, 0));

        player.debugProcessFire(new Coordinate(0, 0), null, enemyBoard);

        assertFalse(player.getActiveHitsForTest().isEmpty());
        assertFalse(player.getTargetQueueForTest().isEmpty());
        assertEquals(AIMode.TARGET, player.getCurrentModeForTest());
    }

    @Test
    void test_process_fire_hit_target() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Coordinate target = new Coordinate(1, 1);
        Ship<Character> ship = new RectangleShip<Character>("Submarine", new Coordinate(1, 1), 1, 1, 's', '*');
        ArrayList<Coordinate> hits = new ArrayList<>();
        hits.add(target);
        player.getActiveHitsForTest().put(ship, hits);

        player.debugProcessFire(target, ship, enemyBoard);

        assertEquals(1, player.getActiveHitsForTest().get(ship).size());
        assertEquals(target, player.getActiveHitsForTest().get(ship).get(0));
        assertEquals(AIMode.TARGET, player.getCurrentModeForTest());
    }

    @Test
    void test_process_fire_miss_in_search() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Ship<Character> ship = new RectangleShip<Character>("Submarine", new Coordinate(1, 1), 1, 1, 's', '*');
        ArrayList<Coordinate> hits = new ArrayList<>();
        hits.add(new Coordinate(1, 1));
        player.getActiveHitsForTest().put(ship, hits);
        player.getTargetQueueForTest().addLast(new Coordinate(0, 0));
        assertEquals(AIMode.SEARCH, player.getCurrentModeForTest());

        player.debugProcessFire(new Coordinate(2, 2), null, enemyBoard);

        assertTrue(player.getActiveHitsForTest().containsKey(ship));
        assertEquals(1, player.getTargetQueueForTest().size());
        assertEquals(AIMode.SEARCH, player.getCurrentModeForTest());
    }


    @Test
    void test_should_use_sonar_true_when_ready() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        player.getRemainingShipSizes().clear();
        player.getRemainingShipSizes().add(2);
        player.getRemainingShipSizes().add(3);
        player.getRemainingShipSizes().add(4);
        player.getRemainingShipSizes().add(4);
        for (int i = 0; i < 8; i++) {
            player.debugProcessFire(new Coordinate(0, 0), null, enemyBoard);
        }

        assertTrue(player.debugShouldUseSonar(enemyBoard));
    }

    @Test
    void test_choose_sonar_center_null_board() {
        Board<Character> b = new BattleShipBoard<>(1, 1, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(1, 1, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        assertNull(player.debugChooseSonarCenter(enemyBoard));
    }

    @Test
    void test_choose_sonar_center_returns_bounds() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Coordinate center = player.debugChooseSonarCenter(enemyBoard);

        assertNotNull(center);
        assertTrue(center.getRow() >= 0 && center.getRow() < enemyBoard.getHeight());
        assertTrue(center.getColumn() >= 0 && center.getColumn() < enemyBoard.getWidth());
    }

    @Test
    void test_choose_sonar_center_all_fired() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        for (int r = 0; r < enemyBoard.getHeight(); r++) {
            for (int c = 0; c < enemyBoard.getWidth(); c++) {
                player.getFiredShots().add(new Coordinate(r, c));
            }
        }

        assertNull(player.debugChooseSonarCenter(enemyBoard));
    }


    @Test
    void test_process_sonar_zero_zone_skips() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(new ByteArrayOutputStream(), true), new V1ShipFactory());

        Coordinate fired = new Coordinate(1, 1);
        player.getFiredShots().add(fired);
        player.debugProcessSonar(new Coordinate(1, 1), enemyBoard);

        assertFalse(player.getSonarZeroZones().contains(fired));
        assertTrue(player.getSonarZeroZones().contains(new Coordinate(0, 1)));
    }

    @Test
    void test_process_sonar_with_ship_counts() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(bytes, true), new V1ShipFactory());
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(1, 1), 1, 1, 's', '*')));

        player.debugProcessSonar(new Coordinate(1, 1), enemyBoard);

        String out = bytes.toString();
        assertTrue(out.contains("Player C used a special action"));
        assertFalse(out.contains("Submarines occupy 1 squares"));
        assertTrue(player.getSonarZeroZones().isEmpty());
    }

    @Test
    void test_process_sonar_reports() {
        Board<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(3, 3, 'X');
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        ComputerPlayer player = new ComputerPlayer("C", b, new PrintStream(bytes, true), new V1ShipFactory());

        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Destroyer", new Coordinate(0, 0), 1, 1, 'd', '*')));
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Battleship", new Coordinate(0, 1), 1, 1, 'b', '*')));
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Carrier", new Coordinate(0, 2), 1, 1, 'c', '*')));

        player.debugProcessSonar(new Coordinate(1, 1), enemyBoard);

        String out = bytes.toString();
        assertTrue(out.contains("Player C used a special action"));
    }

}
