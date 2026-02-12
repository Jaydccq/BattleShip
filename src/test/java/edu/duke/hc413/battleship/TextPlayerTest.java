package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/8/26
 */

import org.junit.jupiter.api.Test;
import java.io.*;
import static org.junit.jupiter.api.Assertions.*;

public class TextPlayerTest {

    private TextPlayer createTextPlayer(String name, int w, int h, String inputData, OutputStream out) {
        BufferedReader input = new BufferedReader(new StringReader(inputData));
        PrintStream output = new PrintStream(out, true);
        Board<Character> b = new BattleShipBoard<>(w, h, 'X');
        V1ShipFactory shipFactory = new V1ShipFactory();
        return new TextPlayer(name, b, input, output, shipFactory);
    }

    private int countOccurrences(String text, String target) {
        return text.split(java.util.regex.Pattern.quote(target), -1).length - 1;
    }

    @Test
    void test_read_placement() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 10, 20, "B2V\nC8H\na4v\n", bytes);

        String prompt = "Please enter a location for a ship:";
        Placement[] expected = new Placement[]{
                new Placement(new Coordinate(1, 2), 'V'),
                new Placement(new Coordinate(2, 8), 'H'),
                new Placement(new Coordinate(0, 4), 'V')
        };

        for (Placement exp : expected) {
            Placement actual = player.readPlacement(prompt);
            assertEquals(exp, actual);
            assertEquals(prompt + "\n", bytes.toString());
            bytes.reset();
        }
    }


    @Test
    void test_do_one_placement() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 3, "A0V\n", bytes);

        player.doOnePlacement("Destroyer", p -> new V1ShipFactory().makeDestroyer(p));
        String expected = "Player A where do you want to place a Destroyer?\n" +
                "Current ocean:\n" +
                "  0|1\n" +
                "A d|  A\n" +
                "B d|  B\n" +
                "C d|  C\n" +
                "  0|1\n";
        assertEquals(expected, bytes.toString());
    }

    @Test
    void test_do_one_placement_eof() {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "", bytes);
        assertThrows(EOFException.class,
                () -> player.doOnePlacement("Submarine", p -> new V1ShipFactory().makeSubmarine(p)));
        String output = bytes.toString();
        String prompt = "Player A where do you want to place a Submarine?\n";
        assertTrue(output.contains(prompt));
        assertEquals(1, output.split("Player A where do you want to place a Submarine\\?\\n", -1).length - 1);
    }

    @Test
    void test_read_placement_eof() {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "", bytes);
        String prompt = "Please enter a location for a ship:";

        assertThrows(EOFException.class, () -> player.readPlacement(prompt));
        assertEquals(prompt + "\n", bytes.toString());
    }


    @Test
    void test_do_one_placement_invalid_orientation() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "A0Q\nA0V\n", bytes);
        player.doOnePlacement("Submarine", p -> new V1ShipFactory().makeSubmarine(p));

        String output = bytes.toString();
        assertTrue(output.contains("That placement is invalid: it does not have the correct format.\n"));
        assertEquals(2, output.split("Player A where do you want to place a Submarine\\?\\n", -1).length - 1);
        assertTrue(output.contains("Current ocean:\n"));
        assertTrue(output.contains("A s|  A\n"));
        assertTrue(output.contains("B s|  B\n"));
    }

    @Test
    void test_do_one_placement_invalid_format() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "AAV\nA0V\n", bytes);
        player.doOnePlacement("Submarine", p -> new V1ShipFactory().makeSubmarine(p));

        String output = bytes.toString();
        assertTrue(output.contains("That placement is invalid: it does not have the correct format.\n"));
        assertEquals(2, output.split("Player A where do you want to place a Submarine\\?\\n", -1).length - 1);
        assertTrue(output.contains("Current ocean:\n"));
        assertTrue(output.contains("A s|  A\n"));
        assertTrue(output.contains("B s|  B\n"));
    }

    @Test
    void test_do_one_placement_try_add_ship() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "B0V\nA0V\n", bytes);
        player.doOnePlacement("Submarine", p -> new V1ShipFactory().makeSubmarine(p));

        String expected = "Player A where do you want to place a Submarine?\n" +
                "That placement is invalid: the ship goes off the bottom of the board.\n" +
                "Player A where do you want to place a Submarine?\n" +
                "Current ocean:\n" +
                "  0|1\n" +
                "A s|  A\n" +
                "B s|  B\n" +
                "  0|1\n";
        assertEquals(expected, bytes.toString());
    }


    @Test
    void test_read_coordinate() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "AA\nA1\n", bytes);
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');

        Coordinate c = player.readCoordinate("Where do you want to fire?", enemyBoard);
        assertEquals(new Coordinate(0, 1), c);

        String output = bytes.toString();
        assertEquals(2, output.split("Where do you want to fire\\?\\n", -1).length - 1);
        assertEquals(1, output.split("That coordinate is invalid: please try again\\.\\n", -1).length - 1);
    }

    @Test
    void test_read_coordinate_out_of_bounds() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "C0\nA2\nB1\n", bytes);
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');

        Coordinate c = player.readCoordinate("Where do you want to fire?", enemyBoard);
        assertEquals(new Coordinate(1, 1), c);

        String output = bytes.toString();
        assertEquals(3, output.split("Where do you want to fire\\?\\n", -1).length - 1);
        assertEquals(2, output.split("That coordinate is invalid: please try again\\.\\n", -1).length - 1);
    }

    @Test
    void test_read_coordinate_eof() {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "", bytes);
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        assertThrows(EOFException.class, () -> player.readCoordinate("Where do you want to fire?", enemyBoard));
    }

    @Test
    void test_read_coordinate_once_eof() {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "", bytes);
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        assertThrows(EOFException.class, () -> player.readCoordinateOnce("Where do you want to fire?", enemyBoard));
        assertEquals("Where do you want to fire?\n", bytes.toString());
    }


    @Test
    void test_play_one_turn_hit() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "F\nA0\n", bytes);
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 1, 1, 's', '*')));
        BoardTextView enemyView = new BoardTextView(enemyBoard);

        player.playOneTurn(enemyBoard, enemyView, "B");

        String output = bytes.toString();
        assertTrue(output.contains("Player A's turn:\n"));
        assertTrue(output.contains("Player B's ocean"));
        assertTrue(output.contains("You hit a submarine!\n"));
        assertTrue(enemyBoard.playerAllShipsSunk());
    }

    @Test
    void test_play_one_turn_miss() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "F\nA1\n", bytes);
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 1, 1, 's', '*')));
        BoardTextView enemyView = new BoardTextView(enemyBoard);

        player.playOneTurn(enemyBoard, enemyView, "B");

        String output = bytes.toString();
        assertTrue(output.contains("You missed!\n"));
        assertEquals('X', enemyBoard.whatIsAtForEnemy(new Coordinate(0, 1)));
        assertFalse(enemyBoard.playerAllShipsSunk());
    }

    @Test
    void test_do_placement_phase() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        String input = "A0V\nA1V\nA2V\nA3V\nA4V\nA5V\nA6V\nA7V\nA8V\nA9V\n";
        TextPlayer player = createTextPlayer("A", 10, 20, input, bytes);

        player.doPlacementPhase();

        String output = bytes.toString();
        assertTrue(output.contains("Player A: you are going to place the following ships.\n"));
        assertTrue(output.contains("For each ship, type the coordinate of the upper-left corner,followed by its orientation.\n"));
        assertTrue(output.contains("Submarines and Destroyers use H (horizontal) or V (vertical).\n"));
        assertTrue(output.contains("Battleships and Carriers use U, R, D, or L.\n"));
        assertTrue(output.contains("2 \"Submarines\" ships that are 1x2\n"));
        assertTrue(output.contains("3 \"Destroyers\" that are 1x3\n"));
        assertTrue(output.contains("3 \"Battleships\" that are T-shaped\n"));
        assertTrue(output.contains("2 \"Carriers\" that are Z-shaped\n"));

        assertEquals(2, countOccurrences(output, "Player A where do you want to place a Submarine?\n"));
        assertEquals(3, countOccurrences(output, "Player A where do you want to place a Destroyer?\n"));
        assertEquals(3, countOccurrences(output, "Player A where do you want to place a Battleship?\n"));
        assertEquals(2, countOccurrences(output, "Player A where do you want to place a Carrier?\n"));
        assertEquals(10, countOccurrences(output, "Current ocean:\n"));
    }

    @Test
    void test_do_move_action_success() throws Exception {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b = new BattleShipBoard<>(6, 6, 'X');
        BufferedReader input = new BufferedReader(new StringReader("A0\nC1H\n"));
        PrintStream output = new PrintStream(bytes, true);
        TextPlayer player = new TextPlayer("A", b, input, output, new V1ShipFactory());
        Ship<Character> destroyer = new V1ShipFactory().makeDestroyer(new Placement("A0H"));
        assertNull(b.tryAddShip(destroyer));
        b.fireAt(new Coordinate(0, 1));
        player.doMoveAction();
        Ship<Character> moved = b.getShipAt(new Coordinate(2, 1));
        assertNotNull(moved);
        assertEquals("Destroyer", moved.getName());
        assertNull(b.getShipAt(new Coordinate(0, 0)));
        assertFalse(moved.wasHitAt(new Coordinate(2, 1)));
        assertTrue(moved.wasHitAt(new Coordinate(2, 2)));
        assertFalse(moved.wasHitAt(new Coordinate(2, 3)));
        assertTrue(bytes.toString().contains("You moved your destroyer.\n"));
    }

    @Test
    void test_do_move_action_invalid_no_ship() throws Exception {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 6, 6, "A0\n", bytes);
        player.doMoveAction();
        String output = bytes.toString();
        assertTrue(output.contains("Player A choose one of your ship coordinates to move:\n"));
        assertTrue(output.contains("That move is invalid: there is no ship at that coordinate.\n"));
    }

    @Test
    void test_do_move_action_invalid_format() throws Exception {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b = new BattleShipBoard<>(6, 6, 'X');
        BufferedReader input = new BufferedReader(new StringReader("A0\nD1Z\n"));
        PrintStream output = new PrintStream(bytes, true);
        TextPlayer player = new TextPlayer("A", b, input, output, new V1ShipFactory());
        assertNull(b.tryAddShip(new V1ShipFactory().makeDestroyer(new Placement("A0H"))));
        player.doMoveAction();
        assertNotNull(b.getShipAt(new Coordinate(0, 0)));
        assertTrue(bytes.toString().contains("That move is invalid: it does not have the correct format.\n"));
    }


    @Test
    void test_do_move_action_add_ship_fails() throws Exception {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> b = new BattleShipBoard<>(6, 6, 'X');
        BufferedReader input = new BufferedReader(new StringReader("A0\nC0H\n"));
        PrintStream output = new PrintStream(bytes, true);
        TextPlayer player = new TextPlayer("A", b, input, output, new V1ShipFactory());
        Ship<Character> oldShip = new V1ShipFactory().makeDestroyer(new Placement("A0H"));
        assertNull(b.tryAddShip(oldShip));
        assertNull(b.tryAddShip(new V1ShipFactory().makeSubmarine(new Placement("C0H"))));
        oldShip.recordHitAt(new Coordinate(0, 2));
        player.doMoveAction();
        assertEquals(oldShip, b.getShipAt(new Coordinate(0, 1)));
        assertTrue(oldShip.wasHitAt(new Coordinate(0, 2)));
        assertTrue(bytes.toString().contains("That placement is invalid: the ship overlaps another ship.\n"));
    }

    @Test
    void test_play_one_turn_sonar_scan() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 6, 6, "S\nD3\n", bytes);
        Board<Character> enemyBoard = new BattleShipBoard<>(6, 6, 'X');
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(0, 1), 1, 1, 's', '*')));
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(5, 3), 1, 1, 's', '*')));
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Destroyer", new Coordinate(2, 4), 1, 1, 'd', '*')));
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Battleship", new Coordinate(1, 3), 1, 1, 'b', '*')));
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Battleship", new Coordinate(3, 5), 1, 1, 'b', '*')));
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Carrier", new Coordinate(3, 3), 1, 1, 'c', '*')));
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Carrier", new Coordinate(0, 0), 1, 1, 'c', '*')));

        BoardTextView enemyView = new BoardTextView(enemyBoard);

        player.playOneTurn(enemyBoard, enemyView, "B");

        String output = bytes.toString();
        assertTrue(output.contains("Submarines occupy 1 squares\n"));
        assertTrue(output.contains("Destroyers occupy 1 squares\n"));
        assertTrue(output.contains("Battleships occupy 2 squares\n"));
        assertTrue(output.contains("Carriers occupy 1 squares\n"));
    }

    @Test
    void test_play_one_turn_sonar_remaining_decrements() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 6, 6, "S\nD3\nF\nA0\n", bytes);
        Board<Character> enemyBoard = new BattleShipBoard<>(6, 6, 'X');
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 1, 1, 's', '*')));
        BoardTextView enemyView = new BoardTextView(enemyBoard);

        player.playOneTurn(enemyBoard, enemyView, "B");
        player.playOneTurn(enemyBoard, enemyView, "B");

        String output = bytes.toString();
        assertTrue(output.contains(" S Sonar scan (3 remaining)\n"));
        assertTrue(output.contains(" S Sonar scan (2 remaining)\n"));
        assertTrue(output.contains("You hit a submarine!\n"));
    }

    @Test
    void test_play_one_turn_move_success() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> myBoard = new BattleShipBoard<>(6, 6, 'X');
        BufferedReader input = new BufferedReader(new StringReader("M\nA0\nC1H\n"));
        TextPlayer player = new TextPlayer("A", myBoard, input, new PrintStream(bytes, true), new V1ShipFactory());
        assertNull(myBoard.tryAddShip(new V1ShipFactory().makeDestroyer(new Placement("A0H"))));

        Board<Character> enemyBoard = new BattleShipBoard<>(6, 6, 'X');
        BoardTextView enemyView = new BoardTextView(enemyBoard);
        player.playOneTurn(enemyBoard, enemyView, "B");

        assertNotNull(myBoard.getShipAt(new Coordinate(2, 1)));
        assertNull(myBoard.getShipAt(new Coordinate(0, 0)));
        assertTrue(bytes.toString().contains("You moved your destroyer.\n"));
    }

    @Test
    void test_read_action_choice_empty_then_move() throws Exception {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "\nM\n", bytes);
        player.readActionChoice();
        String output = bytes.toString();
        assertTrue(output.contains("That action is invalid: please try again.\n"));
        assertTrue(output.contains(" M Move a ship to another square (3 remaining)\n"));
        assertTrue(output.contains(" S Sonar scan (3 remaining)\n"));
    }

    @Test
    void test_play_one_turn_move_invalid_then_sonar() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "M\nA0\nS\nA0\n", bytes);
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Destroyer", new Coordinate(0, 0), 1, 1, 'd', '*')));
        BoardTextView enemyView = new BoardTextView(enemyBoard);
        player.playOneTurn(enemyBoard, enemyView, "B");
        String output = bytes.toString();
        assertTrue(output.contains("That move is invalid: there is no ship at that coordinate.\n"));
        assertTrue(output.contains("Destroyers occupy 1 squares\n"));
    }
    @Test
    void test_read_action_choice_eof() {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 2, 2, "", bytes);
        assertThrows(EOFException.class, player::readActionChoice);
        String output = bytes.toString();
    }

    @Test
    void test_read_action_choice_no_special_actions_when_both_remaining_zero() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        Board<Character> myBoard = new BattleShipBoard<>(2, 2, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(2, 2, 'X');
        String input =  "A0\nA1V\n" +
                        "A1\nA0V\n" +
                        "A0\nA1V\n" +
                        "S\nA0\n" +
                        "S\nA0\n" +
                        "S\nA0\n" +
                        "M\nS\nF\n";
        BufferedReader inputReader = new BufferedReader(new StringReader(input));
        TextPlayer player = new TextPlayer("A", myBoard, inputReader, new PrintStream(bytes, true), new V1ShipFactory());
        assertNull(myBoard.tryAddShip(new V1ShipFactory().makeSubmarine(new Placement("A0V"))));
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Destroyer", new Coordinate(0, 0), 1, 1, 'd', '*')));
        BoardTextView enemyView = new BoardTextView(enemyBoard);

        for (int i = 0; i < 3; i++) {
            assertTrue(player.doMoveAction());
        }
        for (int i = 0; i < 3; i++) {
            player.playOneTurn(enemyBoard, enemyView, "B");
        }
        bytes.reset();
        char action = player.readActionChoice();
        assertEquals('F', action);
        String output = bytes.toString();
        assertEquals(3, countOccurrences(output, "Possible actions for Player A:\n"));
        assertFalse(output.contains(" M Move a ship to another square"));
        assertFalse(output.contains(" S Sonar scan"));
        assertEquals(2, countOccurrences(output, "That action is invalid: please try again.\n"));
    }


}
