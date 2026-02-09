package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceAccessMode;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.api.parallel.Resources;

import java.io.*;

import static org.junit.jupiter.api.Assertions.*;

class TextPlayerTest {

    private TextPlayer createTextPlayer(String name, int w, int h, String inputData, OutputStream out) {
        BufferedReader input = new BufferedReader(new StringReader(inputData));
        PrintStream output = new PrintStream(out, true);
        Board<Character> board = new BattleShipBoard<>(w, h, 'X');
        V1ShipFactory shipFactory = new V1ShipFactory();
        return new TextPlayer(name, board, input, output, shipFactory);
    }

    @Test
    void test_read_placement() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer player = createTextPlayer("A", 10, 20, "B2V\nC8H\na4v\n", bytes);

        String prompt = "Please enter a location for a ship:";
        Placement[] expected = new Placement[] {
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
                "  0|1\n" +
                "A s|  A\n" +
                "B s|  B\n" +
                "  0|1\n";
        assertEquals(expected, bytes.toString());
    }


}
