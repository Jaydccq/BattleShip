package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;

import java.io.*;

import static org.junit.jupiter.api.Assertions.*;

class TextPlayerTest {

    private TextPlayer createTextPlayer(String name, int w, int h, String inputData, OutputStream out) {
        BufferedReader input = new BufferedReader(new StringReader(inputData));
        PrintStream output = new PrintStream(out, true);
        Board<Character> board = new BattleShipBoard<>(w, h);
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

        player.doOnePlacement();
        assertTrue(bytes.toString().contains("Player A where do you want to place a Destroyer?\n"));
    }
}
