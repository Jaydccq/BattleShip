package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/4/26
 */

import edu.duke.hc413.battleship.App;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceAccessMode;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.api.parallel.Resources;

import java.io.*;
import java.util.HashSet;

import static org.junit.jupiter.api.Assertions.*;

public class AppTest {

    private String runMainFortestN(String inputFile, String outputFile) throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        PrintStream out = new PrintStream(bytes, true);

        InputStream input = getClass().getClassLoader().getResourceAsStream(inputFile);
        assertNotNull(input);
        InputStream expectedStream = getClass().getClassLoader().getResourceAsStream(outputFile);
        assertNotNull(expectedStream);

        InputStream oldIn = System.in;
        PrintStream oldOut = System.out;

        try {
            System.setIn(input);
            System.setOut(out);
            App.main(new String[0]);
        }
        finally {
            System.setIn(oldIn);
            System.setOut(oldOut);
        }

        String expected = new String(expectedStream.readAllBytes());
        String actual = bytes.toString();
        assertEquals(expected, actual);
        return actual;
    }

    @Test
    void test_ask_is_computer_human() throws IOException {
        BufferedReader input = new BufferedReader(new StringReader("h\n"));
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        PrintStream out = new PrintStream(bytes, true);

        boolean ans = App.askIsComputer("B", input, out);
        assertFalse(ans);
        assertTrue(bytes.toString().contains("Should Player B be a Human or Computer? (H/C)\n"));
    }

    @Test
    void test_ask_is_computer_retry_then_computer() throws IOException {
        BufferedReader input = new BufferedReader(new StringReader("\nX\nc\n"));
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        PrintStream out = new PrintStream(bytes, true);

        boolean ans = App.askIsComputer("A", input, out);
        assertTrue(ans);

        String output = bytes.toString();
        assertEquals(3, output.split("Should Player A be a Human or Computer\\? \\(H/C\\)\\n", -1).length - 1);
        assertEquals(2, output.split("That choice is invalid: please enter H or C\\.\\n", -1).length - 1);
    }

    @Test
    void test_ask_is_computer_eof() {
        BufferedReader input = new BufferedReader(new StringReader(""));
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        PrintStream out = new PrintStream(bytes, true);

        assertThrows(EOFException.class, () -> App.askIsComputer("A", input, out));
    }


    @Test
    void test_create_player_human_returns_text_player() {
        Board<Character> b = new BattleShipBoard<>(2, 2, 'X');
        BufferedReader input = new BufferedReader(new StringReader(""));
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();

        GamePlayer p = App.createPlayer("A", false, b, input, new PrintStream(bytes, true), new V2ShipFactory());
        assertTrue(p instanceof TextPlayer);
        assertEquals("A", p.getName());
        assertSame(b, p.getBoard());
    }

    @Test
    void test_create_player_computer_returns_computer_player() {
        Board<Character> b = new BattleShipBoard<>(2, 2, 'X');
        BufferedReader input = new BufferedReader(new StringReader(""));
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();

        GamePlayer p = App.createPlayer("B", true, b, input, new PrintStream(bytes, true), new V2ShipFactory());
        assertTrue(p instanceof ComputerPlayer);
        assertEquals("B", p.getName());
        assertSame(b, p.getBoard());
    }


    @Test
    @ResourceLock(value = Resources.SYSTEM_OUT, mode = ResourceAccessMode.READ_WRITE)
    void test_do_attacking_phase_A_win() throws IOException {
        Board<Character> b1 = new BattleShipBoard<>(2, 2, 'X');
        Board<Character> b2 = new BattleShipBoard<>(2, 2, 'X');
        assertNull(b1.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 1, 1, 's', '*')));
        assertNull(b2.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(0, 1), 1, 1, 's', '*')));

        BufferedReader input = new BufferedReader(new StringReader("F\nA1\n"));

        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        ByteArrayOutputStream sysBytes = new ByteArrayOutputStream();
        TextPlayer p1 = new TextPlayer("A", b1, input, new PrintStream(bytes, true), new V1ShipFactory());
        TextPlayer p2 = new TextPlayer("B", b2, input, new PrintStream(bytes, true), new V1ShipFactory());
        App app = new App(p1, p2);

        PrintStream oldOut = System.out;
        System.setOut(new PrintStream(sysBytes, true));
        try {
            app.doAttackingPhase();
        }
        finally {
            System.setOut(oldOut);
        }
        String output = bytes.toString();
        assertTrue(output.contains("Player A wins!\n"));
        assertTrue(output.contains("You hit a submarine!\n"));
        assertEquals("", sysBytes.toString());
    }


    @Test
    @ResourceLock(value = Resources.SYSTEM_OUT, mode = ResourceAccessMode.READ_WRITE)
    void test_do_attacking_phase_B_win() throws IOException {
        Board<Character> b1 = new BattleShipBoard<>(2, 2, 'X');
        Board<Character> b2 = new BattleShipBoard<>(2, 2, 'X');
        assertNull(b1.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(0, 1), 1, 1, 's', '*')));
        assertNull(b2.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 1, 1, 's', '*')));

        BufferedReader input = new BufferedReader(new StringReader("F\nA1\nF\nB0\nF\nB1\nF\nA1\n"));
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        TextPlayer p1 = new TextPlayer("A", b1, input, new PrintStream(bytes, true), new V1ShipFactory());
        TextPlayer p2 = new TextPlayer("B", b2, input, new PrintStream(bytes, true), new V1ShipFactory());
        App app = new App(p1, p2);

        PrintStream oldOut = System.out;
        System.setOut(new PrintStream(bytes, true));
        try {
            app.doAttackingPhase();
        }
        finally {
            System.setOut(oldOut);
        }
        String output = bytes.toString();
        assertTrue(output.contains("Player B wins!\n"));
        assertFalse(output.contains("Player A wins!\n"));
        assertTrue(output.contains("You hit a submarine!\n"));
        assertTrue(output.contains("You missed!\n"));
    }


    @Test
    void test_do_placement_phase_not_both_human_no_notices() throws IOException {
        String placements = "A0V\nA2V\nC0V\nC2V\nC4V\nG0U\nG3U\nG6U\nK0U\nK3U\n";
        BufferedReader input = new BufferedReader(new StringReader(placements));
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        PrintStream out = new PrintStream(bytes, true);
        Board<Character> b1 = new BattleShipBoard<>(10, 20, 'X');
        Board<Character> b2 = new BattleShipBoard<>(10, 20, 'X');
        TextPlayer p1 = new TextPlayer("A", b1, input, out, new V2ShipFactory());
        ComputerPlayer p2 = new ComputerPlayer("B", b2, out, new V2ShipFactory());
        App app = new App(p1, p2);

        app.doPlacementPhase();

        String output = bytes.toString();
        assertFalse(output.contains("Player B: close your eyes while Player A places ships.\n"));
        assertFalse(output.contains("Player A: close your eyes while Player B places ships.\n"));

    }


    @Test
    @ResourceLock(value = Resources.SYSTEM_OUT, mode = ResourceAccessMode.READ_WRITE)
    void test_main_human_vs_human() throws IOException {
        String output = runMainFortestN("input1.txt", "output1.txt");
        assertTrue(output.contains("Player B: close your eyes while Player A places ships.\n"));
        assertTrue(output.contains("Player A: close your eyes while Player B places ships.\n"));
    }

//    @Test
//    @ResourceLock(value = Resources.SYSTEM_OUT, mode = ResourceAccessMode.READ_WRITE)
//    void test_main_human_vs_computer() throws IOException {
//        runMainFortestN("input2.txt", "output2.txt");
//    }
//    @Test
//    @ResourceLock(value = Resources.SYSTEM_OUT, mode = ResourceAccessMode.READ_WRITE)
//    void test_main_computer_vs_computer() throws IOException {
//        runMainFortestN("input3.txt", "output3.txt");
//    }
}
