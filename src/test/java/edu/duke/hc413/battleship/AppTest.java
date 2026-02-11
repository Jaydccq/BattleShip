package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/4/26
 */

import edu.duke.hc413.battleship.App;
import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceAccessMode;
import org.junit.jupiter.api.parallel.ResourceLock;
import org.junit.jupiter.api.parallel.Resources;

import java.io.*;

import static org.junit.jupiter.api.Assertions.*;

public class AppTest {

    private void runMainFortestN(String inputFile, String outputFile) throws IOException {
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
    }


    @Disabled
    @Test
    @ResourceLock(value = Resources.SYSTEM_OUT, mode = ResourceAccessMode.READ_WRITE)
    void test_main_case1() throws IOException {
        runMainFortestN("input.txt", "output.txt");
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

        BufferedReader input = new BufferedReader(new StringReader("F\nA1\nF\nA1\n"));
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
    }
}
