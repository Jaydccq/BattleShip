package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * @author HongxiChen
 * @version 1.0 2/4/26
 */
public class BoardTextViewTest {

    private void emptyBoardHelper(int w, int h, String expected) {
        Board b = new BattleShipBoard(w, h);
        BoardTextView view = new BoardTextView(b);
        assertEquals(expected, view.displayMyOwnBoard());
    }

    @Test
    public void test_display_empty_2by2() {
        Board b1 = new BattleShipBoard(2, 2);
        BoardTextView view = new BoardTextView(b1);
        String expectedHeader= "  0|1\n";
        assertEquals(expectedHeader, view.makeHeader());
        String expected=
                expectedHeader+
                        "A  |  A\n"+
                        "B  |  B\n"+
                        expectedHeader;
        assertEquals(expected, view.displayMyOwnBoard());
    }

    @Test
    public void test_invalid_board_size() {
        Board wide = new BattleShipBoard(11, 20);
        Board tall = new BattleShipBoard(10, 27);
        assertThrows(IllegalArgumentException.class, () -> new BoardTextView(wide));
        assertThrows(IllegalArgumentException.class, () -> new BoardTextView(tall));
    }

    @Test
    public void test_display_empty_3by2() {
        String header = "  0|1|2\n";
        String expected = header +
                "A  | |  A\n" +
                "B  | |  B\n" +
                header;
        emptyBoardHelper(3, 2, expected);
    }

    @Test
    public void test_display_empty_3by5() {
        String header = "  0|1|2\n";
        String expected = header +
                "A  | |  A\n" +
                "B  | |  B\n" +
                "C  | |  C\n" +
                "D  | |  D\n" +
                "E  | |  E\n" +
                header;
        emptyBoardHelper(3, 5, expected);
    }
<<<<<<< HEAD:app/src/test/java/edu/duke/hc413/battleship/BoardTextViewTest.java
=======

    @Test
    public void test_display_with_ships() {
        Board<Character> b = new BattleShipBoard<>(4, 3);
        b.tryAddShip(new BasicShip(new Coordinate(1, 2)));
        BoardTextView view = new BoardTextView(b);

        String header = "  0|1|2|3\n";
        String expected = header +
                "A  | | |  A\n" +
                "B  | |s|  B\n" +
                "C  | | |  C\n" +
                header;
        assertEquals(expected, view.displayMyOwnBoard());
    }
>>>>>>> 59987ad (task9: app skeleton):src/test/java/edu/duke/hc413/battleship/BoardTextViewTest.java
}
