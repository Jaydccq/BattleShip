package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * @author HongxiChen
 * @version 1.0 2/4/26
 */
public class BoardTextViewTest {

    private void emptyBoardHelper(int w, int h, String expected) {
        Board<Character> b = new BattleShipBoard(w, h, 'X');
        BoardTextView view = new BoardTextView(b);
        assertEquals(expected, view.displayMyOwnBoard());
    }

    @Test
    public void test_display_empty_2by2() {
        Board<Character> b1 = new BattleShipBoard(2, 2, 'X');
        BoardTextView view = new BoardTextView(b1);
        assertEquals("  0|1\n", view.makeHeader());
        String expected=
                        "  0|1\n"+
                        "A  |  A\n"+
                        "B  |  B\n"+
                        "  0|1\n";
        assertEquals(expected, view.displayMyOwnBoard());
    }

    @Test
    public void test_invalid_board_size() {
        Board<Character> wide = new BattleShipBoard(11, 20, 'X');
        Board<Character> tall = new BattleShipBoard(10, 27, 'X');
        assertThrows(IllegalArgumentException.class, () -> new BoardTextView(wide));
        assertThrows(IllegalArgumentException.class, () -> new BoardTextView(tall));
    }

    @Test
    public void test_display_empty_3by2() {
        String expected =
                        "  0|1|2\n" +
                        "A  | |  A\n" +
                        "B  | |  B\n" +
                        "  0|1|2\n";
        emptyBoardHelper(3, 2, expected);
    }

    @Test
    public void test_display_empty_3by5() {
        String expected =
                "  0|1|2\n" +
                "A  | |  A\n" +
                "B  | |  B\n" +
                "C  | |  C\n" +
                "D  | |  D\n" +
                "E  | |  E\n" +
                "  0|1|2\n";
        emptyBoardHelper(3, 5, expected);
    }


    @Test
    public void test_display_with_ships() {
        Board<Character> b = new BattleShipBoard<>(4, 3, 'X');
        b.tryAddShip(new RectangleShip<Character>(new Coordinate(1, 2), 's', '*'));
        BoardTextView view = new BoardTextView(b);

        String expected =
                        "  0|1|2|3\n" +
                        "A  | | |  A\n" +
                        "B  | |s|  B\n" +
                        "C  | | |  C\n" +
                        "  0|1|2|3\n";
        assertEquals(expected, view.displayMyOwnBoard());
    }

    @Test
    public void test_display_enemy_board() {
        Board<Character> b = new BattleShipBoard<>(4, 3, 'X');
        assertNull(b.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(1, 0), 1, 2, 's', '*')));
        assertNull(b.tryAddShip(new RectangleShip<Character>("Destroyer", new Coordinate(0, 3), 1, 3, 'd', '*')));
        b.fireAt(new Coordinate(0, 3));
        b.fireAt(new Coordinate(2, 2));

        BoardTextView view = new BoardTextView(b);
        String myView =
                        "  0|1|2|3\n" +
                        "A  | | |* A\n" +
                        "B s| | |d B\n" +
                        "C s| | |d C\n" +
                        "  0|1|2|3\n";
        assertEquals(myView, view.displayMyOwnBoard());

        String enemyView =
                        "  0|1|2|3\n" +
                        "A  | | |d A\n" +
                        "B  | | |  B\n" +
                        "C  | |X|  C\n" +
                        "  0|1|2|3\n";
        assertEquals(enemyView, view.displayEnemyBoard());
    }

    @Test
    public void test_display_two_board() {
        Board<Character> myBoard = new BattleShipBoard<>(4, 2, 'X');
        Board<Character> enemyBoard = new BattleShipBoard<>(4, 2, 'X');

        assertNull(myBoard.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 2, 1, 's', '*')));
        assertNull(myBoard.tryAddShip(new RectangleShip<Character>("Destroyer", new Coordinate(1, 1), 3, 1, 'd', '*')));

        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 1, 2, 's', '*')));
        assertNull(enemyBoard.tryAddShip(new RectangleShip<Character>("Destroyer", new Coordinate(0, 1), 3, 1, 'd', '*')));
        enemyBoard.fireAt(new Coordinate(0, 0));
        enemyBoard.fireAt(new Coordinate(1, 0));
        enemyBoard.fireAt(new Coordinate(0, 1));
        enemyBoard.fireAt(new Coordinate(0, 2));
        enemyBoard.fireAt(new Coordinate(0, 3));
        enemyBoard.fireAt(new Coordinate(1, 3));

        BoardTextView myView = new BoardTextView(myBoard);
        BoardTextView enemyView = new BoardTextView(enemyBoard);

        String expected =
                "     Your ocean               Enemy ocean\n" +
                        "  0|1|2|3                    0|1|2|3\n" +
                        "A s|s| |  A                A s|d|d|d A\n" +
                        "B  |d|d|d B                B s| | |X B\n" +
                        "  0|1|2|3                    0|1|2|3\n";
        assertEquals(expected, myView.displayMyBoardWithEnemyNextToIt(enemyView, "Your ocean", "Enemy ocean"));
    }
}
