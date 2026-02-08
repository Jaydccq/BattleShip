package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/2/26
 */

import static org.junit.jupiter.api.Assertions.*;
import org.junit.jupiter.api.Test;

public class BattleShipBoardTest {

    @Test
    public void test_width_and_height() {
        Board<Character> b1 = new BattleShipBoard(10, 20);
        assertEquals(10, b1.getWidth());
        assertEquals(20, b1.getHeight());
    }

    @Test
    public void test_invalid_dimensions() {
        assertThrows(IllegalArgumentException.class,
                () -> new BattleShipBoard(10, 0));
        assertThrows(IllegalArgumentException.class,
                () -> new BattleShipBoard(0, 20));
        assertThrows(IllegalArgumentException.class,
                () -> new BattleShipBoard(10, -5));
        assertThrows(IllegalArgumentException.class,
                () -> new BattleShipBoard(-8, 20));
    }


    private <T> void checkWhatIsAt(BattleShipBoard<T> b, T[][] expected) {
        for (int r = 0; r < expected.length; r++) {
            for (int c = 0; c < expected[0].length; c++) {
                assertEquals(expected[r][c], b.whatIsAt(new Coordinate(r, c)));
            }
        }
    }

    @Test
    public void test_add_and_query() {
        BattleShipBoard<Character> b = new BattleShipBoard<>(2, 2);
        Character[][] empty = { { null, null }, { null, null } };
        checkWhatIsAt(b, empty);

        Ship<Character> s1 = new RectangleShip<Character>(new Coordinate(0, 0), 's', '*');
        assertNull(b.tryAddShip(s1));
        Character[][] after = { { 's', null }, { null, null } };
        checkWhatIsAt(b, after);
    }

    @Test
    public void test_try_add_with_rules() {
        BattleShipBoard<Character> b = new BattleShipBoard<>(2, 2);
        Ship<Character> s1 = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 1, 's', '*');
        assertNull(b.tryAddShip(s1));

        Ship<Character> s2 = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 1, 's', '*');
        assertEquals("That placement is invalid: the ship overlaps another ship.", b.tryAddShip(s2));
    }
}
