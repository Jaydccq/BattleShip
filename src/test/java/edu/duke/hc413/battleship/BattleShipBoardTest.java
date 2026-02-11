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
        Board<Character> b1 = new BattleShipBoard(10, 20, 'X');
        assertEquals(10, b1.getWidth());
        assertEquals(20, b1.getHeight());
    }

    @Test
    public void test_invalid_dimensions() {
        assertThrows(IllegalArgumentException.class,
                () -> new BattleShipBoard(10, 0, 'X'));
        assertThrows(IllegalArgumentException.class,
                () -> new BattleShipBoard(0, 20, 'X'));
        assertThrows(IllegalArgumentException.class,
                () -> new BattleShipBoard(10, -5, 'X'));
        assertThrows(IllegalArgumentException.class,
                () -> new BattleShipBoard(-8, 20, 'X'));
    }


    private <T> void checkWhatIsAt(BattleShipBoard<T> b, T[][] expected) {
        for (int r = 0; r < expected.length; r++) {
            for (int c = 0; c < expected[0].length; c++) {
                assertEquals(expected[r][c], b.whatIsAtForSelf(new Coordinate(r, c)));
            }
        }
    }

    @Test
    public void test_add_and_query() {
        BattleShipBoard<Character> b = new BattleShipBoard<>(2, 2, 'X');
        Character[][] empty = { { null, null }, { null, null } };
        checkWhatIsAt(b, empty);

        Ship<Character> s1 = new RectangleShip<Character>(new Coordinate(0, 0), 's', '*');
        assertNull(b.tryAddShip(s1));
        Character[][] after = { { 's', null }, { null, null } };
        checkWhatIsAt(b, after);
    }

    @Test
    public void test_try_add_with_rules() {
        BattleShipBoard<Character> b = new BattleShipBoard<>(2, 2, 'X');
        Ship<Character> s1 = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 1, 's', '*');
        assertNull(b.tryAddShip(s1));

        Ship<Character> s2 = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 1, 's', '*');
        assertEquals("That placement is invalid: the ship overlaps another ship.", b.tryAddShip(s2));
    }

    @Test
    public void test_fire_at() {
        BattleShipBoard<Character> b = new BattleShipBoard<>(2, 2, 'X');
        Ship<Character> s1 = new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 1, 2, 's', '*');
        assertNull(b.tryAddShip(s1));

        assertFalse(s1.isSunk());
        assertSame(s1, b.fireAt(new Coordinate(0, 0)));
        assertFalse(s1.isSunk());
        assertSame(s1, b.fireAt(new Coordinate(1, 0)));
        assertTrue(s1.isSunk());

        assertNull(b.fireAt(new Coordinate(0, 1)));
        assertEquals('X', b.whatIsAtForEnemy(new Coordinate(0, 1)));
        assertNull(b.whatIsAtForSelf(new Coordinate(0, 1)));
    }

    @Test
    public void test_what_is_at() {
        BattleShipBoard<Character> b = new BattleShipBoard<>(2, 2, 'X');
        Ship<Character> s1 = new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 1, 1, 's', '*');
        assertNull(b.tryAddShip(s1));

        assertEquals('s', b.whatIsAtForSelf(new Coordinate(0, 0)));
        assertNull(b.whatIsAtForEnemy(new Coordinate(0, 0)));

        assertNull(b.fireAt(new Coordinate(1, 1)));
        assertEquals('X', b.whatIsAtForEnemy(new Coordinate(1, 1)));
        assertNull(b.whatIsAtForSelf(new Coordinate(1, 1)));

        assertSame(s1, b.fireAt(new Coordinate(0, 0)));
        assertEquals('*', b.whatIsAtForSelf(new Coordinate(0, 0)));
        assertEquals('s', b.whatIsAtForEnemy(new Coordinate(0, 0)));
    }

    @Test
    public void test_all_ships_sunk() {
        BattleShipBoard<Character> b = new BattleShipBoard<>(2, 2, 'X');
        Ship<Character> s1 = new RectangleShip<Character>("Destroyer", new Coordinate(0, 0), 1, 1, 's', '*');
        Ship<Character> s2 = new RectangleShip<Character>("Destroyer", new Coordinate(0, 1), 1, 1, 'd', '*');
        assertNull(b.tryAddShip(s1));
        assertNull(b.tryAddShip(s2));

        assertFalse(b.playerAllShipsSunk());
        b.fireAt(new Coordinate(0, 0));
        assertFalse(b.playerAllShipsSunk());
        b.fireAt(new Coordinate(0, 1));
        assertTrue(b.playerAllShipsSunk());
    }

    @Test
    public void test_remove_ship() {
        BattleShipBoard<Character> b = new BattleShipBoard<>(3, 3, 'X');
        Ship<Character> s1 = new RectangleShip<Character>("Submarine", new Coordinate(0, 0), 1, 1, 's', '*');
        Ship<Character> s2 = new RectangleShip<Character>("Submarine", new Coordinate(0, 1), 1, 1, 's', '*');

        assertNull(b.tryAddShip(s1));
        assertSame(s1, b.getShipAt(new Coordinate(0, 0)));

        assertTrue(b.removeShip(s1));
        assertNull(b.getShipAt(new Coordinate(0, 0)));

        assertFalse(b.removeShip(s1));
        assertFalse(b.removeShip(s2));
    }

    @Test
    public void test_fire_at_miss() {
        BattleShipBoard<Character> b = new BattleShipBoard<>(2, 2, 'X');
        Coordinate c = new Coordinate(0, 0);
        Ship<Character> s1 = new RectangleShip<Character>("Submarine", c, 1, 1, 's', '*');
        assertNull(b.tryAddShip(s1));

        assertSame(s1, b.fireAt(c));
        assertEquals('s', b.whatIsAtForEnemy(c));

        assertTrue(b.removeShip(s1));
        assertNull(b.fireAt(c));
        assertEquals('s', b.whatIsAtForEnemy(c));
    }
}
