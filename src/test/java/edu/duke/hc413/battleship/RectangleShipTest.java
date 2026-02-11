package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/5/26
 */

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

public class RectangleShipTest {
    @Test
    public void test_make_coords() {
        HashSet<Coordinate> coords = RectangleShip.makeCoords(new Coordinate(1, 2), 1, 2);
        assertTrue(coords.contains(new Coordinate(1, 2)));
        assertTrue(coords.contains(new Coordinate(2, 2)));
        assertEquals(2, coords.size());
        assertEquals("Submarine", new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 2, 's', '*').getName());

    }

    @Test
    public void test_occupies() {
        RectangleShip<Character> s = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 2, 's', '*');
        assertTrue(s.occupiesCoordinates(new Coordinate(0, 0)));
        assertTrue(s.occupiesCoordinates(new Coordinate(1, 0)));
        assertFalse(s.occupiesCoordinates(new Coordinate(0, 1)));
    }

    @Test
    public void test_record() {
        RectangleShip<Character> s = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 2, 's', '*');
        assertNull(s.getDisplayInfoAt(new Coordinate(0, 0), false));
        s.recordHitAt(new Coordinate(0, 0));
        assertFalse(s.isSunk());
        s.recordHitAt(new Coordinate(1, 0));
        assertTrue(s.isSunk());
        assertTrue(s.wasHitAt(new Coordinate(0, 0)));
        assertEquals('*', s.getDisplayInfoAt(new Coordinate(0, 0), true));
        assertEquals('s', s.getDisplayInfoAt(new Coordinate(0, 0), false));
    }

    @Test
    public void test_checkCoordinate_not_in() {
        RectangleShip<Character> s = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 2, 's', '*');
        assertThrows(IllegalArgumentException.class, () -> s.wasHitAt(new Coordinate(5, 5)));
    }

    @Test
    public void test_getCoordinatesInOrder_returns_copy_in_fixed_order() {
        RectangleShip<Character> s = new RectangleShip<Character>("Destroyer", new Coordinate(1, 2), 2, 2, 'd', '*');
        List<Coordinate> expected = List.of(
                new Coordinate(1, 2),
                new Coordinate(1, 3),
                new Coordinate(2, 2),
                new Coordinate(2, 3)
        );

        ArrayList<Coordinate> actual = new ArrayList<>();
        for (Coordinate c : s.getCoordinatesInOrder()) {
            actual.add(c);
        }
        assertEquals(expected, actual);

    }

}
