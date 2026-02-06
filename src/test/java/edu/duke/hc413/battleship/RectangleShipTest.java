package edu.duke.hc413.battleship;

/**
 * @author HongxiChen
 * @version 1.0 2/5/26
 */

import org.junit.jupiter.api.Test;

import java.util.HashSet;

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
    public void test_record_and_washit() {
        RectangleShip<Character> s = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 2, 's', '*');
        s.recordHitAt(new Coordinate(0, 0));
        assertFalse(s.isSunk());
        s.recordHitAt(new Coordinate(1, 0));
        assertTrue(s.isSunk());
        assertTrue(s.wasHitAt(new Coordinate(0, 0)));
        assertEquals('*', s.getDisplayInfoAt(new Coordinate(0, 0)));
    }

    @Test
    public void test_checkCoordinate_not_in_ship() {
        RectangleShip<Character> s = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 2, 's', '*');
        assertThrows(IllegalArgumentException.class, () -> s.wasHitAt(new Coordinate(5, 5)));
    }

}
