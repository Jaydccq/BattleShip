package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;

import java.util.HashSet;

import static org.junit.jupiter.api.Assertions.*;

/**
 * @author HongxiChen
 * @version 1.0 2/9/26
 */
public class TShapedShipTest {
    private void checkCoordinates(Ship<Character> ship, Coordinate... expectedCoords) {
        HashSet<Coordinate> actual = new HashSet<Coordinate>();
        for (Coordinate c : ship.getCoordinates()) {
            actual.add(c);
        }
        assertEquals(expectedCoords.length, actual.size());
        for (Coordinate expected : expectedCoords) {
            assertTrue(actual.contains(expected));
        }
    }

    @Test
    public void test_make_coords_all_orientations() {
        TShapedShip<Character> up = new TShapedShip<Character>("T", new Placement(new Coordinate(3, 5), 'U'), 't', '*');
        assertEquals("T", up.getName());
        checkCoordinates(up,
                new Coordinate(3, 6), new Coordinate(4, 5),
                new Coordinate(4, 6), new Coordinate(4, 7));

        TShapedShip<Character> right = new TShapedShip<Character>("T", new Placement(new Coordinate(3, 5), 'r'), 't', '*');
        checkCoordinates(right,
                new Coordinate(3, 5), new Coordinate(4, 5),
                new Coordinate(5, 5), new Coordinate(4, 6));

        TShapedShip<Character> down = new TShapedShip<Character>("T", new Placement(new Coordinate(3, 5), 'D'), 't', '*');
        checkCoordinates(down,
                new Coordinate(3, 5), new Coordinate(3, 6),
                new Coordinate(3, 7), new Coordinate(4, 6));

        TShapedShip<Character> left = new TShapedShip<Character>("T", new Placement(new Coordinate(3, 5), 'L'), 't', '*');
        checkCoordinates(left,
                new Coordinate(3, 6), new Coordinate(4, 5),
                new Coordinate(4, 6), new Coordinate(5, 6));
    }

    @Test
    public void test_display_and_hit() {
        TShapedShip<Character> ship = new TShapedShip<Character>("T", new Placement(new Coordinate(3, 5), 'U'), 't', '*');
        Coordinate c = new Coordinate(3, 6);

        assertEquals('t', ship.getDisplayInfoAt(c, true));
        assertNull(ship.getDisplayInfoAt(c, false));

        ship.recordHitAt(c);
        assertEquals('*', ship.getDisplayInfoAt(c, true));
        assertEquals('t', ship.getDisplayInfoAt(c, false));
        assertTrue(ship.wasHitAt(c));
    }

    @Test
    public void test_invalid_orientation() {
        assertThrows(IllegalArgumentException.class, () ->
                new TShapedShip<Character>("T", new Placement(new Coordinate(0, 0), 'Q'), 't', '*'));
    }
}
