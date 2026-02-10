package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;

import java.util.HashSet;

import static org.junit.jupiter.api.Assertions.*;

/**
 * @author HongxiChen
 * @version 1.0 2/9/26
 */
public class ZShapedShipTest {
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
        ZShapedShip<Character> up = new ZShapedShip<Character>("Z", new Placement(new Coordinate(2, 3), 'U'), 'z', '*');
        assertEquals("Z", up.getName());
        checkCoordinates(up,
                new Coordinate(2, 3), new Coordinate(3, 3), new Coordinate(4, 3),
                new Coordinate(4, 4), new Coordinate(5, 3), new Coordinate(5, 4),
                new Coordinate(6, 4));

        ZShapedShip<Character> right = new ZShapedShip<Character>("Z", new Placement(new Coordinate(2, 3), 'R'), 'z', '*');
        checkCoordinates(right,
                new Coordinate(2, 4), new Coordinate(2, 5), new Coordinate(2, 6),
                new Coordinate(2, 7), new Coordinate(3, 3), new Coordinate(3, 4),
                new Coordinate(3, 5));

        ZShapedShip<Character> down = new ZShapedShip<Character>("Z", new Placement(new Coordinate(2, 3), 'd'), 'z', '*');
        checkCoordinates(down,
                new Coordinate(2, 3), new Coordinate(3, 3), new Coordinate(3, 4),
                new Coordinate(4, 3), new Coordinate(4, 4), new Coordinate(5, 4),
                new Coordinate(6, 4));

        ZShapedShip<Character> left = new ZShapedShip<Character>("Z", new Placement(new Coordinate(2, 3), 'L'), 'z', '*');
        checkCoordinates(left,
                new Coordinate(2, 5), new Coordinate(2, 6), new Coordinate(2, 7),
                new Coordinate(3, 3), new Coordinate(3, 4), new Coordinate(3, 5),
                new Coordinate(3, 6));
    }

    @Test
    public void test_display_and_hit() {
        ZShapedShip<Character> ship = new ZShapedShip<Character>("Z", new Placement(new Coordinate(2, 3), 'U'), 'z', '*');
        Coordinate c = new Coordinate(2, 3);

        assertEquals('z', ship.getDisplayInfoAt(c, true));
        assertNull(ship.getDisplayInfoAt(c, false));

        ship.recordHitAt(c);
        assertEquals('*', ship.getDisplayInfoAt(c, true));
        assertEquals('z', ship.getDisplayInfoAt(c, false));
        assertTrue(ship.wasHitAt(c));
    }

    @Test
    public void test_invalid_orientation() {
        assertThrows(IllegalArgumentException.class, () ->
                new ZShapedShip<Character>("Z", new Placement(new Coordinate(0, 0), 'Q'), 'z', '*'));
    }
}
