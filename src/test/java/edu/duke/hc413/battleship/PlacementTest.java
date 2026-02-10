package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * @author HongxiChen
 * @version 1.0 2/4/26
 */
public class PlacementTest {
    @Test
    public void test_basic() {
        Coordinate c = new Coordinate(1, 2);
        Placement p = new Placement(c, 'V');
        assertEquals(c, p.getWhere());
        assertEquals('V', p.getOrientation());
    }

    @Test
    public void test_equals_ignore_case() {
        Placement p1 = new Placement(new Coordinate(1, 2), 'v');
        Placement p2 = new Placement(new Coordinate(1, 2), 'V');
        assertEquals(p1, p2);
    }

    @Test
    public void test_string_constructor() {
        Placement p = new Placement("A0v");
        assertEquals(new Coordinate(0, 0), p.getWhere());
        assertEquals('V', p.getOrientation());
    }

    @Test
    public void test_string_constructor_invalid() {
        assertThrows(IllegalArgumentException.class, () -> new Placement("A0"));
        assertThrows(IllegalArgumentException.class, () -> new Placement("A0VV"));
    }

    @Test
    public void test_toString() {
        Placement p = new Placement(new Coordinate(1, 2), 'V');
        assertEquals("((1, 2), V)", p.toString());
    }

    @Test
    public void test_hashCode() {
        Placement p1 = new Placement(new Coordinate(1, 2), 'V');
        Placement p2 = new Placement(new Coordinate(1, 2), 'v'); //equal to p1 for hashCode
        Placement p3 = new Placement(new Coordinate(1, 2), 'H');

        assertEquals(p1.hashCode(), p2.hashCode());
        assertNotEquals(p1.hashCode(), p3.hashCode());
    }

    @Test
    public void test_equals() {
        Placement p1 = new Placement(new Coordinate(1, 2), 'V');
        Placement p2 = new Placement(new Coordinate(1, 2), 'v');
        Placement p3 = new Placement(new Coordinate(1, 2), 'H');
        Placement p4 = new Placement(new Coordinate(2, 2), 'V');

        assertEquals(p1, p2);
        assertNotEquals(p1, p3);
        assertNotEquals(p1, p4);
        assertNotEquals(p1, null);
        assertNotEquals(p1, new Object());
    }

    @Test
    public void test_string_constructor_null() {
        assertThrows(IllegalArgumentException.class, () -> new Placement((String) null));
    }

    @Test
    public void test_v2_orientations() {
        assertEquals('U', new Placement("A0u").getOrientation());
        assertEquals('R', new Placement("A0r").getOrientation());
        assertEquals('D', new Placement("A0d").getOrientation());
        assertEquals('L', new Placement("A0l").getOrientation());
    }


}
