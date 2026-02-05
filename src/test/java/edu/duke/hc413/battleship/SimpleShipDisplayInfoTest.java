package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;
import static  org.junit.jupiter.api.Assertions.*;
/**
 * @author HongxiChen
 * @version 1.0 2/5/26
 */
public class SimpleShipDisplayInfoTest {
    @Test
    public void test_get_info() {
        SimpleShipDisplayInfo<Character> info = new SimpleShipDisplayInfo<Character>('s', '*');
        assertEquals('*', info.getInfo(new Coordinate(0, 0), true));

        assertEquals('s', info.getInfo(new Coordinate(0, 0), false));
    }
}
