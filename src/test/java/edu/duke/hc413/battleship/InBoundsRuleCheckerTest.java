package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/7/26
 */

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;
public class InBoundsRuleCheckerTest {
    @Test
    public void test_in_bounds() {
        PlacementRuleChecker<Character> checker = new InBoundsRuleChecker<Character>(null);
        Board<Character> b = new BattleShipBoard<>(2, 2, checker, 'X');

        Ship<Character> s1 = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 2, 's', '*');
        assertNull(checker.checkPlacement(s1, b));

        Ship<Character> out_row = new RectangleShip<Character>("Submarine",new Coordinate(1, 0), 1, 2, 's', '*');
        assertEquals("That placement is invalid: the ship goes off the bottom of the board.",
                checker.checkPlacement(out_row, b));

        Ship<Character> out_col = new RectangleShip<Character>("Submarine",new Coordinate(0, 1), 2, 1, 's', '*');
        assertEquals("That placement is invalid: the ship goes off the right of the board.",
                checker.checkPlacement(out_col, b));

        Ship<Character> out_top = new RectangleShip<Character>("Submarine",new Coordinate(-1, 0), 1, 1, 's', '*');
        assertEquals("That placement is invalid: the ship goes off the top of the board.",
                checker.checkPlacement(out_top, b));

        Ship<Character> out_left = new RectangleShip<Character>("Submarine",new Coordinate(0, -1), 1, 1, 's', '*');
        assertEquals("That placement is invalid: the ship goes off the left of the board.",
                checker.checkPlacement(out_left, b));

    }
}
