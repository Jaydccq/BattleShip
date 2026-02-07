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
        Board<Character> b = new BattleShipBoard<>(2, 2, checker);

        Ship<Character> ship = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 2, 's', '*');
        assertTrue(checker.checkPlacement(ship, b));

        Ship<Character> out_row = new RectangleShip<Character>("Submarine",new Coordinate(1, 0), 1, 2, 's', '*');
        assertFalse(checker.checkPlacement(out_row, b));

        Ship<Character> out_col = new RectangleShip<Character>("Submarine",new Coordinate(0, 1), 2, 1, 's', '*');
        assertFalse(checker.checkPlacement(out_col, b));

    }
}
