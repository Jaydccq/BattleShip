package edu.duke.hc413.battleship;

import org.junit.jupiter.api.Test;
/**
 *
 * @author HongxiChen
 * @version 1.0 2/7/26
 */
import static org.junit.jupiter.api.Assertions.*;


public class NoCollisionRuleCheckerTest {
    @Test
    public void test_no_collision() {
        PlacementRuleChecker<Character> checker = new NoCollisionRuleChecker<Character>(null);
        BattleShipBoard<Character> b = new BattleShipBoard<>(2, 2, checker, 'X');

        Ship<Character> s1 = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 1, 's', '*');
        assertNull(checker.checkPlacement(s1, b));
        assertNull(b.tryAddShip(s1));

        Ship<Character> s2 = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 1, 's', '*');
        assertEquals("That placement is invalid: the ship overlaps another ship.",
                checker.checkPlacement(s2, b));
    }

    @Test
    public void test_chain_rules() {
        PlacementRuleChecker<Character> checker = new NoCollisionRuleChecker<Character>(new InBoundsRuleChecker<Character>(null));
        BattleShipBoard<Character> b = new BattleShipBoard<>(2, 2, checker, 'X');

        Ship<Character> s1 = new RectangleShip<Character>("Submarine",new Coordinate(0, 0), 1, 1, 's', '*');
        assertNull(checker.checkPlacement(s1, b));

        Ship<Character> out = new RectangleShip<Character>("Submarine",new Coordinate(1, 0), 1, 2, 's', '*');
        assertEquals("That placement is invalid: the ship goes off the bottom of the board.",
                checker.checkPlacement(out, b));
    }
}
