package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/5/26
 */
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

public class V1ShipFactoryTest {


    private void checkShip(Ship<Character> testShip, String expectedName, char expectedLetter, Coordinate... expectedLocs) {
        assertEquals(expectedName, testShip.getName());
        for (Coordinate c : expectedLocs) {
            assertTrue(testShip.occupiesCoordinates(c));
            assertEquals(expectedLetter, testShip.getDisplayInfoAt(c, true));
            assertNull(testShip.getDisplayInfoAt(c, false));
        }
    }

    @Test
    public void testCreateShip() {
        V1ShipFactory testShipFactory = new V1ShipFactory();
        Placement p1 = new Placement(new Coordinate(1, 2), 'H');
        Ship<Character> testSubmarine = testShipFactory.makeSubmarine(p1);
        checkShip(testSubmarine, "Submarine", 's', new Coordinate(1,2), new Coordinate(1,3));

        Placement p2 = new Placement(new Coordinate(3, 4), 'V');
        Ship<Character> testDestroyer = testShipFactory.makeDestroyer(p2);
        checkShip(testDestroyer, "Destroyer", 'd', new Coordinate(3,4), new Coordinate(4,4), new Coordinate(5,4));

        Placement p3 = new Placement(new Coordinate(5, 6), 'H');
        Ship<Character> testBattleship = testShipFactory.makeBattleship(p3);
        checkShip(testBattleship, "Battleship", 'b', new Coordinate(5,6), new Coordinate(5,7), new Coordinate(5,8), new Coordinate(5,9));

        Placement p4 = new Placement(new Coordinate(7, 8), 'V');
        Ship<Character> testCarrier = testShipFactory.makeCarrier(p4);
        checkShip(testCarrier, "Carrier", 'c', new Coordinate(7,8), new Coordinate(8,8), new Coordinate(9,8), new Coordinate(10,8), new Coordinate(11,8), new Coordinate(12,8));

    }

    @Test
    public void test_invalid_orientation() {
        V1ShipFactory f = new V1ShipFactory();
        Placement p = new Placement(new Coordinate(1, 2), 'Q');
        assertThrows(IllegalArgumentException.class, () -> f.makeDestroyer(p));
    }

    @Test
    public void test_Vorientation() {
        V1ShipFactory testShipFactory = new V1ShipFactory();
        Placement p2 = new Placement(new Coordinate(3, 4), 'V');
        Ship<Character> testDestroyer = testShipFactory.makeDestroyer(p2);
        checkShip(testDestroyer, "Destroyer", 'd', new Coordinate(3,4), new Coordinate(4,4), new Coordinate(5,4));

    }

}
