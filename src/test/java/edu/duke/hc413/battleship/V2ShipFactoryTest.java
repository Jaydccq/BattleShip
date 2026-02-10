package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/10/26
 */
import org.junit.jupiter.api.Test;

import java.util.HashSet;

import static org.junit.jupiter.api.Assertions.*;

public class V2ShipFactoryTest {
    private void checkCoordinates(Ship<Character> ship, Coordinate... expectedCoords) {
        HashSet<Coordinate> actual = new HashSet<Coordinate>();
        for (Coordinate c : ship.getCoordinates()) {
            actual.add(c);
        }
        assertEquals(expectedCoords.length, actual.size());
        for (Coordinate expected : expectedCoords) {
            assertTrue(actual.contains(expected), "Missing coordinate: " + expected);
        }
    }

    private void checkShip(Ship<Character> ship, String expectedName, char expectedLetter, Coordinate... expectedLocs) {
        assertEquals(expectedName, ship.getName());
        checkCoordinates(ship, expectedLocs);
        for (Coordinate c : expectedLocs) {
            assertTrue(ship.occupiesCoordinates(c), "Missing coordinate: " + c);
            assertEquals(expectedLetter, ship.getDisplayInfoAt(c, true));
            assertNull(ship.getDisplayInfoAt(c, false));
        }
    }

    @Test
    public void test_make_submarine_and_destroyer_hv() {
        V2ShipFactory f = new V2ShipFactory();

        Ship<Character> Submarine_H = f.makeSubmarine(new Placement("A0H"));
        checkShip(Submarine_H, "Submarine", 's', new Coordinate(0, 0), new Coordinate(0, 1));

        Ship<Character> Submarine_V = f.makeSubmarine(new Placement("A0V"));
        checkShip(Submarine_V, "Submarine", 's', new Coordinate(0, 0), new Coordinate(1, 0));

        Ship<Character> Destroyer_H = f.makeDestroyer(new Placement("B2H"));
        checkShip(Destroyer_H, "Destroyer", 'd', new Coordinate(1, 2), new Coordinate(1, 3), new Coordinate(1, 4));

        Ship<Character> Destroyer_V = f.makeDestroyer(new Placement("B2V"));
        checkShip(Destroyer_V, "Destroyer", 'd', new Coordinate(1, 2), new Coordinate(2, 2), new Coordinate(3, 2));
    }

    @Test
    public void test_make_battleship_urdl() {
        V2ShipFactory f = new V2ShipFactory();

        Ship<Character> Battleship_U = f.makeBattleship(new Placement("A0U"));
        checkShip(Battleship_U, "Battleship", 'b',
                new Coordinate(0, 1), new Coordinate(1, 0),
                new Coordinate(1, 1), new Coordinate(1, 2));

        Ship<Character> Battleship_R = f.makeBattleship(new Placement("A0R"));
        checkShip(Battleship_R, "Battleship", 'b',
                new Coordinate(0, 0), new Coordinate(1, 0),
                new Coordinate(1, 1), new Coordinate(2, 0));

        Ship<Character> Battleship_D = f.makeBattleship(new Placement("A0D"));
        checkShip(Battleship_D, "Battleship", 'b',
                new Coordinate(0, 0), new Coordinate(0, 1),
                new Coordinate(0, 2), new Coordinate(1, 1));

        Ship<Character> Battleship_L = f.makeBattleship(new Placement("A0L"));
        checkShip(Battleship_L, "Battleship", 'b',
                new Coordinate(0, 1), new Coordinate(1, 0),
                new Coordinate(1, 1), new Coordinate(2, 1));
    }

    @Test
    public void test_make_carrier_urdl() {
        V2ShipFactory f = new V2ShipFactory();

        Ship<Character> Carrier_U = f.makeCarrier(new Placement("A0U"));
        checkShip(Carrier_U, "Carrier", 'c',
                new Coordinate(0, 0), new Coordinate(1, 0),
                new Coordinate(2, 0), new Coordinate(2, 1),
                new Coordinate(3, 0), new Coordinate(3, 1),
                new Coordinate(4, 1));

        Ship<Character> Carrier_R = f.makeCarrier(new Placement("A0R"));
        checkShip(Carrier_R, "Carrier", 'c',
                new Coordinate(0, 1), new Coordinate(0, 2),
                new Coordinate(0, 3), new Coordinate(0, 4),
                new Coordinate(1, 0), new Coordinate(1, 1),
                new Coordinate(1, 2));

        Ship<Character> Carrier_D = f.makeCarrier(new Placement("A0D"));
        checkShip(Carrier_D, "Carrier", 'c',
                new Coordinate(0, 0), new Coordinate(1, 0),
                new Coordinate(1, 1), new Coordinate(2, 0),
                new Coordinate(2, 1), new Coordinate(3, 1),
                new Coordinate(4, 1));

        Ship<Character> Carrier_L = f.makeCarrier(new Placement("A0L"));
        checkShip(Carrier_L, "Carrier", 'c',
                new Coordinate(0, 2), new Coordinate(0, 3),
                new Coordinate(0, 4), new Coordinate(1, 0),
                new Coordinate(1, 1), new Coordinate(1, 2),
                new Coordinate(1, 3));
    }

    @Test
    public void test_invalid_orientations() {
        V2ShipFactory f = new V2ShipFactory();

        assertThrows(IllegalArgumentException.class, () -> f.makeSubmarine(new Placement("A0U")));
        assertThrows(IllegalArgumentException.class, () -> f.makeDestroyer(new Placement("A0R")));
        assertThrows(IllegalArgumentException.class, () -> f.makeBattleship(new Placement("A0H")));
        assertThrows(IllegalArgumentException.class, () -> f.makeCarrier(new Placement("A0V")));
        assertThrows(IllegalArgumentException.class, () -> f.makeCarrier(new Placement("A0Q")));
    }
}
