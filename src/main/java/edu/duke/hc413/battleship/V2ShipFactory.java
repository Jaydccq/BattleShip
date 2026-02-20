package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/10/26
 */
public class V2ShipFactory implements AbstractShipFactory<Character> {

    /**
     * Check if the orientation is valid for rectangle ships (H or V)
     */
    private boolean isHV(char orientation) {
        char o = Character.toUpperCase(orientation);
        return o == 'H' || o == 'V';
    }

    /**
     *  Check if the orientation is valid for T and Z ships (U, R, D, L)
     */
    private boolean isURDL(char orientation) {
        char o = Character.toUpperCase(orientation);
        return o == 'U' || o == 'R' || o == 'D' || o == 'L';
    }

    /**
     * Helper method to create rectangle ships (Submarine and Destroyer)
     * @param where the placement of the ship
     * @param w the width of the ship
     * @param h the height of the ship
     * @param letter the character to represent the ship on the board
     * @param name the name of the ship
     * @return a new rectangle ship 
     */
    private Ship<Character> createRectangle(Placement where, int w, int h, char letter, String name) {
        char orientation = where.getOrientation();
        if (!isHV(orientation)) {
            throw new IllegalArgumentException("Invalid orientation for " + name + ": " + orientation);
        }
        if (orientation == 'H') {
            return new RectangleShip<Character>(name, where.getWhere(), h, w, letter, '*');
        }
        return new RectangleShip<Character>(name, where.getWhere(), w, h, letter, '*');
    }

    /**
     * Create a submarine (size 1x2) with the given placement
     */
    @Override
    public Ship<Character> makeSubmarine(Placement where) {
        return createRectangle(where, 1, 2, 's', "Submarine");
    }

    /**
     * Create a battleship (T-shaped) with the given placement
     */
    @Override
    public Ship<Character> makeBattleship(Placement where) {
        if (!isURDL(where.getOrientation())) {
            throw new IllegalArgumentException("Invalid orientation for Battleship: " + where.getOrientation());
        }
        return new TShapedShip<Character>("Battleship", where, 'b', '*');
    }

    /**
     * Create a carrier (Z-shaped) with the given placement
     */
    @Override
    public Ship<Character> makeCarrier(Placement where) {
        if (!isURDL(where.getOrientation())) {
            throw new IllegalArgumentException("Invalid orientation for Carrier: " + where.getOrientation());
        }
        return new ZShapedShip<Character>("Carrier", where, 'c', '*');
    }

    /**
     * Create a destroyer (size 1x3) with the given placement
     */
    @Override
    public Ship<Character> makeDestroyer(Placement where) {
        return createRectangle(where, 1, 3, 'd', "Destroyer");
    }
}