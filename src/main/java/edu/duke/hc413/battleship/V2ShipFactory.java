package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/10/26
 */
public class V2ShipFactory implements AbstractShipFactory<Character> {

    private boolean isHV(char orientation) {
        char o = Character.toUpperCase(orientation);
        return o == 'H' || o == 'V';
    }

    private boolean isURDL(char orientation) {
        char o = Character.toUpperCase(orientation);
        return o == 'U' || o == 'R' || o == 'D' || o == 'L';
    }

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

    @Override
    public Ship<Character> makeSubmarine(Placement where) {
        return createRectangle(where, 1, 2, 's', "Submarine");
    }

    @Override
    public Ship<Character> makeBattleship(Placement where) {
        if (!isURDL(where.getOrientation())) {
            throw new IllegalArgumentException("Invalid orientation for Battleship: " + where.getOrientation());
        }
        return new TShapedShip<Character>("Battleship", where, 'b', '*');
    }

    @Override
    public Ship<Character> makeCarrier(Placement where) {
        if (!isURDL(where.getOrientation())) {
            throw new IllegalArgumentException("Invalid orientation for Carrier: " + where.getOrientation());
        }
        return new ZShapedShip<Character>("Carrier", where, 'c', '*');
    }

    @Override
    public Ship<Character> makeDestroyer(Placement where) {
        return createRectangle(where, 1, 3, 'd', "Destroyer");
    }
}