package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/5/26
 */
public class V1ShipFactory implements AbstractShipFactory<Character> {

    /**
     * helper method to create a ship based on orientation
     * @param where is the placement of the ship
     * @param w is the width of the ship
     * @param h is the height of the ship
     * @param letter is the display letter of the ship
     * @param name is the name of the ship
     * @return the created ship
     */
    protected Ship<Character> createShip(Placement where, int w, int h, char letter, String name){
        char orientation = where.getOrientation();
        if (orientation == 'H'){
            return new RectangleShip<Character>(name, where.getWhere(), h, w, letter, '*');
        }
        if (orientation == 'V'){
            return new RectangleShip<Character>(name, where.getWhere(), w, h, letter, '*');
        } else {
            throw new IllegalArgumentException("Invalid orientation: " + orientation);
        }
    }

    /**
     * Submarine:   1x2 's'
     * Destroyer:   1x3 'd'
     * Battleship:  1x4 'b'
     * Carrier:     1x6 'c'
     */
    @Override
    public Ship<Character> makeSubmarine(Placement where) {
        return createShip(where, 1, 2, 's', "Submarine");
    }

    @Override
    public Ship<Character> makeDestroyer(Placement where) {
        return createShip(where, 1, 3, 'd', "Destroyer");
    }

    @Override
    public Ship<Character> makeBattleship(Placement where) {
        return createShip(where, 1, 4, 'b', "Battleship");
    }

    @Override
    public Ship<Character> makeCarrier(Placement where) {
        return createShip(where, 1, 6, 'c', "Carrier");
    }

}
