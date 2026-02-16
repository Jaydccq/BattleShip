package edu.duke.hc413.battleship;
/**
 * Enum representing the orientation of a ship in the Battleship game.
 * @author HongxiChen
 * @version 1.0 2/9/26
 */
public enum ShipOrientation {
    /** Ship points up, zero clockwise turns */
    UP('U', 0),
    /** Ship points right, one clockwise turn. */
    RIGHT('R', 1),
    /** Ship points down, two clockwise turns */
    DOWN('D', 2),
    /** Ship points left, three clockwise turns  */
    LEFT('L', 3);

    /** Character symbol (U/R/D/L) */
    private final char symbol;
    /** Number of clockwise */
    private final int turnsFromUp;

    /** Constructor for ShipOrientation enum
     * @param symbol Character symbol
     * @param turnsFromUp Number of clockwise turns
     */
    ShipOrientation(char symbol, int turnsFromUp) {
        this.symbol = symbol;
        this.turnsFromUp = turnsFromUp;
    }

    /** Get the number of clockwise turns from the UP orientation
     * @return number of turns
     */
    public int getTurn() {
        return turnsFromUp;
    }

    /** Character to a ShipOrientation enum value
     * @param orientation  (U/R/D/L)
     * @return enum value
     * @throws IllegalArgumentException if the input character is not valid
     */
    public static ShipOrientation fromChar(char orientation) {
        char upper = Character.toUpperCase(orientation);
        for (ShipOrientation value : values()) {
            if (value.symbol == upper) {
                return value;
            }
        }
        throw new IllegalArgumentException("Invalid orientation: " + orientation);
    }
}
