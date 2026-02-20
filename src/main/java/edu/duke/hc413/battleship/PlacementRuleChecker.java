package edu.duke.hc413.battleship;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/7/26
 */
public abstract class PlacementRuleChecker<T> {
    private final PlacementRuleChecker<T> next;

    /**
     * Constructor
     * @param next the next rule checker in the chain
     */
    public PlacementRuleChecker(PlacementRuleChecker<T> next) {
        this.next = next;
    }


    /**
     * Check if the placement of the ship is legal
     * @param theShip the ship to be placed
     * @param theBoard the board to placed
     * @return null if the placement is legal, otherwise an error message
     */
    protected abstract String checkMyRule(Ship<T> theShip, Board<T> theBoard);


    /**
     * check if the placement of the ship is legal by checking all the rules in the chain
     * @param theShip the ship to be placed
     * @param theBoard the board to placed
     * @return null if the placement is legal, otherwise an error message
     */
    public String checkPlacement(Ship<T> theShip, Board<T> theBoard) {
        String problem = checkMyRule(theShip, theBoard);
        if (problem != null) {
            return problem;
        }
        //otherwise, ask the rest of the chain.
        if (next != null) {
            return next.checkPlacement(theShip, theBoard);
        }
        //if there are no more rules, then the placement is legal
        return null;
    }
}