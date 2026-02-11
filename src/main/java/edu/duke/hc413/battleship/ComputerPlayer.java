package edu.duke.hc413.battleship;

import java.io.IOException;
import java.io.PrintStream;
import java.util.*;
import java.util.function.Function;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/11/26
 */
public class ComputerPlayer implements GamePlayer {
    private final String name;
    private final Board<Character> theBoard;
    private final BoardTextView view;
    private final PrintStream out;
    private final ArrayList<String> shipsToPlace;
    private final HashMap<String, Function<Placement, Ship<Character>>> shipCreationFns;
    private final HashSet<Coordinate> firedShots;
    private final Random random;

    /**
     * Construct a ComputerPlayer with name, board, output stream, and ship factory
     * @param name  player name
     * @param theBoard player board
     * @param out is the output stream for this player to print messages to
     * @param shipFactory is the factory to create ships for this player
     */
    public ComputerPlayer(String name, Board<Character> theBoard, PrintStream out,
                          AbstractShipFactory<Character> shipFactory) {
        this.name = name;
        this.theBoard = theBoard;
        this.view = new BoardTextView(theBoard);
        this.out = out;
        this.shipsToPlace = new ArrayList<>();
        this.shipCreationFns = new HashMap<>();
        this.firedShots = new HashSet<>();
        this.random = new Random();
        setupShipCreationMap(shipFactory);
        setupShipCreationList();
    }

    private void setupShipCreationMap(AbstractShipFactory<Character> shipFactory) {
        shipCreationFns.put("Submarine", (p) -> shipFactory.makeSubmarine(p));
        shipCreationFns.put("Destroyer", (p) -> shipFactory.makeDestroyer(p));
        shipCreationFns.put("Battleship", (p) -> shipFactory.makeBattleship(p));
        shipCreationFns.put("Carrier", (p) -> shipFactory.makeCarrier(p));
    }

    /**
     * Set up the list of ships to place for this player
     *
     */
    private void setupShipCreationList() {
        shipsToPlace.addAll(Collections.nCopies(2, "Submarine"));
        shipsToPlace.addAll(Collections.nCopies(3, "Destroyer"));
        shipsToPlace.addAll(Collections.nCopies(3, "Battleship"));
        shipsToPlace.addAll(Collections.nCopies(2, "Carrier"));
    }

    /**
     * Get the orientations to try for a given ship name
     * @param shipName is the name of the ship to get orientations for
     * @return an array of orientations
     */
    private char[] getOrientations(String shipName) {
        if (shipName.equals("Submarine") || shipName.equals("Destroyer")) {
            return new char[] {'V', 'H'};
        }
        return new char[] {'U', 'R', 'D', 'L'};
    }

    /**
     * Try to place one ship with the given name on the board
     * Try all possible placements if a valid placement is found
     * @param shipName name of the ship
     * @throws IllegalStateException if no valid placement could be found for this ship
     */
    private void placeOneShip(String shipName) {
        Function<Placement, Ship<Character>> createFn = shipCreationFns.get(shipName);
        char[] orientations = getOrientations(shipName);
        for (int row = 0; row < theBoard.getHeight(); row++) {
            for (int col = 0; col < theBoard.getWidth(); col++) {
                Coordinate where = new Coordinate(row, col);
                for (char orientation : orientations) {
                    try {
                        Ship<Character> ship = createFn.apply(new Placement(where, orientation));
                        if (theBoard.tryAddShip(ship) == null) {
                            return;
                        }
                    }
                    catch (IllegalArgumentException e) {
                       //OUT
                    }
                }
            }
        }
        throw new IllegalStateException("Could not place " + shipName + " for computer player " + name + ".");
    }

    /**
     * Handle the placement phase for this computer player
     * @throws IOException if there is an error reading input
     */
    @Override
    public void doPlacementPhase() throws IOException {
        for (String shipName : shipsToPlace) {
            placeOneShip(shipName);
        }
    }

    /**
     * Pick the next target to fire at
     * Try random coordinates until an unfired coordinate is found
     * @param enemyBoard the enemy board
     * @return the coordinate of the next target
     */
    private Coordinate pickNextTarget(Board<Character> enemyBoard) {
        int height = enemyBoard.getHeight();
        int width = enemyBoard.getWidth();
        int total = height * width;
        if (firedShots.size() >= total) {
            return null;
        }
        while (true) {
            Coordinate target = new Coordinate(random.nextInt(height), random.nextInt(width));
            if (firedShots.add(target)) {
                return target;
            }
        }
    }

    /**
     * Convert a coordinate string (e.g. "A0", "B3", etc.)
     * @param c is the coordinate to convert
     * @return string of the coordinate
     */
    private String toStringCord(Coordinate c) {
        char row = (char) ('A' + c.getRow());
        return row + String.valueOf(c.getColumn());
    }

    /**
     * Handle one turn of this computer player firing at the enemy board
     * @param enemyBoard the enemy board to fire at
     * @param enemyView the view of the enemy board to display
     * @param enemyName the name of the enemy player
     * @throws IOException if there is an error reading input
     */
    @Override
    public void playOneTurn(Board<Character> enemyBoard, BoardTextView enemyView, String enemyName) throws IOException {
        Coordinate target = pickNextTarget(enemyBoard);
        if (target == null) {
            return;
        }
        Ship<Character> hitShip = enemyBoard.fireAt(target);
        if (hitShip == null) {
            out.println("Player " + name + " missed at " + toStringCord(target) + "!");
        }
        else {
            out.println("Player " + name + " hit your " + hitShip.getName().toLowerCase()
                    + " at " + toStringCord(target) + "!");
        }
    }

    /**
     * Print this computer player's win message to this player's output stream.
     */
    @Override
    public void announceWin() {
        out.println("Player " + name + " wins!");
    }


    @Override
    public String getName() {
        return name;
    }

    @Override
    public Board<Character> getBoard() {
        return theBoard;
    }

    @Override
    public BoardTextView getView() {
        return view;
    }
}

