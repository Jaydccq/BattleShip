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


    private final ArrayList<Integer> remainingShipSizes;
    private final HashSet<Coordinate> confirmedSunkCoords;
    //The set of area coordinates where the sonar detected total of 0 ship grids
    private final HashSet<Coordinate> sonarClearedZones;
    private final Random rng;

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

        this.remainingShipSizes = new ArrayList<>();
        this.confirmedSunkCoords = new HashSet<>();
        this.sonarClearedZones = new HashSet<>();
        this.rng = new Random();
        remainingShipSizes.addAll(Arrays.asList(2, 2, 3, 3, 3, 4, 4, 4, 7, 7));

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
     * Check if a line of the given size can be placed
     * without going out of bounds or overlapping with known sunk ships or sonar cleared zones
     * @param startR starting row
     * @param startC starting column
     * @param dr row direction
     * @param dc column direction
     * @param size size of the ship to place
     * @param enemyBoard the enemy board to check against
     * @return true if the line can be placed, false otherwise
     */
    boolean canPlaceLine(int startR, int startC, int dr, int dc, int size, Board<Character> enemyBoard) {
        for (int i = 0; i < size; i++) {
            int r = startR + i * dr;
            int c = startC + i * dc;
            Coordinate coord = new Coordinate(r, c);
            // Check bounds and known information about the enemy board
            if (!isInBounds(coord, enemyBoard)) {
                return false;
            }
            if (confirmedSunkCoords.contains(coord) || sonarClearedZones.contains(coord)) {
                return false;
            }
            // Check if there is a ship part here
            Character info = enemyBoard.whatIsAtForEnemy(coord);
            if (info != null && info == 'X') {
                return false;
            }
        }
        return true;
    }

    int[][] computeProbabilityMap(Board<Character> enemyBoard) {
        int height = enemyBoard.getHeight();
        int width = enemyBoard.getWidth();
        int[][] probMap = new int[height][width];

        for (int size : remainingShipSizes) {
            for (int row = 0; row < height; row++) {
                for (int col = 0; col < width; col++) {
                    // Check horizontal placement
                    if (canPlaceLine(row, col, 0, 1, size, enemyBoard)) {
                        for (int i = 0; i < size; i++) {
                            if (!firedShots.contains(new Coordinate(row, col + i))) {
                                probMap[row][col + i]++;
                            }
                        }
                    }
                    // Check vertical placement
                    if (canPlaceLine(row, col, 1, 0, size, enemyBoard)) {
                        for (int i = 0; i < size; i++) {
                            if (!firedShots.contains(new Coordinate(row + i, col))) {
                                probMap[row + i][col]++;
                            }
                        }
                    }
                }
            }
        }
        return probMap;
    }


    /**
     * Pick the next shot to fire in search mode
     * Use a probability map based on remaining ship sizes and known information
     * @param enemyBoard  the enemy board to check against
     * @return the coordinate of the next shot to fire
     */
    Coordinate pickSearchModeShot(Board<Character> enemyBoard) {
        int[][] prob = computeProbabilityMap(enemyBoard);
        int minShipSize = remainingShipSizes.isEmpty() ? 1 : Collections.min(remainingShipSizes);

        Coordinate best = null;
        int bestProb = Integer.MIN_VALUE;

        for (int row = 0; row < enemyBoard.getHeight(); row++) {
            for (int col = 0; col < enemyBoard.getWidth(); col++) {
                Coordinate cord = new Coordinate(row, col);
                if (firedShots.contains(cord)) {
                    continue;
                }
                if ((row + col) % minShipSize != 0) {
                    continue;
                }
                if (prob[row][col] > bestProb) {
                    bestProb = prob[row][col];
                    best = cord;
                }
            }
        }

        if (best != null) {
            return best;
        }

        bestProb = Integer.MIN_VALUE;
        for (int row = 0; row < enemyBoard.getHeight(); row++) {
            for (int col = 0; col < enemyBoard.getWidth(); col++) {
                Coordinate coord = new Coordinate(row, col);
                if (firedShots.contains(coord)) {
                    continue;
                }
                if (prob[row][col] > bestProb) {
                    bestProb = prob[row][col];
                    best = coord;
                }
            }
        }
        return best;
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
     * Collect all valid placements first, then pick one at random
     * @param shipName name of the ship
     * @throws IllegalStateException if no valid placement could be found for this ship
     */
    private void placeOneShip(String shipName) {
        Function<Placement, Ship<Character>> createFn = shipCreationFns.get(shipName);
        char[] orientations = getOrientations(shipName);
        ArrayList<Placement> validPlacements = new ArrayList<>();
        for (int row = 0; row < theBoard.getHeight(); row++) {
            for (int col = 0; col < theBoard.getWidth(); col++) {
                Coordinate where = new Coordinate(row, col);
                for (char orientation : orientations) {
                    try {
                        Placement p = new Placement(where, orientation);
                        Ship<Character> ship = createFn.apply(p);
                        if (theBoard.tryAddShip(ship) == null) {
                            validPlacements.add(p);
                            theBoard.removeShip(ship);
                        }
                    }
                    catch (IllegalArgumentException e) {
                        // out
                    }
                }
            }
        }

        if (validPlacements.isEmpty()) {
            throw new IllegalStateException("Could not place " + shipName + " for computer player " + name + ".");
        }

        Placement chosen = validPlacements.get(rng.nextInt(validPlacements.size()));
        Ship<Character> finalShip = createFn.apply(chosen);
        String error = theBoard.tryAddShip(finalShip);
        if (error != null) {
            throw new IllegalStateException("Could not place " + shipName + " for computer player " + name + ": " + error);
        }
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
     * pre
     * @param enemyBoard the enemy board
     * @return the coordinate of the next target, or null if no targets left
     */
    private Coordinate pickNextTarget(Board<Character> enemyBoard) {
        int height = enemyBoard.getHeight();
        int width = enemyBoard.getWidth();
        for (int row = 0; row < height; row++) {
            for (int col = 0; col < width; col++) {
                Coordinate target = new Coordinate(row, col);
                if (firedShots.add(target)) {
                    return target;
                }
            }
        }
        return null;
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

    int getShipSize(String shipName) {
        if ("Submarine".equals(shipName)) {
            return 2;
        }
        if ("Destroyer".equals(shipName)) {
            return 3;
        }
        if ("Battleship".equals(shipName)) {
            return 4;
        }
        if ("Carrier".equals(shipName)) {
            return 7;
        }
        return 0;
    }

    boolean isInBounds(Coordinate c, Board<Character> board) {
        return c.getRow() >= 0 && c.getRow() < board.getHeight() && c.getColumn() >= 0 && c.getColumn() < board.getWidth();
    }

    // helpers for tests
    ArrayList<Integer> getRemainingShipSizes() {
        return remainingShipSizes;
    }

    HashSet<Coordinate> getConfirmedSunkCoords() {
        return confirmedSunkCoords;
    }

    HashSet<Coordinate> getSonarClearedZones() {
        return sonarClearedZones;
    }

    HashSet<Coordinate> getFiredShots() {
        return firedShots;
    }

}
