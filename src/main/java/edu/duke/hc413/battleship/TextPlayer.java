package edu.duke.hc413.battleship;

import java.io.BufferedReader;
import java.io.EOFException;
import java.io.IOException;
import java.io.PrintStream;
import static java.lang.Math.abs;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.function.Function;

import org.jspecify.annotations.NonNull;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/7/26
 */
public class TextPlayer implements GamePlayer{
    private final String name;
    private final Board<Character> theBoard;
    private final BoardTextView view;
    private final BufferedReader inputReader;
    private final PrintStream out;
    private final AbstractShipFactory<Character> shipFactory;
    private final ArrayList<String> shipsToPlace;
    private final HashMap<String, Function<Placement, Ship<Character>>> shipCreationFns;
    private int movesRemaining;
    private int sonarRemaining;


    /**
     * Construct TextPlayer with the given name, board, input reader, output stream, and ship factory
     *
     * @param name the name of the player
     * @param theBoard the board for the player
     * @param inputReader the reader to read user input
     * @param out the stream to write output to
     * @param shipFactory the factory to create ships
     */
    public TextPlayer(String name, Board<Character> theBoard, BufferedReader inputReader,
                      PrintStream out, AbstractShipFactory<Character> shipFactory) {
        this.name = name;
        this.theBoard = theBoard;
        this.view = new BoardTextView(theBoard);
        this.inputReader = inputReader;
        this.out = out;
        this.shipFactory = shipFactory;
        this.shipsToPlace = new ArrayList<>();
        this.shipCreationFns = new HashMap<>();
        this.movesRemaining = 3;
        this.sonarRemaining = 3;
        setupShipCreationMap();
        setupShipCreationList();
    }

    /**
     *  Set up the mapping from ship names to their creation functions using the ship factory
     */
    protected void setupShipCreationMap() {
        shipCreationFns.put("Submarine", (p) -> shipFactory.makeSubmarine(p));
        shipCreationFns.put("Destroyer", (p) -> shipFactory.makeDestroyer(p));
        shipCreationFns.put("Battleship", (p) -> shipFactory.makeBattleship(p));
        shipCreationFns.put("Carrier", (p) -> shipFactory.makeCarrier(p));
    }

    /**
     * Set up the list of ships to place, with number of each type of ship
     */
    protected void setupShipCreationList() {
        shipsToPlace.addAll(Collections.nCopies(2, "Submarine"));
        shipsToPlace.addAll(Collections.nCopies(3, "Destroyer"));
        shipsToPlace.addAll(Collections.nCopies(3, "Battleship"));
        shipsToPlace.addAll(Collections.nCopies(2, "Carrier"));
    }



    /**
     * read a placement from the user with the given prompt,
     * convert it to a Placement object
     * @param prompt the prompt to display to the user
     * @return the Placement read from input
     * @throws IOException if there is an error reading input
     */
    public Placement readPlacement(String prompt) throws IOException {
        out.println(prompt);
        String s = inputReader.readLine();
        if (s == null) {
            throw new EOFException();
        }
        return new Placement(s);
    }



    /**
     * Handle the placement of one ship, until a valid placement
     * @param shipName the name of the ship
     * @param createFn  function to create the ship
     * @throws IOException if there is an error reading input
     */
    public void doOnePlacement(String shipName, Function<Placement, Ship<Character>> createFn) throws IOException {
        while (true) {
            try {
                Placement p = readPlacement("Player " + name + " where do you want to place a " + shipName + "?");
                Ship<Character> ship = createFn.apply(p);
                String problem = theBoard.tryAddShip(ship);
                if (problem == null) {
                    out.println("Current ocean:");
                    out.print(view.displayMyOwnBoard());
                    return;
                }
                out.println(problem);
            }
            catch (IllegalArgumentException e) {
                out.println("That placement is invalid: it does not have the correct format.");
            }
        }
    }



    /**
     * Handle the placement phase for the player
     * @throws IOException if there is an error reading input
     */
    @Override
    public void doPlacementPhase() throws IOException {
        out.print(view.displayMyOwnBoard());
        out.println("Player " + name + ": you are going to place the following ships.");
        out.println("For each ship, type the coordinate of the upper-left corner,followed by its orientation.");
        out.println("Submarines and Destroyers use H (horizontal) or V (vertical).");
        out.println("Battleships and Carriers use U, R, D, or L.");
        out.println();
        out.println("2 \"Submarines\" ships that are 1x2");
        out.println("3 \"Destroyers\" that are 1x3");
        out.println("3 \"Battleships\" that are T-shaped");
        out.println("2 \"Carriers\" that are Z-shaped");
        out.println();
        for (String shipName : shipsToPlace) {
            doOnePlacement(shipName, shipCreationFns.get(shipName));
        }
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

    /**
     * Print a system notice to this player's output stream.
     * @param message is the notice text
     */
    public void printNotice(String message) {
        out.println(message);
    }


    /**
     * Read a coordinate from the user until a valid coordinate
     * @param prompt the prompt to display
     * @param enemyBoard the enemy board
     * @return the Coordinate
     * @throws IOException if there is an error reading input
     */
    public Coordinate readCoordinate(String prompt, Board<Character> enemyBoard) throws IOException {
        while (true) {
            out.println(prompt);
            String s = inputReader.readLine();
            if (s == null) {
                throw new EOFException();
            }
            try {
                return getCoordinate(enemyBoard, s);
            }
            catch (IllegalArgumentException e) {
                out.println("That coordinate is invalid: please try again.");
            }
        }
    }

    /**
     * Read a coordinate from the user once
     * @param prompt the prompt
     * @param enemyBoard the enemy board
     * @return the Coordinate
     * @throws IOException if there is an error reading input or if the input is invalid
     */
    public Coordinate readCoordinateOnce(String prompt, Board<Character> enemyBoard) throws IOException {
        out.println(prompt);
        String s = inputReader.readLine();
        if (s == null) {
            throw new EOFException();
        }

        return getCoordinate(enemyBoard, s);
    }

    /**
     * Convert a string to a Coordinate and check that it is within the bounds of the board
     * @param enemyBoard the enemy board
     * @param s the string to convert
     * @return the Coordinate
     * @throws IllegalArgumentException if the coordinate is out of bounds or if the string is not a valid coordinate
     */
    @NonNull
    private Coordinate getCoordinate(Board<Character> enemyBoard, String s) {
        Coordinate c = new Coordinate(s);
        if (c.getRow() < 0 || c.getRow() >= enemyBoard.getHeight() ||
                c.getColumn() < 0 || c.getColumn() >= enemyBoard.getWidth()) {
            throw new IllegalArgumentException("Coordinate out of bounds");
        }
        return c;
    }

    /**
     * Get the coordinates of a ship in a consistent order
     * @param ship the ship
     * @return the list of coordinates in order
     */
    private ArrayList<Coordinate> indexedCoordinates(Ship<Character> ship) {
        ArrayList<Coordinate> coords = new ArrayList<>();
        for (Coordinate c : ship.getCoordinatesInOrder()) {
            coords.add(c);
        }
        return coords;
    }

    /**
     * Capture the hit pattern of a ship of the ship's coordinates
     * @param ship the ship
     * @return a list of booleans indicating which coordinates of the ship have been hit
     */
    private ArrayList<Boolean> captureHit(Ship<Character> ship) {
        ArrayList<Boolean> ans = new ArrayList<>();
        List<Coordinate> coords = indexedCoordinates(ship);
        for (Coordinate c : coords) {
            ans.add(ship.wasHitAt(c));
        }
        return ans;
    }

    /**
     * Apply a hit pattern to a ship
     * @param ship the ship
     * @param hitPattern the list of booleans indicating which ship coordinates have been hit
     */
    private void applyHit(Ship<Character> ship, ArrayList<Boolean> hitPattern) {
        List<Coordinate> coords = indexedCoordinates(ship);
        int n = Math.min(coords.size(), hitPattern.size());
        for (int i = 0; i < n; i++) {
            if (hitPattern.get(i)) {
                ship.recordHitAt(coords.get(i));
            }
        }
    }

    /**
     * Handle one move action for this player, until a valid move
     * @return  true if the move was successful, false if invalid
     * @throws IOException if there is an error reading input
     */
    public boolean doMoveAction() throws IOException {
        try {
            Coordinate from = readCoordinateOnce("Player " + name + " choose one of your ship coordinates to move:", theBoard);
            Ship<Character> oldShip = theBoard.getShipAt(from);
            if (oldShip == null) {
                out.println("That move is invalid: there is no ship at that coordinate.");
                return false;
            }

            Placement newPlacement = readPlacement("Player " + name + " where do you want to move your " + oldShip.getName() + "?");

            Function<Placement, Ship<Character>> createFn = shipCreationFns.get(oldShip.getName());

            Ship<Character> newShip = createFn.apply(newPlacement);
            ArrayList<Boolean> hitPattern = captureHit(oldShip);

            theBoard.removeShip(oldShip);
            String error = theBoard.tryAddShip(newShip);
            if (error != null) {
                theBoard.tryAddShip(oldShip);
                out.println(error);
                return false;
            }

            applyHit(newShip, hitPattern);
            movesRemaining--;
            out.println("You moved your " + oldShip.getName().toLowerCase() + ".");
            return true;
        }
        catch (IllegalArgumentException e) {
            out.println("That move is invalid: it does not have the correct format.");
            return false;
        }
    }

    /**
     * Read the action choice from the user until a valid choice
     * @return the action choice character
     * @throws IOException if there is an error reading input
     */
    public char readActionChoice() throws IOException {
        while (true) {
            out.println("Possible actions for Player " + name + ":");
            out.println();
            out.println(" F Fire at a square");
            if (movesRemaining > 0) {
                out.println(" M Move a ship to another square (" + movesRemaining + " remaining)");
            }
            if (sonarRemaining > 0) {
                out.println(" S Sonar scan (" + sonarRemaining + " remaining)");
            }
            out.println();
            out.println("Player " + name + ", what would you like to do?");
            String line = inputReader.readLine();
            if (line == null) {
                throw new EOFException();
            }
            if (line.isEmpty()) {
                out.println("That action is invalid: please try again.");
                continue;
            }
            char action = Character.toUpperCase(line.charAt(0));
            if (action == 'F') {
                return action;
            }
            if (action == 'M' && movesRemaining > 0) {
                return action;
            }
            if (action == 'S' && sonarRemaining > 0) {
                return action;
            }
            out.println("That action is invalid: please try again.");
        }
    }

//                           *
//                          ***
//                         *****
//                        ***C***
//                         *****
//                          ***
//                           *

    /**
     * Handle one sonar action for this player, until a valid action
     * @param enemyBoard the enemy board to scan
     * @throws IOException if there is an error reading input
     */
    private void doSonarAction(Board<Character> enemyBoard) throws IOException {
        Coordinate center = readCoordinate("Player " + name + " where do you want to do a sonar scan?", enemyBoard);
        int submarines = 0;
        int destroyers = 0;
        int battleships = 0;
        int carriers = 0;
        for (int r = center.getRow() - 3; r <= center.getRow() + 3; r++) {
            for (int c = center.getColumn() - 3; c <= center.getColumn() + 3; c++) {
                if (abs(r-center.getRow()) + abs(c-center.getColumn()) > 3) {
                    continue;
                }
                if (r < 0 || r >= enemyBoard.getHeight() || c < 0 || c >= enemyBoard.getWidth()) {
                    continue;
                }
                Coordinate current = new Coordinate(r, c);
                Ship<Character> ship = enemyBoard.getShipAt(current);
                if (ship == null) {
                    continue;
                }
                String shipName = ship.getName().toLowerCase();
                if (shipName.equals("submarine")) {
                    submarines++;
                }
                else if (shipName.equals("destroyer")) {
                    destroyers++;
                }
                else if (shipName.equals("battleship")) {
                    battleships++;
                }
                else {
                    carriers++;
                }
            }
        }

        sonarRemaining--;
        out.println("Submarines occupy " + submarines + " squares");
        out.println("Destroyers occupy " + destroyers + " squares");
        out.println("Battleships occupy " + battleships + " squares");
        out.println("Carriers occupy " + carriers + " squares");
    }

    /**
     * Handle one fire action for this player
     * @param enemyBoard the enemy board
     * @throws IOException if there is an error reading input
     */
    private void doFireAction(Board<Character> enemyBoard) throws IOException {
        Coordinate target = readCoordinate("Player " + name + " where do you want to fire at?", enemyBoard);
        Ship<Character> hitShip = enemyBoard.fireAt(target);
        if (hitShip == null) {
            out.println("You missed!");
        }
        else {
            out.println("You hit a " + hitShip.getName().toLowerCase() + "!");
        }
    }


    /**
     * Handle one turn of this player firing at the enemy board
     *
     * @param enemyBoard the enemy board to fire at
     * @param enemyView the view of the enemy board to display
     * @param enemyName the name of the enemy player (for display purposes)
     * @throws IOException if there is an error reading input
     */
    @Override
    public void playOneTurn(Board<Character> enemyBoard, BoardTextView enemyView, String enemyName) throws IOException {
        out.println("Player " + name + "'s turn:");
        out.print(view.displayMyBoardWithEnemyNextToIt(enemyView, "Your ocean", "Player " + enemyName + "'s ocean"));
        while(true) {
            char action = readActionChoice();
            if (action == 'F') {
                doFireAction(enemyBoard);
                return;
            }
            else if (action == 'M') {
                if (doMoveAction()) {
                    return;
                }
            }
            else {
                doSonarAction(enemyBoard);
                return;
            }
        }
    }

    /**
     * Print this player's win message to this player's output stream.
     */
    @Override
    public void announceWin() {
        out.println("Player " + name + " wins!");
    }
}
