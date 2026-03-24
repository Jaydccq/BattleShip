package edu.duke.hc413.battleship;

import java.io.IOException;
import java.io.PrintStream;
import java.util.*;
import java.util.function.Function;
import java.util.logging.Logger;
import static java.lang.Math.abs;

/**
 *
 * @author HongxiChen
 * @version 1.0 2/11/26
 */
public class ComputerPlayer implements GamePlayer {
    private static final Logger LOGGER = Logger.getLogger(ComputerPlayer.class.getName());

    private static final class PlacementSearchStep {
        private final String shipName;
        private final ArrayList<Placement> placements;

        private PlacementSearchStep(String shipName, ArrayList<Placement> placements) {
            this.shipName = shipName;
            this.placements = placements;
        }
    }

    private final String name;
    private final Board<Character> theBoard;
    private final BoardTextView view;
    private final PrintStream out;
    private final ArrayList<String> shipsToPlace;
    private final HashMap<String, Function<Placement, Ship<Character>>> shipCreationFns;
    private final HashSet<Coordinate> firedShots;

    //Hit but not yet confirmed sunk ship
    private final HashMap<Ship<Character>, ArrayList<Coordinate>> activeHits;
    private final ArrayDeque<Coordinate> targetQueue;
    private AIMode currentMode;
    private final ArrayList<Integer> remainingShipSizes;
    private final HashSet<Coordinate> sunkCoords;
    //The set of area coordinates where the sonar detected total of 0 ship grids
    private final HashSet<Coordinate> sonarZeroZones;
    private final Random rng;
    private int sonarRemaining;
    private int consecutiveMisses;
    private final HashMap<String, Integer> sunkCounts;
    private int movesRemaining;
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

        this.currentMode = AIMode.SEARCH;
        this.remainingShipSizes = new ArrayList<>();
        this.sunkCoords = new HashSet<>();
        this.sonarZeroZones = new HashSet<>();
        this.rng = new Random();
        this.targetQueue = new ArrayDeque<>();
        this.activeHits = new HashMap<>();
        this.sunkCounts = new HashMap<>();
        this.movesRemaining = 3;
        this.sonarRemaining = 3;
        this.consecutiveMisses = 0;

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
     * @param startR starting r
     * @param startC starting column
     * @param dr r direction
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
            if (sunkCoords.contains(coord) || sonarZeroZones.contains(coord)) {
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
            for (int r = 0; r < height; r++) {
                for (int c = 0; c < width; c++) {
                    // Check horizontal placement
                    if (canPlaceLine(r, c, 0, 1, size, enemyBoard)) {
                        for (int i = 0; i < size; i++) {
                            if (!firedShots.contains(new Coordinate(r, c + i))) {
                                probMap[r][c + i]++;
                            }
                        }
                    }
                    // Check vertical placement
                    if (canPlaceLine(r, c, 1, 0, size, enemyBoard)) {
                        for (int i = 0; i < size; i++) {
                            if (!firedShots.contains(new Coordinate(r + i, c))) {
                                probMap[r + i][c]++;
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
    private Coordinate pickSearchModeShot(Board<Character> enemyBoard) {
        int[][] prob = computeProbabilityMap(enemyBoard);
        int minShipSize = remainingShipSizes.isEmpty() ? 1 : Collections.min(remainingShipSizes);

        Coordinate best = null;
        int bestProb = Integer.MIN_VALUE;

        for (int r = 0; r < enemyBoard.getHeight(); r++) {
            for (int c = 0; c < enemyBoard.getWidth(); c++) {
                Coordinate cord = new Coordinate(r, c);
                if (firedShots.contains(cord)) {
                    continue;
                }
                // Parity optimization: only consider cells that could fit the smallest remaining ship
                if ((r + c) % minShipSize != 0) {
                    continue;
                }
                if (prob[r][c] > bestProb) {
                    bestProb = prob[r][c];
                    best = cord;
                }
            }
        }

        if (best != null) {
            return best;
        }

        bestProb = Integer.MIN_VALUE;
        for (int r = 0; r < enemyBoard.getHeight(); r++) {
            for (int c = 0; c < enemyBoard.getWidth(); c++) {
                Coordinate coord = new Coordinate(r, c);
                if (firedShots.contains(coord)) {
                    continue;
                }
                if (prob[r][c] > bestProb) {
                    bestProb = prob[r][c];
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
     * count how many coordinates of a ship have been hit
     * @param ship the ship to check
     * @return number of hit coordinates
     */
    private int countHits(Ship<Character> ship) {
        int hits = 0;
        for (Coordinate c : ship.getCoordinates()) {
            if (ship.wasHitAt(c)) {
                hits++;
            }
        }
        return hits;
    }

    /**
     * count total coordinates of a ship
     * @param ship the ship to check
     * @return number of coordinates
     */
    private int countSize(Ship<Character> ship) {
        int size = 0;
        for (Coordinate c : ship.getCoordinates()) {
            size++;
        }
        return size;
    }

    /**
     * Get all ships currently on this player's board
     * @return list of ships
     */
    private ArrayList<Ship<Character>> getShipsOnBoard() {
        ArrayList<Ship<Character>> ships = new ArrayList<>();
        HashSet<Ship<Character>> seen = new HashSet<>();
        for (int r = 0; r < theBoard.getHeight(); r++) {
            for (int c = 0; c < theBoard.getWidth(); c++) {
                Ship<Character> ship = theBoard.getShipAt(new Coordinate(r, c));
                if (ship != null && !seen.contains(ship)) {
                    seen.add(ship);
                    ships.add(ship);
                }
            }
        }
        return ships;
    }

    /**
     * Get the coordinates of all hits on the enemy board
     * @return set of coordinates
     */
    private HashSet<Coordinate> getEnemyHitCoords() {
        HashSet<Coordinate> hitCoords = new HashSet<>();
        for (Ship<Character> ship : getShipsOnBoard()) {
            for (Coordinate c : ship.getCoordinates()) {
                if (ship.wasHitAt(c)) {
                    hitCoords.add(c);
                }
            }
        }
        return hitCoords;
    }


    /**
     * Pick a ship to move for the special action
     * @return ship to move, or null if no suitable ship found
     */
    private Ship<Character> pickMoveShip() {
        Ship<Character> best = null;
        int bestHp = Integer.MAX_VALUE;
        int bestSize = Integer.MAX_VALUE;

        for (Ship<Character> ship : getShipsOnBoard()) {
            if (ship.isSunk()) {
                continue;
            }
            int hp = countSize(ship) - countHits(ship);
            if (hp != 1) {
                continue;
            }
            int size = countSize(ship);
            if (hp < bestHp || size < bestSize) {
                best = ship;
                bestHp = hp;
                bestSize = size;
            }
        }
        return best;
    }


    /**
     * Score based on how many coordinates are not adjacent to known enemy hits
     * @param candidate the ship
     * @param enemyHitCoords the coordinates of known enemy hits
     * @return the move score
     */
    private int moveScore(Ship<Character> candidate, HashSet<Coordinate> enemyHitCoords) {
        int score = 0;
        for (Coordinate c : candidate.getCoordinates()) {
            boolean adjacent = false;
            for (Coordinate hit : enemyHitCoords) {
                int dist = Math.abs(c.getRow() - hit.getRow()) + Math.abs(c.getColumn() - hit.getColumn());
                if (dist <= 1) {
                    adjacent = true;
                    break;
                }
            }
            if (!adjacent) {
                score++;
            }
        }
        return score;
    }

    /**
     * Only consider ships with 1 hp left, and smaller ships
     * @return true if a move was made, false otherwise
     */
    private boolean tryMoveAction() {
        if (movesRemaining <= 0 || currentMode != AIMode.SEARCH) {
            return false;
        }

        Ship<Character> oldShip = pickMoveShip();
        if (oldShip == null) {
            return false;
        }

        Function<Placement, Ship<Character>> createFn = shipCreationFns.get(oldShip.getName());
        if (createFn == null) {
            return false;
        }

        HashSet<Coordinate> enemyHitCoords = getEnemyHitCoords();
        ArrayList<Boolean> hitPattern = captureHit(oldShip);

        theBoard.removeShip(oldShip);

        Placement bestPlacement = null;
        int bestScore = Integer.MIN_VALUE;
        char[] orientations = getOrientations(oldShip.getName());

        for (int r = 0; r < theBoard.getHeight(); r++) {
            for (int c = 0; c < theBoard.getWidth(); c++) {
                for (char orientation : orientations) {
                    try {
                        Placement p = new Placement(new Coordinate(r, c), orientation);
                        Ship<Character> candidate = createFn.apply(p);
                        String err = theBoard.tryAddShip(candidate);
                        if (err == null) {
                            int score = moveScore(candidate, enemyHitCoords);
                            if (score > bestScore) {
                                bestScore = score;
                                bestPlacement = p;
                            }
                            theBoard.removeShip(candidate);
                        }
                    }
                    catch (IllegalArgumentException e) {
                        // out
                    }
                }
            }
        }

        if (bestPlacement == null) {
            theBoard.tryAddShip(oldShip);
            return false;
        }

        Ship<Character> movedShip = createFn.apply(bestPlacement);
        theBoard.tryAddShip(movedShip);

        applyHit(movedShip, hitPattern);
        movesRemaining--;
        out.println("Player " + name + " used a special action.");
        return true;
    }

    private ArrayList<Placement> collectValidPlacements(String shipName) {
        Function<Placement, Ship<Character>> createFn = shipCreationFns.get(shipName);
        if (createFn == null) {
            throw new IllegalStateException("No ship factory registered for " + shipName + ".");
        }
        char[] orientations = getOrientations(shipName);
        ArrayList<Placement> validPlacements = new ArrayList<>();

        for (int r = 0; r < theBoard.getHeight(); r++) {
            for (int c = 0; c < theBoard.getWidth(); c++) {
                Coordinate where = new Coordinate(r, c);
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
        return validPlacements;
    }

    private PlacementSearchStep chooseNextShipForPlacement(List<String> remainingShips) {
        ArrayList<String> candidates = new ArrayList<>(new LinkedHashSet<>(remainingShips));
        Collections.shuffle(candidates, rng);

        String bestShip = null;
        ArrayList<Placement> bestPlacements = null;
        int bestCount = Integer.MAX_VALUE;
        int bestSize = Integer.MIN_VALUE;

        for (String shipName : candidates) {
            ArrayList<Placement> placements = collectValidPlacements(shipName);
            int placementCount = placements.size();
            int shipSize = getShipSize(shipName);

            if (bestShip == null
                    || placementCount < bestCount
                    || (placementCount == bestCount && shipSize > bestSize)) {
                bestShip = shipName;
                bestPlacements = placements;
                bestCount = placementCount;
                bestSize = shipSize;
            }
        }

        if (bestShip == null || bestPlacements == null) {
            return null;
        }

        Collections.shuffle(bestPlacements, rng);
        return new PlacementSearchStep(bestShip, bestPlacements);
    }

    private boolean placeShipsWithBacktracking(ArrayList<String> remainingShips) {
        if (remainingShips.isEmpty()) {
            return true;
        }

        PlacementSearchStep step = chooseNextShipForPlacement(remainingShips);
        if (step == null || step.placements.isEmpty()) {
            return false;
        }

        Function<Placement, Ship<Character>> createFn = shipCreationFns.get(step.shipName);
        ArrayList<String> nextShips = new ArrayList<>(remainingShips);
        nextShips.remove(step.shipName);

        for (Placement placement : step.placements) {
            Ship<Character> ship = createFn.apply(placement);
            if (theBoard.tryAddShip(ship) != null) {
                continue;
            }
            if (placeShipsWithBacktracking(nextShips)) {
                return true;
            }
            theBoard.removeShip(ship);
        }
        return false;
    }

    /**
     * Enqueue a coordinate to the target queue if it is valid
     * @param coord the coordinate to enqueue
     * @param enemyBoard the enemy board
     * @param front if true, add to the front of the queue, otherwise add to the back
     */
    private void enqueueValid(Coordinate coord, Board<Character> enemyBoard, boolean front) {
        if (!isInBounds(coord, enemyBoard) || firedShots.contains(coord) || targetQueue.contains(coord)) {
            return;
        }
        if (front) {
            targetQueue.addFirst(coord);
        }
        else {
            targetQueue.addLast(coord);
        }
    }

    /**
     * Add the adjacent coordinates of a hit to the target queue
     * @param hit the coordinate of the hit
     * @param enemyBoard the enemy board
     */
    private void addAdjacentTargets(Coordinate hit, Board<Character> enemyBoard) {
        int[][] directions = new int[][]{{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        for (int[] d : directions) {
            Coordinate adj = new Coordinate(hit.getRow() + d[0], hit.getColumn() + d[1]);
            enqueueValid(adj, enemyBoard, false);
        }
    }

    /**
     * Check if all adjacent coordinates of the given hits have been explored
     * @param hits the list of hit coordinates
     * @param enemyBoard the enemy board
     * @return true if all adjacent coordinates have been fired at, false otherwise
     */
    private boolean checkIfAdjacentExplored(ArrayList<Coordinate> hits, Board<Character> enemyBoard) {
        int[][] dirs = new int[][]{{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
        for (Coordinate hit : hits) {
            for (int[] d : dirs) {
                Coordinate adj = new Coordinate(hit.getRow() + d[0], hit.getColumn() + d[1]);
                if (isInBounds(adj, enemyBoard) && !firedShots.contains(adj)) {
                    return false;
                }
            }
        }
        return true;
    }

    /**
     * If there are multiple hits, check if they are collinear and enqueue next targets
     * @param hits the list of hit coordinates
     * @param enemyBoard the enemy board
     */
    private void collinearTargets(ArrayList<Coordinate> hits, Board<Character> enemyBoard) {
        boolean sameRow = true;
        boolean sameCol = true;
        Coordinate first = hits.get(0);
        int r = first.getRow();
        int c = first.getColumn();

        int minRow = r;
        int maxRow = r;
        int minCol = c;
        int maxCol = c;

        for (Coordinate h : hits) {
            if (h.getRow() != r) {
                sameRow = false;
            }
            if (h.getColumn() != c) {
                sameCol = false;
            }
            minRow = Math.min(minRow, h.getRow());
            maxRow = Math.max(maxRow, h.getRow());
            minCol = Math.min(minCol, h.getColumn());
            maxCol = Math.max(maxCol, h.getColumn());
        }

        if (sameRow) {
            enqueueValid(new Coordinate(r, minCol - 1), enemyBoard, true);
            enqueueValid(new Coordinate(r, maxCol + 1), enemyBoard, true);
            return;
        }
        if (sameCol) {
            enqueueValid(new Coordinate(minRow - 1, c), enemyBoard, true);
            enqueueValid(new Coordinate(maxRow + 1, c), enemyBoard, true);
            return;
        }

        for (Coordinate h : hits) {
            addAdjacentTargets(h, enemyBoard);
        }
    }
    /**
     * Regenerate the target queue based on current active hits
     * If there is only one hit, add its adjacent coordinates
     * If there are multiple hits, check if they are collinear
     * @param enemyBoard the enemy board
     */
    private void regenerateTargetQueue(Board<Character> enemyBoard) {
        targetQueue.clear();
        for (ArrayList<Coordinate> hits : activeHits.values()) {
            if (hits.isEmpty()) {
                continue;
            }
            if (hits.size() == 1) {
                addAdjacentTargets(hits.get(0), enemyBoard);
            }
            else {
                collinearTargets(hits, enemyBoard);
            }
        }
    }

    /**
     * Pick the next shot to fire in target mode
     * First try the existing target queue
     * If there are active hits, regenerate the target queue based on them
     * @param enemyBoard the enemy board
     * @return the coordinate of the next shot to fire
     */
    private Coordinate pickTargetModeShot(Board<Character> enemyBoard) {
        while (!targetQueue.isEmpty()) {
            Coordinate next = targetQueue.pollFirst();
            if (!firedShots.contains(next) && isInBounds(next, enemyBoard)) {
                return next;
            }
        }

        if (!activeHits.isEmpty()) {
            regenerateTargetQueue(enemyBoard);
            while (!targetQueue.isEmpty()) {
                return targetQueue.pollFirst();
            }
        }

        currentMode = AIMode.SEARCH;
        return pickSearchModeShot(enemyBoard);
    }

    /**
     * Remove a sunk ship from active hits, add its hit coordinates to confirmed sunk coords
     * update sunk counts and remaining ship sizes, clear target queue, and update mode
     * @param sunkShip the ship that was sunk
     * @param enemyBoard the enemy board
     */
    private void handleShipSunk(Ship<Character> sunkShip, Board<Character> enemyBoard) {
        ArrayList<Coordinate> hits = activeHits.remove(sunkShip);
        if (hits != null) {
            sunkCoords.addAll(hits);
        }

        String shipName = sunkShip.getName();
        sunkCounts.merge(shipName, 1, Integer::sum);
        remainingShipSizes.remove(Integer.valueOf(getShipSize(shipName)));

        targetQueue.clear();
        if (activeHits.isEmpty()) {
            currentMode = AIMode.SEARCH;
        }
        else {
            currentMode = AIMode.TARGET;
            regenerateTargetQueue(enemyBoard);
        }
    }

    /**
     * Process the result of firing at a target coordinate
     * If it was a hit, update active hits and check if the ship is sunk
     * If it was a miss and target mode, check if we need to remove any active hits
     * @param target the coordinate that was fired
     * @param hitShip the ship that was hit, or null if it was a miss
     * @param enemyBoard the enemy board
     */
    private void processFire(Coordinate target, Ship<Character> hitShip, Board<Character> enemyBoard) {
        if (hitShip != null) {
            consecutiveMisses = 0;
            ArrayList<Coordinate> hits = activeHits.get(hitShip);
            if (hits == null) {
                hits = new ArrayList<>();
                activeHits.put(hitShip, hits);
            }
            if (!hits.contains(target)) {
                hits.add(target);
            }
            if (hitShip.isSunk()) {
                handleShipSunk(hitShip, enemyBoard);
            }
            else {
                currentMode = AIMode.TARGET;
                regenerateTargetQueue(enemyBoard);
            }
            return;
        }
        consecutiveMisses++;
        if (currentMode == AIMode.TARGET) {
            // If we missed, check if any active hits are now fully explored and can be removed
            Iterator<Map.Entry<Ship<Character>, ArrayList<Coordinate>>> it = activeHits.entrySet().iterator();
            while (it.hasNext()) {
                Map.Entry<Ship<Character>, ArrayList<Coordinate>> entry = it.next();
                if (!entry.getKey().isSunk() && checkIfAdjacentExplored(entry.getValue(), enemyBoard)) {
                    it.remove();
                }
            }

            if (activeHits.isEmpty()) {
                targetQueue.clear();
                currentMode = AIMode.SEARCH;
            }
            else {
                regenerateTargetQueue(enemyBoard);
            }
        }
    }


    /**
     * Determine if the computer player should use sonar
     * based on remaining uses, current mode, consecutive misses, remaining ship sizes, and enemy board size
     * @param enemyBoard the enemy board
     * @return true if the computer player should use sonar, false otherwise
     */
    private boolean shouldUseSonar(Board<Character> enemyBoard) {
        return sonarRemaining > 0
                && currentMode == AIMode.SEARCH
                && consecutiveMisses >= 8
                && remainingShipSizes.size() <= 4
                && enemyBoard.getHeight() > 0
                && enemyBoard.getWidth() > 0;
    }

    /**
     * Use probability map to choose the best center coordinate for sonar scan
     * @param enemyBoard the enemy board to check against
     * @return the best center coordinate for sonar scan
     */
    private Coordinate chooseSonarCenter(Board<Character> enemyBoard) {
        int[][] prob = computeProbabilityMap(enemyBoard);
        Coordinate best = null;
        int bestSum = -1;

        for (int r = 0; r < enemyBoard.getHeight(); r++) {
            for (int c = 0; c < enemyBoard.getWidth(); c++) {
                Coordinate center = new Coordinate(r, c);
                int sum = 0;
                int unfired = 0;
                for (int nr = center.getRow() - 3; nr <= center.getRow() + 3; nr++) {
                    for (int nc = center.getColumn() - 3; nc <= center.getColumn() + 3; nc++) {
                        if (abs(nr-center.getRow()) + abs(nc-center.getColumn()) > 3) {
                            continue;
                        }
                        if (nr < 0 || nr >= enemyBoard.getHeight() || nc < 0 || nc >= enemyBoard.getWidth()) {
                            continue;
                        }
                        Coordinate cord = new Coordinate(nr, nc);
                        if (!firedShots.contains(cord)) {
                            unfired++;
                            sum += prob[nr][nc];
                        }
                    }
                }

                if (unfired > 5 && sum > bestSum) {
                    bestSum = sum;
                    best = center;
                }
            }
        }
        return best;
    }

    /**
     * Process the result of using sonar at a center coordinate
     * @param center the center coordinate of the sonar scan
     * @param enemyBoard the enemy board
     */
    private void processSonar(Coordinate center, Board<Character> enemyBoard) {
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
        out.println("Player " + name + " used a special action");
        LOGGER.fine("Player " + name + " used sonar at " + toStringCord(center) + ".");
        LOGGER.fine("Submarines occupy " + submarines + " squares");
        LOGGER.fine("Destroyers occupy " + destroyers + " squares");
        LOGGER.fine("Battleships occupy " + battleships + " squares");
        LOGGER.fine("Carriers occupy " + carriers + " squares");

        // if no ships detected, add all squares in the area to sonar zero zones to avoid firing there in the future
        int total = submarines + destroyers + battleships + carriers;
        if (total == 0) {
            for (int r = center.getRow() - 3; r <= center.getRow() + 3; r++) {
                for (int c = center.getColumn() - 3; c <= center.getColumn() + 3; c++) {
                    if (abs(r-center.getRow()) + abs(c-center.getColumn()) > 3) {
                        continue;
                    }
                    if (r < 0 || r >= enemyBoard.getHeight() || c < 0 || c >= enemyBoard.getWidth()) {
                        continue;
                    }
                    Coordinate coord = new Coordinate(r, c);
                    if (!firedShots.contains(coord)) {
                        sonarZeroZones.add(coord);
                    }
                }
            }
        }
    }

    /**
     * Handle the placement phase for this computer player
     * @throws IOException if there is an error reading input
     */
    @Override
    public void doPlacementPhase() throws IOException {
        ArrayList<String> remainingShips = new ArrayList<>(shipsToPlace);
        if (!placeShipsWithBacktracking(remainingShips)) {
            throw new IllegalStateException("Could not place all ships for computer player " + name + ".");
        }
    }


    /**
     * Convert a coordinate string (e.g. "A0", "B3", etc.)
     * @param c is the coordinate to convert
     * @return string of the coordinate
     */
    private String toStringCord(Coordinate c) {
        char r = (char) ('A' + c.getRow());
        return r + String.valueOf(c.getColumn());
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
        if (tryMoveAction()) {
            return;
        }
        if (shouldUseSonar(enemyBoard)) {
            Coordinate sonarCenter = chooseSonarCenter(enemyBoard);
            if (sonarCenter != null) {
                processSonar(sonarCenter, enemyBoard);
                return;
            }
        }

        Coordinate target;
        if (currentMode == AIMode.TARGET && !activeHits.isEmpty()) {
            target = pickTargetModeShot(enemyBoard);
        }
        else {
            currentMode = AIMode.SEARCH;
            target = pickSearchModeShot(enemyBoard);
        }

        if (target == null) {
            return;
        }

        firedShots.add(target);
        Ship<Character> hitShip = enemyBoard.fireAt(target);
        if (hitShip == null) {
            out.println("Player " + name + " missed at " + toStringCord(target) + "!");
        }
        else {
            out.println("Player " + name + " hit your " + hitShip.getName().toLowerCase()
                    + " at " + toStringCord(target) + "!");
        }

        processFire(target, hitShip, enemyBoard);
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

    ArrayDeque<Coordinate> getTargetQueueForTest() {
        return targetQueue;
    }

    HashMap<Ship<Character>, ArrayList<Coordinate>> getActiveHitsForTest() {
        return activeHits;
    }

    AIMode getCurrentModeForTest() {
        return currentMode;
    }

    void debugEnqueueValid(Coordinate coord, Board<Character> enemyBoard, boolean front) {
        enqueueValid(coord, enemyBoard, front);
    }

    void debugAddAdjacentTargets(Coordinate hit, Board<Character> enemyBoard) {
        addAdjacentTargets(hit, enemyBoard);
    }

    void debugCollinearTargets(ArrayList<Coordinate> hits, Board<Character> enemyBoard) {
        collinearTargets(hits, enemyBoard);
    }

    void debugRegenerateTargetQueue(Board<Character> enemyBoard) {
        regenerateTargetQueue(enemyBoard);
    }

    boolean debugCheckIfAdjacentExplored(ArrayList<Coordinate> hits, Board<Character> enemyBoard) {
        return checkIfAdjacentExplored(hits, enemyBoard);
    }

    void debugHandleShipSunk(Ship<Character> sunkShip, Board<Character> enemyBoard) {
        handleShipSunk(sunkShip, enemyBoard);
    }

    void debugProcessFire(Coordinate target, Ship<Character> hitShip, Board<Character> enemyBoard) {
        processFire(target, hitShip, enemyBoard);
    }

    boolean debugShouldUseSonar(Board<Character> enemyBoard) {
        return shouldUseSonar(enemyBoard);
    }

    Coordinate debugChooseSonarCenter(Board<Character> enemyBoard) {
        return chooseSonarCenter(enemyBoard);
    }

    void debugProcessSonar(Coordinate center, Board<Character> enemyBoard) {
        processSonar(center, enemyBoard);
    }

    Coordinate debugPickTargetModeShot(Board<Character> enemyBoard) {
        return pickTargetModeShot(enemyBoard);
    }

    Coordinate debugPickSearchModeShot(Board<Character> enemyBoard){
        return pickSearchModeShot(enemyBoard);
    }


    int debugCountHits(Ship<Character> ship) {
        return countHits(ship);
    }

    int debugCountSize(Ship<Character> ship) {
        return countSize(ship);
    }

    ArrayList<Ship<Character>> debugGetShipsOnBoard() {
        return getShipsOnBoard();
    }

    HashSet<Coordinate> debugGetEnemyHitCoords() {
        return getEnemyHitCoords();
    }

    Ship<Character> debugPickMoveShip() {
        return pickMoveShip();
    }

    int debugMoveScore(Ship<Character> candidate, HashSet<Coordinate> enemyHitCoords) {
        return moveScore(candidate, enemyHitCoords);
    }

    boolean debugTryMoveAction() {
        return tryMoveAction();
    }


    HashSet<Coordinate> getSunkCoords() {
        return sunkCoords;
    }

    HashSet<Coordinate> getSonarZeroZones() {
        return sonarZeroZones;
    }

    int getSonarRemainingForTest() {
        return sonarRemaining;
    }

    int getMovesRemainingForTest() {
        return movesRemaining;
    }

    HashSet<Coordinate> getFiredShots() {
        return firedShots;
    }

}
