package edu.duke.hc413.battleship;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

@Component
public class PythonRlAgentClient {
    public static class Cell {
        public int row;
        public int col;

        public Cell() {
        }

        public Cell(int row, int col) {
            this.row = row;
            this.col = col;
        }
    }

    public static class ShipState {
        public String name;
        public List<Cell> coordinates;
        public List<Cell> hitCoordinates;

        public ShipState() {
        }

        public ShipState(String name, List<Cell> coordinates, List<Cell> hitCoordinates) {
            this.name = name;
            this.coordinates = coordinates;
            this.hitCoordinates = hitCoordinates;
        }
    }

    public static class PredictionRequest {
        public int boardWidth;
        public int boardHeight;
        public List<ShipState> ships;
        public List<Cell> enemyHits;
        public List<Cell> enemyMisses;
        public float[][] sonarScanned;
        public float[][] sonarDensity;
        public int sonarRemaining;
        public int totalSonars;
        public boolean deterministic;

        public PredictionRequest() {
        }

        public PredictionRequest(
                int boardWidth,
                int boardHeight,
                List<ShipState> ships,
                List<Cell> enemyHits,
                List<Cell> enemyMisses,
                float[][] sonarScanned,
                float[][] sonarDensity,
                int sonarRemaining,
                int totalSonars,
                boolean deterministic
        ) {
            this.boardWidth = boardWidth;
            this.boardHeight = boardHeight;
            this.ships = ships;
            this.enemyHits = enemyHits;
            this.enemyMisses = enemyMisses;
            this.sonarScanned = sonarScanned;
            this.sonarDensity = sonarDensity;
            this.sonarRemaining = sonarRemaining;
            this.totalSonars = totalSonars;
            this.deterministic = deterministic;
        }
    }

    public static class PredictionResponse {
        public String actionType;
        public int row;
        public int col;
        public String error;

        public PredictionResponse() {
        }

        public PredictionResponse(String actionType, int row, int col, String error) {
            this.actionType = actionType;
            this.row = row;
            this.col = col;
            this.error = error;
        }
    }

    private final ObjectMapper objectMapper;
    private final String pythonCommand;
    private final String repoId;
    private final String filename;
    private final String modelPath;
    private final Path scriptPath;
    private final Path workingDirectory;
    private Process process;
    private BufferedWriter processInput;
    private BufferedReader processOutput;

    public PythonRlAgentClient(
            ObjectMapper objectMapper,
            @Value("${battleship.rl.python-command:python3}") String pythonCommand,
            @Value("${battleship.rl.repo-id:Hanks1234/battleship-ppo-phase3}") String repoId,
            @Value("${battleship.rl.filename:final_model.zip}") String filename,
            @Value("${battleship.rl.model-path:}") String modelPath,
            @Value("${battleship.rl.script-path:rl/serving/predict_action.py}") String scriptPath
    ) {
        this.objectMapper = objectMapper;
        this.pythonCommand = pythonCommand;
        this.repoId = repoId;
        this.filename = filename;
        this.modelPath = modelPath == null ? "" : modelPath.trim();
        this.workingDirectory = Paths.get(System.getProperty("user.dir")).toAbsolutePath();
        this.scriptPath = this.workingDirectory.resolve(scriptPath).normalize();
    }

    public synchronized PredictionResponse predict(PredictionRequest request) throws IOException {
        ensureStarted();
        try {
            processInput.write(objectMapper.writeValueAsString(request));
            processInput.newLine();
            processInput.flush();

            String responseLine = processOutput.readLine();
            if (responseLine == null) {
                closeQuietly();
                throw new IOException("RL predictor process closed unexpectedly");
            }
            PredictionResponse response = objectMapper.readValue(responseLine, PredictionResponse.class);
            if (response.error != null && !response.error.isBlank()) {
                throw new IOException(response.error);
            }
            return response;
        } catch (IOException e) {
            closeQuietly();
            throw e;
        }
    }

    private void ensureStarted() throws IOException {
        if (process != null && process.isAlive()) {
            return;
        }

        List<String> command = new ArrayList<>();
        command.add(pythonCommand);
        command.add(scriptPath.toString());
        command.add("--stdio");
        command.add("--repo-id");
        command.add(repoId);
        command.add("--filename");
        command.add(filename);
        if (!modelPath.isBlank()) {
            command.add("--model-path");
            command.add(modelPath);
        }

        ProcessBuilder processBuilder = new ProcessBuilder(command);
        processBuilder.directory(workingDirectory.toFile());
        processBuilder.redirectError(ProcessBuilder.Redirect.INHERIT);
        process = processBuilder.start();
        processInput = new BufferedWriter(new OutputStreamWriter(process.getOutputStream()));
        processOutput = new BufferedReader(new InputStreamReader(process.getInputStream()));
    }

    private void closeQuietly() {
        if (processInput != null) {
            try {
                processInput.close();
            } catch (IOException ignored) {
            }
        }
        if (processOutput != null) {
            try {
                processOutput.close();
            } catch (IOException ignored) {
            }
        }
        if (process != null) {
            process.destroy();
        }
        process = null;
        processInput = null;
        processOutput = null;
    }
}
