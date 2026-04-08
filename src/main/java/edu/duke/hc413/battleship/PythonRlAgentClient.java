package edu.duke.hc413.battleship;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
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
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

@Component
public class PythonRlAgentClient {
    private static final Logger LOGGER = LoggerFactory.getLogger(PythonRlAgentClient.class);
    private static final String READY_SIGNAL = "READY";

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
        public float[][] sonarSub;
        public float[][] sonarDes;
        public float[][] sonarBat;
        public float[][] sonarCar;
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
                float[][] sonarSub,
                float[][] sonarDes,
                float[][] sonarBat,
                float[][] sonarCar,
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
            this.sonarSub = sonarSub;
            this.sonarDes = sonarDes;
            this.sonarBat = sonarBat;
            this.sonarCar = sonarCar;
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
    private final String mode;
    private final int mcSamples;
    private final String repoId;
    private final String filename;
    private final String modelPath;
    private final Path scriptPath;
    private final Path workingDirectory;
    private final long startupTimeoutMs;
    private final long predictionTimeoutMs;
    private final long retryCooldownMs;
    private final ExecutorService ioExecutor;
    private final Object processLock = new Object();
    private Process process;
    private BufferedWriter processInput;
    private BufferedReader processOutput;
    private CompletableFuture<Void> startupFuture;
    private long retryAfterEpochMs;
    private String lastFailureMessage;

    public PythonRlAgentClient(
            ObjectMapper objectMapper,
            @Value("${battleship.rl.python-command:python3}") String pythonCommand,
            @Value("${battleship.rl.mode:mc}") String mode,
            @Value("${battleship.rl.mc-samples:2000}") int mcSamples,
            @Value("${battleship.rl.repo-id:Hanks1234/battleship-ppo-phase3}") String repoId,
            @Value("${battleship.rl.filename:final_model.zip}") String filename,
            @Value("${battleship.rl.model-path:}") String modelPath,
            @Value("${battleship.rl.script-path:rl/serving/predict_action.py}") String scriptPath,
            @Value("${battleship.rl.startup-timeout-ms:1500}") long startupTimeoutMs,
            @Value("${battleship.rl.prediction-timeout-ms:4000}") long predictionTimeoutMs,
            @Value("${battleship.rl.retry-cooldown-ms:30000}") long retryCooldownMs
    ) {
        this.objectMapper = objectMapper;
        this.pythonCommand = pythonCommand;
        this.mode = mode;
        this.mcSamples = mcSamples;
        this.repoId = repoId;
        this.filename = filename;
        this.modelPath = modelPath == null ? "" : modelPath.trim();
        this.workingDirectory = Paths.get(System.getProperty("user.dir")).toAbsolutePath();
        this.scriptPath = this.workingDirectory.resolve(scriptPath).normalize();
        this.startupTimeoutMs = startupTimeoutMs;
        this.predictionTimeoutMs = predictionTimeoutMs;
        this.retryCooldownMs = retryCooldownMs;
        this.ioExecutor = Executors.newSingleThreadExecutor(new ThreadFactory() {
            @Override
            public Thread newThread(Runnable runnable) {
                Thread thread = new Thread(runnable, "battleship-rl-io");
                thread.setDaemon(true);
                return thread;
            }
        });
    }

    public PredictionResponse predict(PredictionRequest request) throws IOException {
        awaitReady(startupTimeoutMs);
        synchronized (processLock) {
            try {
                processInput.write(objectMapper.writeValueAsString(request));
                processInput.newLine();
                processInput.flush();

                String responseLine = readLineWithTimeout(predictionTimeoutMs);
                if (responseLine == null) {
                    throw new IOException("RL predictor process closed unexpectedly");
                }
                PredictionResponse response = objectMapper.readValue(responseLine, PredictionResponse.class);
                if (response.error != null && !response.error.isBlank()) {
                    throw new IOException(response.error);
                }
                return response;
            } catch (IOException e) {
                registerFailureLocked("RL prediction failed", e);
                throw e;
            }
        }
    }

    public void warmUp(long timeoutMs) throws IOException {
        awaitReady(timeoutMs);
    }

    private void awaitReady(long timeoutMs) throws IOException {
        CompletableFuture<Void> future = ensureStarted();
        try {
            future.get(timeoutMs, TimeUnit.MILLISECONDS);
        } catch (TimeoutException e) {
            throw new IOException("RL predictor is still warming up", e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted while waiting for RL predictor readiness", e);
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof IOException) {
                throw (IOException) cause;
            }
            throw new IOException("Failed to initialize RL predictor", cause);
        }
    }

    private CompletableFuture<Void> ensureStarted() throws IOException {
        synchronized (processLock) {
            if (process != null && process.isAlive() && startupFuture != null) {
                return startupFuture;
            }
            if (System.currentTimeMillis() < retryAfterEpochMs) {
                String reason = lastFailureMessage == null ? "recent startup failure" : lastFailureMessage;
                throw new IOException("RL predictor temporarily disabled: " + reason);
            }

            List<String> command = new ArrayList<>();
            command.add(pythonCommand);
            command.add(scriptPath.toString());
            command.add("--stdio");
            command.add("--mode");
            command.add(mode);
            if ("mc".equals(mode)) {
                command.add("--mc-samples");
                command.add(String.valueOf(mcSamples));
            } else {
                command.add("--repo-id");
                command.add(repoId);
                command.add("--filename");
                command.add(filename);
                if (!modelPath.isBlank()) {
                    command.add("--model-path");
                    command.add(modelPath);
                }
            }

            ProcessBuilder processBuilder = new ProcessBuilder(command);
            processBuilder.directory(workingDirectory.toFile());
            processBuilder.redirectError(ProcessBuilder.Redirect.INHERIT);
            process = processBuilder.start();
            processInput = new BufferedWriter(new OutputStreamWriter(process.getOutputStream()));
            processOutput = new BufferedReader(new InputStreamReader(process.getInputStream()));
            retryAfterEpochMs = 0L;
            lastFailureMessage = null;

            Process currentProcess = process;
            BufferedReader currentOutput = processOutput;
            startupFuture = CompletableFuture.runAsync(() -> waitForReadySignal(currentProcess, currentOutput), ioExecutor);
            LOGGER.info(
                    "Started RL predictor process using {} with model {}",
                    pythonCommand,
                    modelPath.isBlank() ? repoId + "/" + filename : modelPath
            );
            return startupFuture;
        }
    }

    private void waitForReadySignal(Process expectedProcess, BufferedReader expectedOutput) {
        try {
            String startupLine = expectedOutput.readLine();
            if (startupLine == null) {
                throw new IOException("RL predictor exited before reporting readiness");
            }
            if (!READY_SIGNAL.equals(startupLine)) {
                throw new IOException("Unexpected RL predictor startup output: " + startupLine);
            }
            synchronized (processLock) {
                if (process == expectedProcess) {
                    LOGGER.info("RL predictor is ready");
                }
            }
        } catch (IOException e) {
            synchronized (processLock) {
                if (process == expectedProcess) {
                    registerFailureLocked("RL predictor startup failed", e);
                }
            }
            throw new CompletionException(e);
        }
    }

    private String readLineWithTimeout(long timeoutMs) throws IOException {
        Future<String> readTask = ioExecutor.submit(() -> processOutput.readLine());
        try {
            return readTask.get(timeoutMs, TimeUnit.MILLISECONDS);
        } catch (TimeoutException e) {
            readTask.cancel(true);
            throw new IOException("RL predictor timed out after " + timeoutMs + " ms", e);
        } catch (InterruptedException e) {
            readTask.cancel(true);
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted while waiting for RL predictor response", e);
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof IOException) {
                throw (IOException) cause;
            }
            throw new IOException("Failed to read RL predictor response", cause);
        }
    }

    private void registerFailureLocked(String context, Exception error) {
        lastFailureMessage = context + ": " + error.getMessage();
        retryAfterEpochMs = System.currentTimeMillis() + retryCooldownMs;
        LOGGER.warn("{}; disabling RL predictor for {} ms", lastFailureMessage, retryCooldownMs, error);
        closeProcessLocked();
    }

    private void closeProcessLocked() {
        startupFuture = null;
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
