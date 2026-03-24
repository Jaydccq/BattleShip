FROM gradle:8.12-jdk21 AS build
WORKDIR /app
COPY build.gradle settings.gradle gradle.properties gradlew gradlew.bat /app/
COPY gradle /app/gradle
COPY src /app/src
RUN gradle bootJar --no-daemon

FROM eclipse-temurin:21-jre-jammy
WORKDIR /app

ARG BATTLESHIP_HF_REPO_ID=Hanks1234/battleship-ppo-phase3
ARG BATTLESHIP_HF_FILENAME=final_model.zip

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/battleship-rl

ENV PATH="/opt/battleship-rl/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf-home \
    XDG_CACHE_HOME=/tmp/xdg-cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    BATTLESHIP_RL_MODEL_PATH=/opt/battleship-models/final_model.zip

COPY rl/requirements-serving.txt /tmp/requirements-serving.txt
RUN pip install --upgrade pip \
    && pip install -r /tmp/requirements-serving.txt

RUN mkdir -p /opt/battleship-models \
    && python -c "import shutil; from huggingface_hub import hf_hub_download; path = hf_hub_download(repo_id='${BATTLESHIP_HF_REPO_ID}', filename='${BATTLESHIP_HF_FILENAME}'); shutil.copy(path, '/opt/battleship-models/final_model.zip')"

COPY --from=build /app/build/libs/ece651-sp25-hc413-battleship.jar /app/app.jar
COPY rl/battleship_env /app/rl/battleship_env
COPY rl/serving /app/rl/serving
COPY rl/training /app/rl/training

EXPOSE 8080
CMD ["java", "-jar", "/app/app.jar"]
