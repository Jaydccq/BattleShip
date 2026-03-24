FROM gradle:8.12-jdk21 AS build
WORKDIR /app
COPY build.gradle settings.gradle gradle.properties gradlew gradlew.bat /app/
COPY gradle /app/gradle
COPY src /app/src
RUN gradle bootJar --no-daemon

FROM eclipse-temurin:21-jre-jammy
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/battleship-rl

ENV PATH="/opt/battleship-rl/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf-home \
    XDG_CACHE_HOME=/tmp/xdg-cache \
    MPLCONFIGDIR=/tmp/matplotlib

COPY rl/requirements-serving.txt /tmp/requirements-serving.txt
RUN pip install --upgrade pip \
    && pip install -r /tmp/requirements-serving.txt

COPY --from=build /app/build/libs/ece651-sp25-hc413-battleship.jar /app/app.jar
COPY rl/battleship_env /app/rl/battleship_env
COPY rl/serving /app/rl/serving
COPY rl/training /app/rl/training

EXPOSE 8080
CMD ["java", "-jar", "/app/app.jar"]
