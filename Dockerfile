FROM node:22-slim
RUN apt-get update && apt-get install -y --no-install-recommends chromium fonts-noto-core fonts-noto-ui-core fonts-noto-cjk && rm -rf /var/lib/apt/lists/*
ENV PUPPETEER_EXECUTABLE_PATH=/usr/bin/chromium PORT=7860
WORKDIR /app
COPY package.json .
RUN npm install --omit=dev
COPY . .
USER node
EXPOSE 7860
CMD ["node","server.mjs"]
