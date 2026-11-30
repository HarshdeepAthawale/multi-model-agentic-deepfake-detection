import { Container } from "@cloudflare/containers";

export class MLContainer extends Container {
  defaultPort = 5000;
  // Keep alive longer — model loading takes ~30s on cold start
  sleepAfter = "30m";
  enableInternet = true;
  pingEndpoint = "/health";
}

export default {
  async fetch(request, env) {
    const container = env.ML_SERVICE.getByName("sentinel-ml");
    await container.startAndWaitForPorts();
    return container.fetch(request);
  },
};
