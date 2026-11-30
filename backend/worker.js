import { Container } from "@cloudflare/containers";

export class BackendContainer extends Container {
  defaultPort = 3001;
  sleepAfter = "1h";
  enableInternet = true;
  pingEndpoint = "/health";
}

export default {
  async fetch(request, env) {
    const container = env.BACKEND.getByName("sentinel-backend");
    await container.startAndWaitForPorts();
    return container.fetch(request);
  },
};
