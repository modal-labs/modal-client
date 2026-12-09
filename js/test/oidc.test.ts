import { afterEach, expect, onTestFinished, test, vi } from "vitest";
import { mkdtemp, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import jwt from "jsonwebtoken";
import {
  createServer,
  Metadata,
  ServerError,
  Status,
  type ClientMiddleware,
} from "nice-grpc";
import { ModalClient } from "modal";
import { ModalClientDefinition } from "../proto/modal_proto/api";
import { getProfile } from "../src/config";
import { oidcTokenFetcher } from "../src/oidc";

const noopLogger = {
  debug: () => {},
  info: () => {},
  warn: () => {},
  error: () => {},
};

const ACCESS_TOKEN_TTL_S = 3600;

function accessToken(expiresInS: number): string {
  return jwt.sign(
    { exp: Math.floor(Date.now() / 1000) + expiresInS },
    "test-secret",
  );
}

type Exchange = { trustId: string; identityToken: string; headers: Metadata };

/**
 * Serves the Modal API on a local port. Each exchange gets the next of `accessTokens`, and the last
 * one repeats. Calls to `reject` fail the exchange with that error.
 */
async function startFakeServer(accessTokens: string[]) {
  const authToken = accessToken(ACCESS_TOKEN_TTL_S);
  const state = {
    exchanges: [] as Exchange[],
    reject: undefined as ServerError | undefined,
    helloHeaders: undefined as Metadata | undefined,
    authTokenHeaders: undefined as Metadata | undefined,
  };
  const impl = {
    authTokenGet: async (
      _req: unknown,
      { metadata }: { metadata: Metadata },
    ) => {
      state.authTokenHeaders = metadata;
      return { token: authToken };
    },
    clientHello: async (
      _req: unknown,
      { metadata }: { metadata: Metadata },
    ) => {
      state.helloHeaders = metadata;
      return {};
    },
    oIDCTokenExchange: async (
      req: { oidcTrustId: string; identityToken: string },
      { metadata }: { metadata: Metadata },
    ) => {
      state.exchanges.push({
        trustId: req.oidcTrustId,
        identityToken: req.identityToken,
        headers: metadata,
      });
      if (state.reject) throw state.reject;
      const i = Math.min(state.exchanges.length, accessTokens.length) - 1;
      return {
        accessToken: accessTokens[i],
        expiresInSeconds: ACCESS_TOKEN_TTL_S,
      };
    },
  };
  for (const [name, m] of Object.entries(ModalClientDefinition.methods)) {
    if (name in impl) continue;
    const unimplemented = () => {
      throw new ServerError(Status.UNIMPLEMENTED, `${name} is not faked`);
    };
    (impl as Record<string, unknown>)[name] = m.responseStream
      ? async function* () {
          yield unimplemented();
        }
      : unimplemented;
  }
  const server = createServer();
  server.add(ModalClientDefinition, impl as any);
  const port = await server.listen("127.0.0.1:0");
  onTestFinished(() => server.forceShutdown());
  return { url: `http://127.0.0.1:${port}`, state, authToken };
}

async function writeIdentityToken(contents: string): Promise<string> {
  const dir = await mkdtemp(path.join(tmpdir(), "oidc-test-"));
  const file = path.join(dir, "token");
  await writeFile(file, contents);
  return file;
}

/** Clears every credential setting, including those from the config file's profiles. */
function clearCredentialEnv() {
  // A profile that is not in the config file, so no credentials come from it.
  vi.stubEnv("MODAL_PROFILE", "oidc-test-unset");
  vi.stubEnv("MODAL_TOKEN_ID", "");
  vi.stubEnv("MODAL_TOKEN_SECRET", "");
  vi.stubEnv("MODAL_ACCESS_TOKEN", "");
  vi.stubEnv("MODAL_OAUTH_REFRESH_TOKEN", "");
  vi.stubEnv("MODAL_OAUTH_CLIENT_ID", "");
  vi.stubEnv("MODAL_OAUTH_JWT_KEY", "");
  vi.stubEnv("MODAL_OIDC_TOKEN_FILE", "");
  vi.stubEnv("MODAL_OIDC_TRUST_ID", "");
}

/** Points the client at `serverUrl` with the OIDC settings and no other credentials. */
function stubOIDCEnv(serverUrl: string, tokenFile: string) {
  clearCredentialEnv();
  vi.stubEnv("MODAL_SERVER_URL", serverUrl);
  vi.stubEnv("MODAL_OIDC_TOKEN_FILE", tokenFile);
  vi.stubEnv("MODAL_OIDC_TRUST_ID", "ot-trust");
}

afterEach(() => {
  vi.unstubAllEnvs();
});

test("OIDC: requests carry the exchanged access token", async () => {
  const token = accessToken(ACCESS_TOKEN_TTL_S);
  const server = await startFakeServer([token]);
  stubOIDCEnv(server.url, await writeIdentityToken("identity-jwt\n"));
  const client = new ModalClient({ logger: noopLogger });

  await client.cpClient.clientHello({});

  expect(server.state.helloHeaders?.get("x-modal-access-token")).toBe(token);
  expect(server.state.exchanges).toHaveLength(1);
  expect(server.state.exchanges[0].trustId).toBe("ot-trust");
  expect(server.state.exchanges[0].identityToken).toBe("identity-jwt");
});

test("OIDC: the first request also fetches the auth token", async () => {
  const token = accessToken(ACCESS_TOKEN_TTL_S);
  const server = await startFakeServer([token]);
  stubOIDCEnv(server.url, await writeIdentityToken("identity-jwt"));
  const client = new ModalClient({ logger: noopLogger });

  await client.cpClient.clientHello({});

  const { authTokenHeaders, helloHeaders, exchanges } = server.state;
  expect(authTokenHeaders?.get("x-modal-access-token")).toBe(token);
  expect(helloHeaders?.get("x-modal-access-token")).toBe(token);
  expect(helloHeaders?.get("x-modal-auth-token")).toBe(server.authToken);
  expect(exchanges).toHaveLength(1);
});

test("OIDC: the identity token exchange carries no Modal credentials", async () => {
  const server = await startFakeServer([accessToken(ACCESS_TOKEN_TTL_S)]);
  stubOIDCEnv(server.url, await writeIdentityToken("identity-jwt"));
  const client = new ModalClient({ logger: noopLogger });

  await client.cpClient.clientHello({});

  const headers = server.state.exchanges[0].headers;
  for (const name of [
    "x-modal-access-token",
    "x-modal-token-id",
    "x-modal-token-secret",
    "x-modal-refresh-token",
    "x-modal-auth-token",
  ]) {
    expect(headers.get(name), name).toBeUndefined();
  }
  expect(headers.get("x-modal-client-type")).toBeDefined();
});

test("OIDC: the identity token exchange skips custom middleware", async () => {
  const server = await startFakeServer([accessToken(ACCESS_TOKEN_TTL_S)]);
  stubOIDCEnv(server.url, await writeIdentityToken("identity-jwt"));
  const paths: string[] = [];
  const recordPath: ClientMiddleware = async function* (call, options) {
    paths.push(call.method.path);
    return yield* call.next(call.request, options);
  };
  const client = new ModalClient({
    logger: noopLogger,
    grpcMiddleware: [recordPath],
  });

  await client.cpClient.clientHello({});

  expect(paths).toContain("/modal.client.ModalClient/ClientHello");
  expect(paths).not.toContain("/modal.client.ModalClient/OIDCTokenExchange");
});

test("OIDC: renewal reads the identity token file again", async () => {
  const valid = accessToken(ACCESS_TOKEN_TTL_S);
  // Tokens from the first requests are already expired, so the next request renews them. The
  // renewal after the file changes gets the valid one.
  const expired = jwt.sign({ exp: Math.floor(Date.now() / 1000) - 10 }, "s");
  const server = await startFakeServer([expired, expired, valid]);
  const file = await writeIdentityToken("identity-1");
  stubOIDCEnv(server.url, file);
  const client = new ModalClient({ logger: noopLogger });

  await client.cpClient.clientHello({});
  await writeFile(file, "identity-2");
  await client.cpClient.clientHello({});

  const identities = server.state.exchanges.map((e) => e.identityToken);
  expect(identities[0]).toBe("identity-1");
  expect(identities.at(-1)).toBe("identity-2");
  expect(server.state.helloHeaders?.get("x-modal-access-token")).toBe(valid);
});

test("OIDC: a rejected renewal keeps the cached access token", async () => {
  const expired = jwt.sign({ exp: Math.floor(Date.now() / 1000) - 10 }, "s");
  const server = await startFakeServer([expired]);
  stubOIDCEnv(server.url, await writeIdentityToken("identity-jwt"));
  const client = new ModalClient({ logger: noopLogger });
  await client.cpClient.clientHello({});
  const exchangesBefore = server.state.exchanges.length;

  server.state.reject = new ServerError(
    Status.UNAUTHENTICATED,
    "The identity token was not accepted for this OIDC trust.",
  );
  await client.cpClient.clientHello({});

  expect(server.state.exchanges.length).toBeGreaterThan(exchangesBefore);
  expect(server.state.helloHeaders?.get("x-modal-access-token")).toBe(expired);
});

test("OIDC: a rejected identity token with no cached token is UNAUTHENTICATED", async () => {
  const server = await startFakeServer([accessToken(ACCESS_TOKEN_TTL_S)]);
  server.state.reject = new ServerError(
    Status.PERMISSION_DENIED,
    "The identity token was not accepted for this OIDC trust.",
  );
  stubOIDCEnv(server.url, await writeIdentityToken("identity-jwt"));
  const client = new ModalClient({ logger: noopLogger });

  await expect(client.cpClient.clientHello({})).rejects.toMatchObject({
    code: Status.UNAUTHENTICATED,
    details: "The identity token was not accepted for this OIDC trust.",
  });
  expect(server.state.exchanges).toHaveLength(1);
});

test("OIDC: a missing or empty identity token file is an error", async () => {
  const server = await startFakeServer([accessToken(ACCESS_TOKEN_TTL_S)]);
  const dir = await mkdtemp(path.join(tmpdir(), "oidc-test-"));

  stubOIDCEnv(server.url, path.join(dir, "missing"));
  const missing = new ModalClient({ logger: noopLogger });
  await expect(missing.cpClient.clientHello({})).rejects.toThrow(
    "Could not read the OIDC token file",
  );

  stubOIDCEnv(server.url, await writeIdentityToken(" \n"));
  const empty = new ModalClient({ logger: noopLogger });
  await expect(empty.cpClient.clientHello({})).rejects.toThrow("is empty");

  expect(server.state.exchanges).toHaveLength(0);
});

test("OIDC: a token file under the home directory is expanded", async () => {
  const home = await mkdtemp(path.join(tmpdir(), "oidc-home-"));
  await writeFile(path.join(home, "identity"), "home-identity");
  vi.stubEnv("HOME", home);
  const server = await startFakeServer([accessToken(ACCESS_TOKEN_TTL_S)]);
  stubOIDCEnv(server.url, "~/identity");
  const client = new ModalClient({ logger: noopLogger });

  await client.cpClient.clientHello({});

  expect(server.state.exchanges[0].identityToken).toBe("home-identity");
});

test("OIDC: settings come from the environment", () => {
  clearCredentialEnv();
  vi.stubEnv("MODAL_OIDC_TOKEN_FILE", "/run/identity");
  vi.stubEnv("MODAL_OIDC_TRUST_ID", "ot-env");

  const profile = getProfile("oidc-test-unset");

  expect(profile.oidcTokenFile).toBe("/run/identity");
  expect(profile.oidcTrustId).toBe("ot-env");
});

test("OIDC: the token file and trust ID must be set together", () => {
  clearCredentialEnv();
  vi.stubEnv("MODAL_OIDC_TOKEN_FILE", "/run/identity");
  vi.stubEnv("MODAL_OIDC_TRUST_ID", "");

  expect(
    () => new ModalClient({ logger: noopLogger, cpClient: {} as any }),
  ).toThrow("OIDC token file and trust ID must both be configured.");
});

test("OIDC: cannot be combined with Modal token credentials from the profile", () => {
  clearCredentialEnv();
  vi.stubEnv("MODAL_TOKEN_ID", "ak-token-id");
  vi.stubEnv("MODAL_TOKEN_SECRET", "as-token-secret");
  vi.stubEnv("MODAL_OIDC_TOKEN_FILE", "/run/identity");
  vi.stubEnv("MODAL_OIDC_TRUST_ID", "ot-trust");

  expect(
    () => new ModalClient({ logger: noopLogger, cpClient: {} as any }),
  ).toThrow("can't be combined: Modal token, OIDC.");
});

test("OIDC: explicit credentials replace profile OIDC settings", () => {
  clearCredentialEnv();
  vi.stubEnv("MODAL_OIDC_TOKEN_FILE", "/run/identity");
  vi.stubEnv("MODAL_OIDC_TRUST_ID", "ot-trust");

  const client = new ModalClient({
    accessToken: "federated-token",
    logger: noopLogger,
    cpClient: {} as any,
  });

  expect(client.profile.accessToken).toBe("federated-token");
  expect(client.profile.oidcTokenFile).toBeUndefined();
  expect(client.profile.oidcTrustId).toBeUndefined();
});

test("OIDC: connecting to the server is bounded by the exchange timeout", async () => {
  const connect = vi.fn(async (_timeoutMs: number) => {
    throw new Error("no connection");
  });
  const fetch = oidcTokenFetcher(
    await writeIdentityToken("identity-jwt"),
    "ot-trust",
    connect,
  );

  await expect(fetch({ retries: 0, timeoutMs: 1234 })).rejects.toThrow(
    "no connection",
  );

  expect(connect).toHaveBeenCalledWith(1234);
});
