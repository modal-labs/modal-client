import {
  ClientMiddlewareCall,
  CallOptions,
  ClientError,
  createChannel,
  createServer,
  Metadata,
  ServerError,
  Status,
  type CallContext,
} from "nice-grpc";
import { ModalClient, type Logger } from "modal";
import {
  ModalClientDefinition,
  RPCRetryPolicy,
  RPCStatus,
} from "../proto/modal_proto/api";
import { Any } from "../proto/google/protobuf/any";
import { connectivityState, ServerCredentials } from "@grpc/grpc-js";
import { connectFirst } from "../src/client";
import { blobDownload, blobUpload } from "../src/blob";
import { sandboxEgressCAFileEnv } from "../src/tls";
import { execFileSync } from "node:child_process";
import { generateKeyPairSync } from "node:crypto";
import { once } from "node:events";
import {
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { createServer as createHttpServer } from "node:http";
import {
  createServer as createHttpsServer,
  globalAgent as globalHttpsAgent,
} from "node:https";
import net from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import jwt from "jsonwebtoken";
import { afterEach, expect, onTestFinished, test, vi } from "vitest";

test("adds extra CA file and directory trust for gRPC and blobs", async () => {
  const dir = mkdtempSync(join(tmpdir(), "modal-extra-ca-"));
  onTestFinished(() => rmSync(dir, { recursive: true, force: true }));
  const certPath = join(dir, "ca.pem");
  const keyPath = join(dir, "key.pem");
  execFileSync(
    "openssl",
    [
      "req",
      "-new",
      "-x509",
      "-newkey",
      "rsa:2048",
      "-nodes",
      "-days",
      "1",
      "-subj",
      "/CN=localhost",
      "-addext",
      "subjectAltName=IP:127.0.0.1",
      "-keyout",
      keyPath,
      "-out",
      certPath,
    ],
    { stdio: "ignore" },
  );
  const hash = execFileSync(
    "openssl",
    ["x509", "-in", certPath, "-subject_hash", "-noout"],
    { encoding: "utf8" },
  ).trim();
  symlinkSync("ca.pem", join(dir, `${hash}.0`));
  const cert = readFileSync(certPath);
  const key = readFileSync(keyPath);
  const http = createHttpsServer({ cert, key }, async (req, res) => {
    if (req.method === "PUT") {
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      const uploaded = Buffer.concat(chunks).toString();
      res.writeHead(uploaded === "blob contents" ? 204 : 400).end();
    } else {
      res.end("blob contents");
    }
  });
  await once(http.listen(0, "127.0.0.1"), "listening");
  onTestFinished(() => {
    http.closeAllConnections();
    http.close();
  });
  const httpPort = (http.address() as net.AddressInfo).port;
  let httpURL = `https://127.0.0.1:${httpPort}`;
  const server = createServer();
  server.add(
    {
      ...ModalClientDefinition,
      methods: {
        authTokenGet: ModalClientDefinition.methods.authTokenGet,
        blobGet: ModalClientDefinition.methods.blobGet,
        blobCreate: ModalClientDefinition.methods.blobCreate,
      },
    },
    {
      authTokenGet: async () => ({ token: "token" }),
      blobGet: async () => ({ downloadUrl: httpURL }),
      blobCreate: async () => ({ uploadUrl: httpURL, blobId: "bl-local" }),
    },
  );
  const port = await server.listen(
    "127.0.0.1:0",
    ServerCredentials.createSsl(null, [{ private_key: key, cert_chain: cert }]),
  );
  onTestFinished(() => server.forceShutdown());

  const logger = { ...noopLogger, warn: vi.fn() };
  vi.stubEnv("MODAL_SERVER_URL", `https://127.0.0.1:${port}`);
  const connect = (Client = ModalClient) =>
    new Client({
      accessToken: "test-token",
      logger,
      maxRetries: 0,
    });
  vi.stubEnv("MODAL_EXTRA_CA_CERT_FILE", "");
  vi.stubEnv("MODAL_EXTRA_CA_CERT_DIR", "");
  vi.stubEnv(sandboxEgressCAFileEnv, "");
  await expect(
    connect().cpClient.blobGet({ blobId: "bl-local" }),
  ).rejects.toThrow(/self.signed certificate/i);
  vi.stubEnv("MODAL_EXTRA_CA_CERT_FILE", join(dir, "missing"));
  await expect(
    connect().cpClient.blobGet({ blobId: "bl-local" }),
  ).rejects.toThrow(/self.signed certificate/i);
  expect(logger.warn).toHaveBeenCalledWith(
    "Ignoring MODAL_EXTRA_CA_CERT_FILE",
    "path",
    join(dir, "missing"),
    "error",
    expect.any(Error),
  );

  for (const [file, directory] of [
    [certPath, ""],
    ["", dir],
    [certPath, dir],
  ]) {
    vi.stubEnv("MODAL_EXTRA_CA_CERT_FILE", file);
    vi.stubEnv("MODAL_EXTRA_CA_CERT_DIR", directory);
    const client = connect();
    try {
      const data = await blobDownload(
        client.cpClient,
        client.profile,
        "bl-local",
      );
      expect(Buffer.from(data).toString()).toBe("blob contents");
      await expect(
        blobUpload(client.cpClient, client.profile, data),
      ).resolves.toBe("bl-local");
    } finally {
      client.close();
    }
  }
  vi.stubEnv("MODAL_EXTRA_CA_CERT_FILE", "");
  vi.stubEnv("MODAL_EXTRA_CA_CERT_DIR", "");
  vi.stubEnv(sandboxEgressCAFileEnv, certPath);
  const sandboxClient = connect();
  try {
    const data = await blobDownload(
      sandboxClient.cpClient,
      sandboxClient.profile,
      "bl-local",
    );
    expect(Buffer.from(data).toString()).toBe("blob contents");
  } finally {
    sandboxClient.close();
  }
  vi.stubEnv(sandboxEgressCAFileEnv, "");
  const configPath = join(dir, "modal.toml");
  writeFileSync(
    configPath,
    `[trusted]\nextra_ca_cert_file = ${JSON.stringify(certPath)}\nextra_ca_cert_dir = ${JSON.stringify(dir)}\n`,
  );
  vi.stubEnv("MODAL_CONFIG_PATH", configPath);
  vi.stubEnv("MODAL_EXTRA_CA_CERT_FILE", undefined);
  vi.stubEnv("MODAL_EXTRA_CA_CERT_DIR", undefined);
  vi.resetModules();
  const { ModalClient: ProfileClient } = await import("../src/client");
  vi.stubEnv("MODAL_PROFILE", "trusted");
  const trustedClient = connect(ProfileClient);
  vi.stubEnv("MODAL_PROFILE", "other");
  const otherClient = connect(ProfileClient);
  try {
    const data = await blobDownload(
      trustedClient.cpClient,
      trustedClient.profile,
      "bl-local",
    );
    expect(Buffer.from(data).toString()).toBe("blob contents");
    await expect(
      blobUpload(trustedClient.cpClient, trustedClient.profile, data),
    ).resolves.toBe("bl-local");
    await expect(
      otherClient.cpClient.blobGet({ blobId: "bl-local" }),
    ).rejects.toThrow(/self.signed certificate/i);
  } finally {
    trustedClient.close();
    otherClient.close();
    vi.resetModules();
  }

  if (!process.versions.deno && !process.versions.bun) {
    const proxy = createHttpServer();
    const connectTargets: string[] = [];
    const sockets = new Set<net.Socket>();
    proxy.on("connect", (req, socket) => {
      connectTargets.push(req.url!);
      const upstream = net.connect(httpPort, "127.0.0.1", () => {
        socket.write("HTTP/1.1 200 Connection Established\r\n\r\n");
        upstream.pipe(socket).pipe(upstream);
      });
      sockets.add(upstream);
      socket.on("close", () => upstream.destroy());
    });
    await once(proxy.listen(0, "127.0.0.1"), "listening");
    const proxyPort = (proxy.address() as net.AddressInfo).port;
    const proxyOptions = globalHttpsAgent.options as {
      proxyEnv?: NodeJS.ProcessEnv;
    };
    const savedProxyEnv = proxyOptions.proxyEnv;
    proxyOptions.proxyEnv = { HTTPS_PROXY: `http://127.0.0.1:${proxyPort}` };
    httpURL = "https://127.0.0.1:1";
    vi.stubEnv("MODAL_EXTRA_CA_CERT_FILE", certPath);
    const client = connect();
    try {
      const data = await blobDownload(
        client.cpClient,
        client.profile,
        "bl-local",
      );
      expect(Buffer.from(data).toString()).toBe("blob contents");
      await expect(
        blobUpload(client.cpClient, client.profile, data),
      ).resolves.toBe("bl-local");
      expect(connectTargets).toEqual(["127.0.0.1:1", "127.0.0.1:1"]);
    } finally {
      client.close();
      proxyOptions.proxyEnv = savedProxyEnv;
      for (const socket of sockets) socket.destroy();
      proxy.close();
    }
  }
}, 20_000);

// --- helpers for RPCRetryPolicy tests ---

const noopLogger: Logger = {
  debug: () => {},
  info: () => {},
  warn: () => {},
  error: () => {},
};

const testJwtKeyPair = generateKeyPairSync("rsa", { modulusLength: 2048 });
const testJwtKeyPem = testJwtKeyPair.privateKey
  .export({ type: "pkcs8", format: "pem" })
  .toString();
const testJwtPublicKeyPem = testJwtKeyPair.publicKey.export({
  type: "spki",
  format: "pem",
});

test("authMiddleware sends OAuth credentials without token credentials", async () => {
  const client = new ModalClient({
    oauthRefreshToken: "refresh-token",
    oauthClientId: "oc-client-id",
    oauthJwtKey: testJwtKeyPem,
    logger: noopLogger,
    cpClient: {} as any,
  });
  // authMiddleware takes the profile of a single server, not a list of fallbacks.
  const middleware = (client as any).authMiddleware({
    ...client.profile,
    serverUrl: "https://api.modal.com:443",
  });
  let metadata: Metadata | undefined;
  const call = makeMockCall(async function* (
    _request: unknown,
    options: CallOptions,
  ) {
    metadata = options.metadata as Metadata;
    yield {};
  });
  call.method.path = "/modal.client.ModalClient/AuthTokenGet";

  for await (const _ of middleware(call, {})) {
    // Drain the unary response.
  }

  expect(metadata?.get("x-modal-refresh-token")).toBe("refresh-token");
  expect(metadata?.get("x-modal-oauth-client-id")).toBe("oc-client-id");
  expect(metadata?.get("x-modal-oauth-client-assertion")).toBeDefined();
  expect(metadata?.get("x-modal-token-id")).toBeUndefined();
  expect(metadata?.get("x-modal-token-secret")).toBeUndefined();
});

test("authMiddleware sends a client assertion", async () => {
  const client = new ModalClient({
    oauthRefreshToken: "refresh-token",
    oauthClientId: "oc-client-id",
    oauthJwtKey: testJwtKeyPem,
    logger: noopLogger,
    cpClient: {} as any,
  });
  // authMiddleware takes the profile of a single server, not a list of fallbacks.
  const middleware = (client as any).authMiddleware({
    ...client.profile,
    serverUrl: "https://api.modal.com:443",
  });
  let metadata: Metadata | undefined;
  const call = makeMockCall(async function* (
    _request: unknown,
    options: CallOptions,
  ) {
    metadata = options.metadata as Metadata;
    yield {};
  });
  call.method.path = "/modal.client.ModalClient/AuthTokenGet";

  for await (const _ of middleware(call, {})) {
    // Drain the unary response.
  }

  expect(metadata?.get("x-modal-refresh-token")).toBe("refresh-token");
  expect(metadata?.get("x-modal-oauth-client-id")).toBe("oc-client-id");
  const assertion = metadata?.get("x-modal-oauth-client-assertion");
  expect(assertion).toBeDefined();
  expect(
    jwt.verify(assertion!, testJwtPublicKeyPem, {
      algorithms: ["RS256"],
      audience: "modal-server",
      issuer: "oc-client-id",
    }),
  ).toBeTruthy();
});

test("ModalClient rejects a malformed OAuth JWT key", () => {
  expect(
    () =>
      new ModalClient({
        oauthRefreshToken: "refresh-token",
        oauthClientId: "oc-client-id",
        oauthJwtKey: "not-a-key",
        logger: noopLogger,
        cpClient: {} as any,
      }),
  ).toThrow("must be an unencrypted RSA private key");
});

test.each([
  [{ oauthRefreshToken: "refresh-token" }, "must all be configured"],
  [
    {
      oauthRefreshToken: "",
      oauthClientId: "oc-client-id",
      oauthJwtKey: testJwtKeyPem,
    },
    "must all be configured",
  ],
  [
    {
      tokenId: "ak-token-id",
      tokenSecret: "as-token-secret",
      oauthRefreshToken: "refresh-token",
      oauthClientId: "oc-client-id",
      oauthJwtKey: testJwtKeyPem,
    },
    "can't be combined: Modal token, OAuth.",
  ],
  [
    { tokenId: "ak-token-id", accessToken: "federated-token" },
    "can't be combined: Modal token, access token.",
  ],
])(
  "ModalClient rejects invalid credential configuration",
  (params, message) => {
    expect(
      () =>
        new ModalClient({ ...params, logger: noopLogger, cpClient: {} as any }),
    ).toThrow(message);
  },
);

test("authMiddleware sends an access token without other credentials", async () => {
  const client = new ModalClient({
    accessToken: "federated-token",
    logger: noopLogger,
    cpClient: {} as any,
  });
  const middleware = (client as any).authMiddleware({
    ...client.profile,
    serverUrl: "https://api.modal.com:443",
  });
  let metadata: Metadata | undefined;
  const call = makeMockCall(async function* (
    _request: unknown,
    options: CallOptions,
  ) {
    metadata = options.metadata as Metadata;
    yield {};
  });
  call.method.path = "/modal.client.ModalClient/AuthTokenGet";

  for await (const _ of middleware(call, {})) {
    // Drain the unary response.
  }

  expect(metadata?.get("x-modal-access-token")).toBe("federated-token");
  expect(metadata?.get("x-modal-token-id")).toBeUndefined();
  expect(metadata?.get("x-modal-token-secret")).toBeUndefined();
  expect(metadata?.get("x-modal-refresh-token")).toBeUndefined();
});

test("explicit access token replaces profile credentials", () => {
  vi.stubEnv("MODAL_TOKEN_ID", "ak-from-env");
  vi.stubEnv("MODAL_TOKEN_SECRET", "as-from-env");

  try {
    const client = new ModalClient({
      accessToken: "federated-token",
      logger: noopLogger,
      cpClient: {} as any,
    });
    expect(client.profile.accessToken).toBe("federated-token");
    expect(client.profile.tokenId).toBeUndefined();
    expect(client.profile.tokenSecret).toBeUndefined();
  } finally {
    vi.unstubAllEnvs();
  }
});

test("ModalClient rejects an empty access token", () => {
  expect(
    () =>
      new ModalClient({
        accessToken: "",
        logger: noopLogger,
        cpClient: {} as any,
      }),
  ).toThrow("Access token must be provided");
});

test("explicit OAuth credentials do not backfill from the profile", () => {
  vi.stubEnv("MODAL_OAUTH_REFRESH_TOKEN", "profile-refresh-token");
  vi.stubEnv("MODAL_OAUTH_CLIENT_ID", "profile-client-id");
  vi.stubEnv("MODAL_OAUTH_JWT_KEY", testJwtKeyPem);

  try {
    expect(
      () =>
        new ModalClient({
          oauthRefreshToken: "explicit-refresh-token",
          logger: noopLogger,
          cpClient: {} as any,
        }),
    ).toThrow("must all be configured");
  } finally {
    vi.unstubAllEnvs();
  }
});

/** Encode a grpc-status-details-bin trailer carrying an RPCRetryPolicy. */
function buildThrottleTrailer(retryAfterSecs: number): Buffer {
  const retryPolicyBytes = RPCRetryPolicy.encode(
    RPCRetryPolicy.fromPartial({ retryAfterSecs }),
  ).finish();
  const statusBytes = RPCStatus.encode(
    RPCStatus.fromPartial({
      code: 8, // RESOURCE_EXHAUSTED
      message: "server throttled",
      details: [
        Any.fromPartial({
          typeUrl: "type.googleapis.com/modal.client.RPCRetryPolicy",
          value: retryPolicyBytes,
        }),
      ],
    }),
  ).finish();
  return Buffer.from(statusBytes);
}

type MockCallResult = {
  /** The call object to pass to the middleware. */
  call: ReturnType<typeof makeMockCall>;
  getCallCount: () => number;
  getLastMetadata: () => Metadata | undefined;
};

/** Build a mock ClientMiddlewareCall whose next() throws throttle errors N times then succeeds. */
function makeThrottlingMockCall(
  retryAfterSecs: number,
  throttleTimes: number,
): MockCallResult {
  let callCount = 0;
  let lastMetadata: Metadata | undefined;
  const trailerBytes = buildThrottleTrailer(retryAfterSecs);

  const call = makeMockCall(async function* (
    _request: unknown,
    options: CallOptions,
  ) {
    callCount++;
    lastMetadata = options.metadata as Metadata;
    if (callCount <= throttleTimes) {
      const trailer = new Metadata({
        "grpc-status-details-bin": trailerBytes,
      });
      options.onTrailer?.(trailer);
      throw new ClientError(
        "/modal.client.ModalClient/AppGetOrCreate",
        Status.RESOURCE_EXHAUSTED,
        "server throttled",
      );
    }
    yield { appId: "ok" };
  });

  return {
    call,
    getCallCount: () => callCount,
    getLastMetadata: () => lastMetadata,
  };
}

function makeMockCall(
  nextFn: (req: unknown, opts: CallOptions) => AsyncGenerator<any>,
): any {
  return {
    method: {
      path: "/modal.client.ModalClient/AppGetOrCreate",
      requestStream: false,
      responseStream: false,
    },
    request: {},
    requestStream: false,
    responseStream: false,
    next: nextFn,
  };
}

// --- RPCRetryPolicy tests ---

test("retryMiddleware: server-driven retries via RPCRetryPolicy succeed", async () => {
  const client = new ModalClient({
    tokenId: "test",
    tokenSecret: "test",
    logger: noopLogger,
  });
  const middleware = (client as any).retryMiddleware();

  const { call, getCallCount, getLastMetadata } = makeThrottlingMockCall(
    0.01,
    3,
  );

  // Drain the async generator (unary call yields exactly one response value).
  for await (const _ of middleware(call, {})) {
    // intentionally empty
  }

  expect(getCallCount()).toBe(4); // 3 throttle failures + 1 success

  const md = getLastMetadata()!;
  // Server-driven retries are tracked separately; client attempt stays at 0.
  expect(md.get("x-throttle-retry-attempt")).toBe("3");
  expect(md.get("x-retry-attempt")).toBe("0");
  // x-throttle-retry-delay is set once throttleRetries > 0.
  expect(md.get("x-throttle-retry-delay")).toBeTruthy();
  // x-retry-delay is only set when attempt > 0.
  expect(md.get("x-retry-delay")).toBeUndefined();
});

test("retryMiddleware: server-driven retries do not count against client retry limit", async () => {
  const client = new ModalClient({
    tokenId: "test",
    tokenSecret: "test",
    logger: noopLogger,
  });
  const middleware = (client as any).retryMiddleware();

  // One throttle retry followed by repeated UNAVAILABLE errors that exhaust the client limit.
  let callCount = 0;
  const trailerBytes = buildThrottleTrailer(0.01);
  // eslint-disable-next-line require-yield
  const call = makeMockCall(async function* (_req: unknown, opts: CallOptions) {
    callCount++;
    if (callCount === 1) {
      const trailer = new Metadata({ "grpc-status-details-bin": trailerBytes });
      opts.onTrailer?.(trailer);
      throw new ClientError(
        "/modal.client.ModalClient/AppGetOrCreate",
        Status.RESOURCE_EXHAUSTED,
        "throttled",
      );
    }
    throw new ClientError(
      "/modal.client.ModalClient/AppGetOrCreate",
      Status.UNAVAILABLE,
      "unavailable",
    );
  });

  await expect(
    (async () => {
      for await (const _ of middleware(call, { retries: 3, baseDelay: 1 })) {
        // intentionally empty
      }
    })(),
  ).rejects.toBeInstanceOf(ClientError);

  // 1 throttle + 4 client attempts (0 through 3) = 5 total calls.
  expect(callCount).toBe(5);
});

test("retryMiddleware: server-driven retry is cancelled when signal aborts", async () => {
  const client = new ModalClient({
    tokenId: "test",
    tokenSecret: "test",
    logger: noopLogger,
  });
  const middleware = (client as any).retryMiddleware();

  const controller = new AbortController();
  let callCount = 0;
  const trailerBytes = buildThrottleTrailer(60); // long delay

  // eslint-disable-next-line require-yield
  const call = makeMockCall(async function* (_req: unknown, opts: CallOptions) {
    callCount++;
    controller.abort(); // abort before the sleep can run
    const trailer = new Metadata({ "grpc-status-details-bin": trailerBytes });
    opts.onTrailer?.(trailer);
    throw new ClientError(
      "/modal.client.ModalClient/AppGetOrCreate",
      Status.RESOURCE_EXHAUSTED,
      "throttled",
    );
  });

  await expect(
    (async () => {
      for await (const _ of middleware(call, { signal: controller.signal })) {
        // intentionally empty
      }
    })(),
  ).rejects.toBeDefined();

  expect(callCount).toBe(1); // aborted during sleep, no second attempt
});

test("retryMiddleware: server-driven retry emits a warning log", async () => {
  const warnSpy = vi.fn();
  const logger: Logger = { ...noopLogger, warn: warnSpy };
  const client = new ModalClient({
    tokenId: "test",
    tokenSecret: "test",
    logger,
  });
  const middleware = (client as any).retryMiddleware();

  const { call } = makeThrottlingMockCall(0.01, 2);

  for await (const _ of middleware(call, {})) {
    // intentionally empty
  }

  expect(warnSpy).toHaveBeenCalledWith(
    "Server requested retry delay. Retrying...",
    "status",
    Status.RESOURCE_EXHAUSTED,
    "message",
    "server throttled",
    "method",
    "/modal.client.ModalClient/AppGetOrCreate",
  );
});

// --- maxThrottleWaitSecs tests ---

afterEach(() => vi.unstubAllEnvs());

test("retryMiddleware: maxThrottleWaitSecs exceeded by server delay throws immediately", async () => {
  const client = new ModalClient({
    tokenId: "test",
    tokenSecret: "test",
    logger: noopLogger,
    maxThrottleWaitSecs: 5,
  });
  const middleware = (client as any).retryMiddleware();

  // Server requests a 60-second delay; maxThrottleWaitSecs is 5 seconds.
  const { call, getCallCount } = makeThrottlingMockCall(60, 3);

  await expect(
    (async () => {
      for await (const _ of middleware(call, {})) {
        // intentionally empty
      }
    })(),
  ).rejects.toBeInstanceOf(ClientError);

  // Should fail on first attempt: 0 elapsed + 60s delay >= 5s limit.
  expect(getCallCount()).toBe(1);
});

test("retryMiddleware: maxThrottleWaitSecs allows retries that stay within limit", async () => {
  const client = new ModalClient({
    tokenId: "test",
    tokenSecret: "test",
    logger: noopLogger,
    maxThrottleWaitSecs: 60,
  });
  const middleware = (client as any).retryMiddleware();

  // Server requests 0.01s delay; maxThrottleWaitSecs is 60 seconds — plenty of room.
  const { call, getCallCount } = makeThrottlingMockCall(0.01, 2);

  for await (const _ of middleware(call, {})) {
    // intentionally empty
  }

  // 2 throttle failures + 1 success = 3 total calls.
  expect(getCallCount()).toBe(3);
});

test("retryMiddleware: maxThrottleWaitSecs=0 env var disables server-directed retries", async () => {
  const client = new ModalClient({
    tokenId: "test",
    tokenSecret: "test",
    logger: noopLogger,
    maxThrottleWaitSecs: 0,
  });
  const middleware = (client as any).retryMiddleware();

  const { call, getCallCount } = makeThrottlingMockCall(0.01, 3);

  await expect(
    (async () => {
      for await (const _ of middleware(call, {})) {
        // intentionally empty
      }
    })(),
  ).rejects.toBeInstanceOf(ClientError);

  expect(getCallCount()).toBe(1);
});

test("retryMiddleware: server-directed retries work by default", async () => {
  const client = new ModalClient({
    tokenId: "test",
    tokenSecret: "test",
    logger: noopLogger,
  });
  const middleware = (client as any).retryMiddleware();

  const { call, getCallCount } = makeThrottlingMockCall(0.01, 2);

  for await (const _ of middleware(call, {})) {
    // intentionally empty
  }

  // 2 throttle failures + 1 success = 3 total calls.
  expect(getCallCount()).toBe(3);
});

test("retryMiddleware: MODAL_MAX_THROTTLE_WAIT='' allows server-directed retries", async () => {
  vi.stubEnv("MODAL_MAX_THROTTLE_WAIT", "");

  const client = new ModalClient({
    tokenId: "test",
    tokenSecret: "test",
    logger: noopLogger,
  });
  const middleware = (client as any).retryMiddleware();

  const { call, getCallCount } = makeThrottlingMockCall(0.01, 2);

  for await (const _ of middleware(call, {})) {
    // intentionally empty
  }

  // 2 throttle failures + 1 success = 3 total calls.
  expect(getCallCount()).toBe(3);
});

test("retryMiddleware: MODAL_MAX_THROTTLE_WAIT=invalid allows server-directed retries", async () => {
  vi.stubEnv("MODAL_MAX_THROTTLE_WAIT", "not-a-number");

  const client = new ModalClient({
    tokenId: "test",
    tokenSecret: "test",
    logger: noopLogger,
  });
  const middleware = (client as any).retryMiddleware();

  const { call, getCallCount } = makeThrottlingMockCall(0.01, 2);

  for await (const _ of middleware(call, {})) {
    // intentionally empty
  }

  // 2 throttle failures + 1 success = 3 total calls.
  expect(getCallCount()).toBe(3);
});

test("ModalClient config has higher precedence", async () => {
  vi.stubEnv("MODAL_MAX_THROTTLE_WAIT", "30");

  const client = new ModalClient({
    tokenId: "test",
    tokenSecret: "test",
    logger: noopLogger,
    maxThrottleWaitSecs: 10,
  });

  expect(client.profile.maxThrottleWaitSecs).toBe(10);
});

// --- existing test ---

test("ModalClient with custom middleware", async () => {
  let firstCalled = false;
  let secondCalled = false;
  let firstMethod = "";
  let secondMethod = "";

  const firstMiddleware = async function* <Request, Response>(
    call: ClientMiddlewareCall<Request, Response>,
    options: CallOptions,
  ) {
    firstCalled = true;
    firstMethod = call.method.path;
    return yield* call.next(call.request, options);
  };

  const secondMiddleware = async function* <Request, Response>(
    call: ClientMiddlewareCall<Request, Response>,
    options: CallOptions,
  ) {
    secondCalled = true;
    secondMethod = call.method.path;
    return yield* call.next(call.request, options);
  };

  const mc = new ModalClient({
    grpcMiddleware: [firstMiddleware, secondMiddleware],
  });

  try {
    await mc.functions.fromName("libmodal-test-support", "non-existent");
  } catch (_err) {
    // Don't care about success here, just need the RPC to be made
  } finally {
    mc.close();
  }

  expect(firstCalled).toBe(true);
  expect(firstMethod).toContain("ModalClient/");
  expect(secondCalled).toBe(true);
  expect(secondMethod).toContain("ModalClient/");
});

test("authMiddleware: injects the endpoint hostname as x-modal-host", async () => {
  const client = new ModalClient({
    tokenId: "test",
    tokenSecret: "test",
    logger: noopLogger,
  });
  const middleware = (client as any).authMiddleware({
    ...client.profile,
    serverUrl: "https://api.modal.com:443",
  });

  let metadata: Metadata | undefined;
  // Use AuthTokenGet so the middleware skips the auth token fetch, which would hit the network.
  const call = makeMockCall(async function* (
    _request: unknown,
    options: CallOptions,
  ) {
    metadata = options.metadata as Metadata;
    yield { token: "" };
  });
  call.method.path = "/modal.client.ModalClient/AuthTokenGet";

  for await (const _ of middleware(call, {})) {
    // intentionally empty
  }
  client.close();

  expect(metadata!.get("x-modal-host")).toBe("api.modal.com");
});

// --- server URL fallback tests ---

/** Head start each server URL gets over the next one, as the client sets it. */
const FALLBACK_STAGGER_MS = 3_000;

/** A URL that refuses connections: nothing listens on port 1. */
const REFUSED_URL = "http://127.0.0.1:1";

/**
 * Serves the Modal API on a local port and records the x-modal-host header of every call. Calls
 * other than AuthTokenGet fail with PERMISSION_DENIED, which the client does not retry.
 */
async function startFakeServer() {
  const hosts: string[] = [];
  const deny = async (_: unknown, { metadata }: CallContext) => {
    hosts.push(metadata.get("x-modal-host") ?? "");
    throw new ServerError(Status.PERMISSION_DENIED, "fake server");
  };
  async function* denyStream(req: unknown, ctx: CallContext) {
    yield await deny(req, ctx);
  }
  const impl: Record<string, unknown> = {
    authTokenGet: async () => ({ token: "token" }),
  };
  for (const [name, m] of Object.entries(ModalClientDefinition.methods)) {
    impl[name] ??= m.responseStream ? denyStream : deny;
  }
  const server = createServer();
  server.add(ModalClientDefinition, impl as any);
  const port = await server.listen("127.0.0.1:0");
  onTestFinished(() => server.forceShutdown());
  return { url: `http://127.0.0.1:${port}`, hosts };
}

/** Returns a URL on a local port that accepts TCP connections but never responds. */
async function blackholeUrl() {
  const sockets: net.Socket[] = [];
  const server = net.createServer((socket) => sockets.push(socket));
  await once(server.listen(0, "127.0.0.1"), "listening");
  onTestFinished(() => {
    sockets.forEach((socket) => socket.destroy());
    server.close();
  });
  return `http://127.0.0.1:${(server.address() as net.AddressInfo).port}`;
}

/** `url`, on 127.0.0.1, under the host name "localhost" instead. */
const localhostUrl = (url: string) => url.replace("127.0.0.1", "localhost");

/** Creates a client for the given server URLs. */
function clientFor(...urls: string[]) {
  vi.stubEnv("MODAL_SERVER_URL", urls.join(","));
  const creds = { tokenId: "ak-test", tokenSecret: "as-test" };
  return new ModalClient({ ...creds, logger: noopLogger });
}

/** Makes a request through `client` that a fake server rejects. */
const request = (client: ModalClient) =>
  expect(client.secrets.fromName("x")).rejects.toThrow("fake server");

const drain = async (stream: AsyncIterable<unknown>) => {
  for await (const _ of stream);
};

const unreachablePrimaries = {
  "connection refused": async () => REFUSED_URL,
  "DNS failure": async () => "http://modal-test-host.invalid:443",
  "TLS to a plaintext server": async () =>
    (await startFakeServer()).url.replace("http:", "https:"),
  blackholed: blackholeUrl,
};

for (const [name, primary] of Object.entries(unreachablePrimaries)) {
  test(`server URL fallback: fails over when primary has ${name}`, async () => {
    const secondary = await startFakeServer();
    const start = Date.now();
    await request(clientFor(await primary(), localhostUrl(secondary.url)));
    // Only a silent primary makes the secondary wait out its stagger.
    const waited = Date.now() - start >= FALLBACK_STAGGER_MS;
    expect(waited).toBe(name === "blackholed");
    expect(new Set(secondary.hosts)).toEqual(new Set(["localhost"]));
  });
}

test("server URL fallback: prefers primary when reachable", async () => {
  const primary = await startFakeServer();
  const secondary = await startFakeServer();
  // Whitespace around the separator is ignored.
  await request(clientFor(primary.url, ` ${localhostUrl(secondary.url)}`));
  expect(new Set(primary.hosts)).toEqual(new Set(["127.0.0.1"]));
  expect(secondary.hosts).toEqual([]);
});

test("server URL fallback: uses the third URL when the first two fail", async () => {
  const third = await startFakeServer();
  await request(clientFor(REFUSED_URL, REFUSED_URL, third.url));
  expect(third.hosts).not.toEqual([]);
});

test("server URL fallback: reuses the winning connection for later requests", async () => {
  const secondary = await startFakeServer();
  const client = clientFor(REFUSED_URL, secondary.url);
  await request(client);
  const start = Date.now();
  await request(client);
  expect(Date.now() - start).toBeLessThan(FALLBACK_STAGGER_MS);
  expect(secondary.hosts).toHaveLength(2);
});

test("server URL fallback: streaming calls go to the winner", async () => {
  const secondary = await startFakeServer();
  const client = clientFor(REFUSED_URL, secondary.url);
  const logs = client.cpClient.appGetLogs({ appId: "ap-test" });
  await expect(drain(logs)).rejects.toThrow("fake server");
  expect(secondary.hosts).toHaveLength(1);
});

test("server URL fallback: timeoutMs bounds the wait for a connection", async () => {
  const blackhole = await blackholeUrl();
  const client = clientFor(blackhole, blackhole);
  const call = client.cpClient.appGetOrCreate({}, { timeoutMs: 200 });
  await expect(call).rejects.toMatchObject({
    code: Status.DEADLINE_EXCEEDED,
    path: "/modal.client.ModalClient/AppGetOrCreate",
    details: "Timed out after 200ms",
  });
});

test("server URL fallback: an aborted signal ends the wait for a connection", async () => {
  const blackhole = await blackholeUrl();
  const client = clientFor(blackhole, blackhole);
  const signal = AbortSignal.timeout(200);
  const call = client.cpClient.appGetOrCreate({}, { signal });
  expect(await call.catch((err) => err)).toBe(signal.reason);
  // A signal that is already aborted ends a streaming call's wait right away.
  const logs = client.cpClient.appGetLogs({}, { signal });
  expect(await drain(logs).catch((err) => err)).toBe(signal.reason);
});

test("server URL fallback: a timed-out call leaves the race running for later calls", async () => {
  const secondary = await startFakeServer();
  const client = clientFor(await blackholeUrl(), secondary.url);
  const call = client.cpClient.appGetOrCreate({}, { timeoutMs: 200 });
  await expect(call).rejects.toThrow("Timed out after 200ms");
  // The second call waits out the rest of the race the first one started.
  await request(client);
  expect(secondary.hosts).toHaveLength(1);
});

test("connectFirst: rejects and closes every channel when none becomes ready", async () => {
  const channels = [createChannel(REFUSED_URL), createChannel(REFUSED_URL)];
  await expect(connectFirst(channels, 500)).rejects.toThrow(AggregateError);
  const states = channels.map((c) => c.getConnectivityState(false));
  expect(states).toEqual([
    connectivityState.SHUTDOWN,
    connectivityState.SHUTDOWN,
  ]);
});
