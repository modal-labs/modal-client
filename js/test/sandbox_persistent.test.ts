import { afterEach, expect, test, vi } from "vitest";
import {
  AlreadyExistsError,
  App,
  ClientClosedError,
  ConflictError,
  ExecutionError,
  ExperimentalOutboundPolicy,
  Image,
  InvalidError,
  OutboundPolicy,
  OutboundRoute,
  RemoteError,
  Sandbox,
  SandboxPaused,
  SandboxTerminatedError,
  SnapshotCreationError,
  type SandboxCreateParams,
  TimeoutError,
} from "modal";
import { ClientError, Status } from "nice-grpc";
import { OidcSubjectVersion, SxSandboxInfo } from "../proto/modal_proto/api";
import {
  TaskErrorDetail,
  TaskErrorDetail_RequestProgress,
  TaskErrorDetail_TaskState,
} from "../proto/modal_proto/task_command_router";
import {
  TaskCommandError,
  TaskCommandRouterClientImpl,
} from "../src/task_command_router_client";
import {
  createMockModalClients,
  type MockGrpcClient,
} from "../test-support/grpc_mock";
import { newSandboxImpl } from "../src/sandbox_common";

const V1_SANDBOX_ID = "sb-nGEijt9WbBMlGrsPH9FOaC";
const SESSION_1 = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV";
const SESSION_2 = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAW";
const PERSISTENT_ID = "sx-z1arz3ndektsv4rrffq69g5fa";

afterEach(() => {
  vi.unstubAllEnvs();
});
function setup() {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  return {
    mc,
    mock,
    app: new App("ap-1234"),
    image: new Image(mc, "im-123", ""),
  };
}

/**
 * Register an SX lifecycle handler whose reply is written as flat fields. The
 * server returns the app ID, the most recent session, and the termination time
 * as `sandbox` on every lifecycle response, so they are moved there.
 */
function handleSx(
  mock: MockGrpcClient,
  rpc: string,
  handler: (req: any) => any,
): void {
  mock.handleUnary(rpc, async (req: any) => {
    const { appId, currentSandboxId, terminatedAt, generation, ...resp } =
      await handler(req);
    const sbId =
      currentSandboxId ?? resp.sandboxId ?? resp.lastSessionSandboxId;
    const gen =
      generation ??
      (sbId === SESSION_2 ? 2 : sbId === SESSION_1 ? 1 : sbId ? 1 : 0);
    const extra: Record<string, any> = {};
    if (
      (rpc === "/SxSandboxCreate" || rpc === "/SxSandboxResume") &&
      !resp.access &&
      !resp.waitStart &&
      !resp.waitResume &&
      sbId
    ) {
      extra.access = {
        generation: gen,
        sbId,
        taskId: `ta-${sbId}`,
        commandRouterAccess: {
          url: "https://router.modal.host",
          jwt: `jwt-${gen}`,
        },
      };
    }
    if (rpc === "/SxSandboxPause" && !resp.stopped && !resp.waitStop) {
      if (sbId) {
        extra.waitStop = { generation: gen };
      } else {
        extra.stopped = { generation: gen };
      }
    }
    return {
      ...extra,
      ...resp,
      sandbox: SxSandboxInfo.create({
        currentSessionExpired:
          rpc === "/SxSandboxPause" || resp.currentSessionExpired,
        appId: appId ?? (rpc === "/SxSandboxCreate" ? req.appId : ""),
        currentSandboxId: sbId,
        generation: gen,
        terminatedAt:
          terminatedAt ??
          (rpc === "/SxSandboxTerminate" ? new Date() : undefined),
      }),
    };
  });
}

async function createPersistent(
  params: SandboxCreateParams = {},
): Promise<{ sb: Sandbox; mock: MockGrpcClient; createReq: any }> {
  const { mc, mock, app, image } = setup();
  let createReq: any;
  handleSx(mock, "/SxSandboxCreate", (req: any) => {
    createReq = req;
    return { sxId: PERSISTENT_ID, sandboxId: SESSION_1 };
  });
  const sb = await mc.sandboxes.create(app, image, {
    experimentalPersistent: true,
    ...params,
  });
  return { sb, mock, createReq };
}

// Sidecar create is a single RPC on the current session, which makes it a
// convenient probe for the operations that follow the persistent Sandbox to its
// running session.
const SIDECAR_ID = "sb-ctr-1";

function expectSidecarCreate(
  mock: MockGrpcClient,
  sandboxId: string,
  err?: ClientError,
) {
  mock.handleUnary("/SandboxContainerCreateV2", (req: any) => {
    expect(req.sandboxId).toBe(sandboxId);
    if (err) throw err;
    return { containerId: SIDECAR_ID };
  });
}

async function createSidecar(sb: Sandbox): Promise<string> {
  const { mockClient } = createMockModalClients();
  const image = new Image(mockClient, "im-123", "");
  const sidecar = await sb.experimentalSidecars.create("worker", image);
  return sidecar.containerId;
}

test.each(["running", "paused", "terminated", "missing", "stale"])(
  "fromId persistent Sandbox: %s",
  async (state) => {
    vi.stubEnv("MODAL_SANDBOX_EXPLICIT_RESUME", "1");
    const { mc, mock } = setup();
    let calls = 0;
    handleSx(mock, "/SxSandboxGet", (req: any) => {
      calls++;
      expect(req.sxId).toBe(PERSISTENT_ID);
      if (state === "missing")
        throw new ClientError("/SxSandboxGet", Status.NOT_FOUND, "unknown");
      return {
        sxId: PERSISTENT_ID,
        currentSandboxId:
          state === "running" || state === "stale" ? SESSION_1 : undefined,
        terminatedAt: state === "terminated" ? new Date(0) : undefined,
      };
    });
    const sb = await mc.sandboxes.fromId(PERSISTENT_ID);
    expect(calls).toBe(0);
    if (state === "missing") {
      await expect(sb.poll()).rejects.toThrow("unknown");
    } else {
      expect(sb.sandboxId).toBe(PERSISTENT_ID);
      if (state === "terminated") {
        expect(await sb.poll()).not.toBeNull();
        expect(calls).toBe(1);
        expect(await sb.wait()).not.toBeNull();
        await expect(createSidecar(sb)).rejects.toThrow(SandboxTerminatedError);
        await expect(createSidecar(sb)).rejects.toThrow("has been terminated");
        await expect(sb.experimentalPause()).rejects.toThrow(
          "has been terminated",
        );
        await expect(sb.experimentalResume()).rejects.toThrow(
          "has been terminated",
        );
      } else {
        expect(await sb.poll()).toBeNull();
        expect(calls).toBe(1);
        if (state === "paused") {
          mock.assertExhausted();
          handleSx(mock, "/SxSandboxPause", () => ({}));
          await sb.experimentalPause();
        }
        if (state === "running") {
          handleSx(mock, "/SxSandboxSessionWaitStart", (req: any) => {
            expect(req.sxId).toBe(PERSISTENT_ID);
            expect(req.generation).toBe(1);
            return {
              currentSandboxId: SESSION_1,
              generation: 1,
              access: {
                generation: 1,
                sbId: SESSION_1,
                taskId: `ta-${SESSION_1}`,
                commandRouterAccess: {
                  url: "https://router.modal.host",
                  jwt: "jwt-1",
                },
              },
            };
          });
        }
        if (state !== "running") {
          if (state === "stale") {
            handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
              currentSandboxId: SESSION_1,
              generation: 1,
              access: {
                generation: 1,
                sbId: SESSION_1,
                taskId: `ta-${SESSION_1}`,
                commandRouterAccess: {
                  url: "https://router.modal.host",
                  jwt: "jwt-1",
                },
              },
            }));
            expectSidecarCreate(
              mock,
              SESSION_1,
              new ClientError(
                "/SandboxContainerCreateV2",
                Status.NOT_FOUND,
                "task gone",
              ),
            );
            handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
              generation: 1,
              stopped: { generation: 1 },
            }));
          }
          await expect(createSidecar(sb)).rejects.toThrow(SandboxPaused);
          mock.assertExhausted();
          handleSx(mock, "/SxSandboxResume", () => ({
            sandboxId: SESSION_2,
          }));
          await sb.experimentalResume();
        }
        expectSidecarCreate(mock, state === "running" ? SESSION_1 : SESSION_2);
        expect(await createSidecar(sb)).toBe(SIDECAR_ID);
      }
    }
    mock.assertExhausted();
  },
);

test("create sends an SxSandboxCreate with the session timeouts", async () => {
  const { sb, mock, createReq } = await createPersistent();

  expect(createReq.appId).toBe("ap-1234");
  expect(createReq.definition.name).toBeFalsy();
  expect(createReq.definition.timeoutSecs).toBe(3600);
  expect(createReq.definition.idleTimeoutSecs).toBe(300);
  expect(createReq.definition.drainTimeoutSecs).toBe(60);
  expect(sb.sandboxId).toBe(PERSISTENT_ID);
  handleSx(mock, "/SxSandboxGet", () => ({
    currentSandboxId: SESSION_1,
  }));
  expect(await sb.poll()).toBeNull();
  mock.assertExhausted();
});

test("create sends the name of a named persistent Sandbox", async () => {
  const { createReq } = await createPersistent({ name: "my-persistent" });
  expect(createReq.definition.name).toBe("my-persistent");
});

test("create raises AlreadyExistsError when the name is taken", async () => {
  const { mc, mock, app, image } = setup();
  mock.handleUnary("/SxSandboxCreate", () => {
    throw new ClientError(
      "/modal.client.ModalClient/SxSandboxCreate",
      Status.ALREADY_EXISTS,
      'sandbox name "my-persistent" is already in use',
    );
  });
  await expect(
    mc.sandboxes.create(app, image, {
      experimentalPersistent: true,
      name: "my-persistent",
    }),
  ).rejects.toThrow(AlreadyExistsError);
  mock.assertExhausted();
});

test("tags are set at create and read without resuming", async () => {
  const { sb, mock, createReq } = await createPersistent({
    tags: { team: "core", env: "prod" },
  });
  expect(createReq.tags).toEqual([
    { tagName: "team", tagValue: "core" },
    { tagName: "env", tagValue: "prod" },
  ]);

  mock.handleUnary("/SxSandboxGet", (req: any) => {
    expect(req.sxId).toBe(PERSISTENT_ID);
    return {
      sxId: PERSISTENT_ID,
      currentSandboxId: SESSION_1,
      sandbox: { sxId: PERSISTENT_ID, tags: createReq.tags },
    };
  });
  // No resume handler is registered, so reading the tags can't resume it.
  expect(await sb.getTags()).toEqual({ team: "core", env: "prod" });
  mock.assertExhausted();
});

test("create sends no tags by default", async () => {
  const { createReq } = await createPersistent();
  expect(createReq.tags).toEqual([]);
});

test("create sends the requested drain timeout", async () => {
  const { createReq } = await createPersistent({
    experimentalOptions: {
      drain_timeout_secs: 300,
      enable_exit_snapshot: true,
    },
  });
  expect(createReq.definition.drainTimeoutSecs).toBe(300);
  expect(createReq.definition.experimentalOptionsV2).toEqual({
    enable_exit_snapshot: "true",
  });
});

test("create sends the default drain timeout", async () => {
  const { createReq } = await createPersistent();
  expect(createReq.definition.drainTimeoutSecs).toBe(60);
});

test("create rejects a drain timeout for an ordinary Sandbox", async () => {
  const { mc, app, image } = setup();
  await expect(
    mc.sandboxes.create(app, image, {
      experimentalOptions: { drain_timeout_secs: 60 },
    }),
  ).rejects.toThrow(InvalidError);
});

test("create sends the requested session timeouts", async () => {
  const { createReq } = await createPersistent({
    experimentalOptions: {
      persistent_sandbox_session_timeout: 7200,
      persistent_sandbox_session_idle_timeout: 600,
      enable_exit_snapshot: true,
    },
  });
  expect(createReq.definition.timeoutSecs).toBe(7200);
  expect(createReq.definition.idleTimeoutSecs).toBe(600);
  expect(createReq.definition.experimentalOptionsV2).toEqual({
    enable_exit_snapshot: "true",
  });
});

test.each([
  "persistent_sandbox_session_timeout",
  "persistent_sandbox_session_idle_timeout",
])("create rejects %s for an ordinary Sandbox", async (option) => {
  const { mc, app, image } = setup();
  await expect(
    mc.sandboxes.create(app, image, {
      experimentalOptions: { [option]: 600 },
    }),
  ).rejects.toThrow(InvalidError);
});

test("create sends resume_on_connect, off by default", async () => {
  const { createReq: defaultReq } = await createPersistent();
  expect(defaultReq.definition.resumeOnConnect).toBe(false);

  const { createReq } = await createPersistent({
    encryptedPorts: [8080],
    experimentalOptions: { resume_on_connect: true },
  });
  expect(createReq.definition.resumeOnConnect).toBe(true);
  expect(createReq.definition.experimentalOptionsV2).toEqual({});
});

test("create rejects resume_on_connect for an ordinary Sandbox", async () => {
  const { mc, app, image } = setup();
  await expect(
    mc.sandboxes.create(app, image, {
      experimentalOptions: { resume_on_connect: true },
    }),
  ).rejects.toThrow(InvalidError);
});

test("create requests the v2 OIDC subject", async () => {
  // Leave includeOidcIdentityToken unset because a CloudBucketMount also gets an identity token.
  const { mock, createReq } = await createPersistent();

  expect(createReq.definition.oidcSubjectVersion).toBe(
    OidcSubjectVersion.OIDC_SUBJECT_VERSION_V2,
  );
  mock.assertExhausted();
});

test.each<[string, SandboxCreateParams]>([
  ["timeoutMs", { timeoutMs: 300_000 }],
  ["idleTimeoutMs", { idleTimeoutMs: 60_000 }],
  ["gpu", { gpu: "any" }],
  ["gpu list", { gpu: ["A10G", "T4"] }],
  ["pty", { pty: true }],
  ["env", { env: { A: "1" } }],
  ["experimentalEnableSnapshot", { experimentalEnableSnapshot: true }],
  ["a zero drain timeout", { experimentalOptions: { drain_timeout_secs: 0 } }],
  [
    "a drain timeout over 10 minutes",
    { experimentalOptions: { drain_timeout_secs: 601 } },
  ],
  [
    "a fractional drain timeout",
    { experimentalOptions: { drain_timeout_secs: 1.5 } },
  ],
  [
    "a drain timeout that isn't a number",
    { experimentalOptions: { drain_timeout_secs: "60" } },
  ],
  [
    "a zero session timeout",
    { experimentalOptions: { persistent_sandbox_session_timeout: 0 } },
  ],
  [
    "a session timeout that isn't a number",
    { experimentalOptions: { persistent_sandbox_session_timeout: "3600" } },
  ],
  [
    "a negative session idle timeout",
    { experimentalOptions: { persistent_sandbox_session_idle_timeout: -1 } },
  ],
  [
    "a fractional session idle timeout",
    { experimentalOptions: { persistent_sandbox_session_idle_timeout: 1.5 } },
  ],
  [
    "a resume_on_connect that isn't a boolean",
    { experimentalOptions: { resume_on_connect: "true" } },
  ],
])("create rejects %s for persistent Sandboxes", async (_name, params) => {
  const { mc, app, image } = setup();
  // No RPC handlers are registered, so any request would fail with a
  // different error than the validation error expected here.
  await expect(
    mc.sandboxes.create(app, image, {
      experimentalPersistent: true,
      ...params,
    }),
  ).rejects.toThrow(InvalidError);
});

test("pause stops the session and resume starts a new one", async () => {
  const { sb, mock } = await createPersistent();

  // Pausing stops the running session, then waits for it to stop.
  handleSx(mock, "/SxSandboxPause", (req: any) => {
    expect(req.sxId).toBe(PERSISTENT_ID);
    return { sandboxId: SESSION_1 };
  });
  handleSx(mock, "/SxSandboxSessionWaitStop", (req: any) => {
    expect(req.sxId).toBe(PERSISTENT_ID);
    expect(req.generation).toBe(1);
    return { generation: 1, stopped: { generation: 1 } };
  });
  await sb.experimentalPause({ wait: true });
  // Pausing ends a session, not the persistent Sandbox.
  handleSx(mock, "/SxSandboxGet", () => ({
    currentSandboxId: undefined,
    generation: 1,
  }));
  expect(await sb.poll()).toBeNull();

  handleSx(mock, "/SxSandboxResume", (req: any) => {
    expect(req.sxId).toBe(PERSISTENT_ID);
    expect(req.afterGeneration).toBe(1);
    return { sandboxId: SESSION_2 };
  });
  await sb.experimentalResume();

  // Operations now target the new session.
  expectSidecarCreate(mock, SESSION_2);
  expect(await createSidecar(sb)).toBe(SIDECAR_ID);

  // Resuming a running persistent Sandbox keeps its session.
  handleSx(mock, "/SxSandboxResume", (req: any) => {
    expect(req.afterGeneration).toBe(0);
    return { sandboxId: SESSION_2 };
  });
  await sb.experimentalResume();
  expectSidecarCreate(mock, SESSION_2);
  expect(await createSidecar(sb)).toBe(SIDECAR_ID);

  mock.assertExhausted();
});

test("pause waits for a session that was started through another handle", async () => {
  const { sb, mock } = await createPersistent();

  // Another handle paused and resumed the Sandbox, so a different session is running.
  handleSx(mock, "/SxSandboxPause", () => ({ sandboxId: SESSION_2 }));
  handleSx(mock, "/SxSandboxSessionWaitStop", (req: any) => {
    expect(req.sxId).toBe(PERSISTENT_ID);
    expect(req.generation).toBe(2);
    return { generation: 2, stopped: { generation: 2 } };
  });
  await sb.experimentalPause({ wait: true });
  mock.assertExhausted();
});

test("pause does not resume a paused persistent Sandbox", async () => {
  const { sb, mock } = await createPersistent();

  // Pausing a paused Sandbox stops nothing, so no other request is made.
  handleSx(mock, "/SxSandboxPause", () => ({}));
  await sb.experimentalPause();
  mock.assertExhausted();
});

test("pause retries while a session is starting", async () => {
  const { sb, mock } = await createPersistent();

  handleSx(mock, "/SxSandboxPause", () => {
    throw new ClientError("/SxSandboxPause", Status.UNAVAILABLE, "starting");
  });
  handleSx(mock, "/SxSandboxPause", () => ({ sandboxId: SESSION_1 }));
  handleSx(mock, "/SxSandboxSessionWaitStop", () => ({
    generation: 1,
    stopped: { generation: 1 },
  }));
  await sb.experimentalPause({ wait: true });
  mock.assertExhausted();
});

test("the exit snapshot is only available once the persistent Sandbox is terminated", async () => {
  const { sb, mock } = await createPersistent();

  // A paused Sandbox has not exited: it is neither resumed nor asked for a snapshot.
  handleSx(mock, "/SxSandboxGet", () => ({
    currentSandboxId: undefined,
  }));
  await expect(
    sb.experimentalGetExitSnapshot({ timeoutMs: 0 }),
  ).rejects.toThrow(TimeoutError);
  mock.assertExhausted();
});

test.each(["this handle", "another handle", "resume", "concurrent resume"])(
  "the exit snapshot is read from the last session after %s terminates",
  async (terminatedBy) => {
    const { sb, mock } = await createPersistent();

    if (terminatedBy === "this handle") {
      // Terminating reports the last session, so no lookup is needed.
      handleSx(mock, "/SxSandboxTerminate", () => ({
        lastSessionSandboxId: SESSION_2,
      }));
      await sb.terminate();
    } else if (terminatedBy.endsWith("resume")) {
      mock.handleUnary("/SxSandboxResume", () => {
        throw new ClientError(
          "/SxSandboxResume",
          terminatedBy === "resume"
            ? Status.FAILED_PRECONDITION
            : Status.ABORTED,
          "terminated",
        );
      });
      handleSx(mock, "/SxSandboxGet", () => ({
        currentSandboxId: SESSION_2,
        terminatedAt: new Date(0),
      }));
      await expect(sb.experimentalResume()).rejects.toThrow(
        "has been terminated",
      );
    } else {
      handleSx(mock, "/SxSandboxGet", () => ({
        currentSandboxId: SESSION_2,
        terminatedAt: new Date(0),
      }));
    }
    handleSx(mock, "/SxSandboxSessionWaitStop", (req: any) => {
      expect(req.sxId).toBe(PERSISTENT_ID);
      expect(req.generation).toBe(2);
      return {
        currentSandboxId: SESSION_2,
        generation: 2,
        terminatedAt: new Date(0),
        stopped: {
          generation: 2,
          exitSnapshotImageId: "im-exit-snapshot-123",
        },
      };
    });
    const image = await sb.experimentalGetExitSnapshot({ timeoutMs: 0 });
    expect(image.imageId).toBe("im-exit-snapshot-123");
    mock.assertExhausted();
  },
);

test("tunnels are listed for the persistent Sandbox, not its session", async () => {
  const { sb, mock } = await createPersistent();

  mock.handleUnary("/SxSandboxTunnelsList", (req: any) => {
    expect(req.sxId).toBe(PERSISTENT_ID);
    return {
      tunnels: [{ containerPort: 8080, host: "tunnel.modal.host", port: 443 }],
    };
  });
  const tunnels = await sb.tunnels();
  expect(Object.keys(tunnels)).toEqual(["8080"]);
  expect(tunnels[8080].host).toBe("tunnel.modal.host");
  mock.assertExhausted();
});

test("connect tokens are created for the persistent Sandbox, not its session", async () => {
  const { sb, mock } = await createPersistent();

  mock.handleUnary("/SxSandboxCreateConnectToken", (req: any) => {
    expect(req.sxId).toBe(PERSISTENT_ID);
    expect(req.port).toBe(3000);
    expect(req.userMetadata).toBe("alice");
    return { url: "https://a-1-abcde.modal.host", token: "tok" };
  });
  expect(
    await sb.createConnectToken({ port: 3000, userMetadata: "alice" }),
  ).toEqual({ url: "https://a-1-abcde.modal.host", token: "tok" });
  mock.assertExhausted();
});

test("a failed operation on a stopped session requires explicit resume", async () => {
  vi.stubEnv("MODAL_SANDBOX_EXPLICIT_RESUME", "1");
  const { sb, mock } = await createPersistent();

  expectSidecarCreate(
    mock,
    SESSION_1,
    new ClientError("/SandboxContainerCreateV2", Status.NOT_FOUND, "stopped"),
  );
  handleSx(mock, "/SxSandboxSessionWaitStart", (req: any) => {
    expect(req.sxId).toBe(PERSISTENT_ID);
    expect(req.generation).toBe(1);
    return {
      currentSandboxId: SESSION_1,
      generation: 1,
      stopped: { generation: 1 },
    };
  });

  await expect(createSidecar(sb)).rejects.toThrow(SandboxPaused);
  mock.assertExhausted();

  handleSx(mock, "/SxSandboxResume", (req: any) => {
    expect(req.afterGeneration).toBe(1);
    return { sandboxId: SESSION_2 };
  });
  expectSidecarCreate(mock, SESSION_2);

  await sb.experimentalResume();
  expect(await createSidecar(sb)).toBe(SIDECAR_ID);
  mock.assertExhausted();
});

test("a stale handle requires explicit resume even if another session is running", async () => {
  vi.stubEnv("MODAL_SANDBOX_EXPLICIT_RESUME", "1");
  const { sb, mock } = await createPersistent();

  expectSidecarCreate(
    mock,
    SESSION_1,
    new ClientError("/SandboxContainerCreateV2", Status.NOT_FOUND, "stopped"),
  );
  handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
    currentSandboxId: SESSION_2,
    generation: 2,
    stopped: { generation: 1 },
  }));
  await expect(createSidecar(sb)).rejects.toThrow(SandboxPaused);
  mock.assertExhausted();
});

test.each([false, true])(
  "implicitly resumes and retries a stale operation once (retry fails: %s)",
  async (retryFails) => {
    const { sb, mock } = await createPersistent();
    const stopped = new ClientError(
      "/SandboxContainerCreateV2",
      Status.NOT_FOUND,
      "stopped",
    );
    expectSidecarCreate(
      mock,
      SESSION_1,
      new ClientError(
        "/SandboxContainerCreateV2",
        Status.FAILED_PRECONDITION,
        `sandbox ${SESSION_1} has already finished`,
      ),
    );
    handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
      currentSandboxId: SESSION_1,
      generation: 1,
      stopped: { generation: 1 },
    }));
    handleSx(mock, "/SxSandboxResume", (req: any) => {
      expect(req.sxId).toBe(PERSISTENT_ID);
      expect(req.afterGeneration).toBe(1);
      return {
        sandboxId: SESSION_2,
        generation: 2,
        access: { generation: 2, sbId: SESSION_2, taskId: `ta-${SESSION_2}` },
      };
    });
    expectSidecarCreate(mock, SESSION_2, retryFails ? stopped : undefined);
    if (retryFails) {
      handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
        currentSandboxId: SESSION_2,
        generation: 2,
        access: { generation: 2, sbId: SESSION_2, taskId: `ta-${SESSION_2}` },
      }));
    }

    if (retryFails) {
      await expect(createSidecar(sb)).rejects.toBe(stopped);
    } else {
      expect(await createSidecar(sb)).toBe(SIDECAR_ID);
    }
    mock.assertExhausted();
  },
);

test("implicitly resumes again when another caller pauses the resumed session", async () => {
  const { sb, mock } = await createPersistent();
  const sessions = [SESSION_1, SESSION_2, "sb-v2-third"];
  for (const [i, session] of sessions.slice(0, 2).entries()) {
    const gen = i + 1;
    expectSidecarCreate(
      mock,
      session,
      new ClientError(
        "/SandboxContainerCreateV2",
        Status.FAILED_PRECONDITION,
        `sandbox ${session} has already finished`,
      ),
    );
    handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
      currentSandboxId: session,
      generation: gen,
      stopped: { generation: gen },
    }));
    const nextSession = sessions[i + 1];
    handleSx(mock, "/SxSandboxResume", (req: any) => {
      expect(req.afterGeneration).toBe(gen);
      return {
        sandboxId: nextSession,
        generation: gen + 1,
        access: {
          generation: gen + 1,
          sbId: nextSession,
          taskId: `ta-${nextSession}`,
        },
      };
    });
  }
  expectSidecarCreate(mock, sessions[2]);

  expect(await createSidecar(sb)).toBe(SIDECAR_ID);
  mock.assertExhausted();
});

test("concurrent operations on a sessionless handle share one implicit resume", async () => {
  const { mc, mock } = setup();
  const sb = await mc.sandboxes.fromId(PERSISTENT_ID);
  handleSx(mock, "/SxSandboxGet", () => ({ generation: 1 }));
  await sb.poll();
  handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
    generation: 1,
    stopped: { generation: 1 },
  }));
  handleSx(mock, "/SxSandboxResume", (req: any) => {
    expect(req.afterGeneration).toBe(1);
    return {
      sandboxId: SESSION_2,
      generation: 2,
      access: { generation: 2, sbId: SESSION_2, taskId: `ta-${SESSION_2}` },
    };
  });
  expectSidecarCreate(mock, SESSION_2);
  expectSidecarCreate(mock, SESSION_2);

  expect(await Promise.all([createSidecar(sb), createSidecar(sb)])).toEqual([
    SIDECAR_ID,
    SIDECAR_ID,
  ]);
  mock.assertExhausted();
});

test("a session the server says is stopping is paused without polling it", async () => {
  vi.stubEnv("MODAL_SANDBOX_EXPLICIT_RESUME", "1");
  const { sb, mock } = await createPersistent();

  expectSidecarCreate(
    mock,
    SESSION_1,
    new TaskCommandError(
      "/TaskContainerCreate",
      Status.FAILED_PRECONDITION,
      "shutting down",
      TaskErrorDetail.create({
        taskState: TaskErrorDetail_TaskState.TASK_STATE_TEARING_DOWN,
        requestProgress:
          TaskErrorDetail_RequestProgress.REQUEST_PROGRESS_UNSPECIFIED,
      }),
    ),
  );
  handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
    currentSandboxId: SESSION_1,
    generation: 1,
    waitStop: { generation: 1 },
  }));

  await expect(createSidecar(sb)).rejects.toThrow(SandboxPaused);
  mock.assertExhausted();
});

test("a failed operation is not retried while its session is still running", async () => {
  const { sb, mock } = await createPersistent();

  const err = new ClientError(
    "/SandboxContainerCreateV2",
    Status.NOT_FOUND,
    "no tunnels",
  );
  expectSidecarCreate(mock, SESSION_1, err);
  handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
    currentSandboxId: SESSION_1,
    generation: 1,
    access: {
      generation: 1,
      sbId: SESSION_1,
      taskId: `ta-${SESSION_1}`,
      commandRouterAccess: {
        url: "https://router.modal.host",
        jwt: "jwt-1",
      },
    },
  }));

  await expect(createSidecar(sb)).rejects.toBe(err);
  mock.assertExhausted();
});

test("pause marks the current session expired", async () => {
  vi.stubEnv("MODAL_SANDBOX_EXPLICIT_RESUME", "1");
  const { sb, mock } = await createPersistent();

  handleSx(mock, "/SxSandboxPause", (req: any) => {
    expect(req.sxId).toBe(PERSISTENT_ID);
    return { sandboxId: SESSION_1 };
  });
  await sb.experimentalPause();
  await expect(sb.exec(["true"])).rejects.toThrow(SandboxPaused);
  mock.assertExhausted();
});

test("resume retries while the previous session is still pausing", async () => {
  const { sb, mock } = await createPersistent();

  handleSx(mock, "/SxSandboxResume", () => {
    throw new ClientError("/SxSandboxResume", Status.UNAVAILABLE, "pausing");
  });
  handleSx(mock, "/SxSandboxResume", () => ({
    sandboxId: SESSION_2,
  }));
  await sb.experimentalResume();

  expectSidecarCreate(mock, SESSION_2);
  expect(await createSidecar(sb)).toBe(SIDECAR_ID);
  mock.assertExhausted();
});

test("resume retries transient errors", async () => {
  const { sb, mock } = await createPersistent();

  handleSx(mock, "/SxSandboxResume", () => {
    throw new ClientError("/SxSandboxResume", Status.INTERNAL, "hiccup");
  });
  handleSx(mock, "/SxSandboxResume", () => ({
    sandboxId: SESSION_2,
  }));
  await sb.experimentalResume();

  expectSidecarCreate(mock, SESSION_2);
  expect(await createSidecar(sb)).toBe(SIDECAR_ID);
  mock.assertExhausted();
});

test("resume stops on a permanent error", async () => {
  const { sb, mock } = await createPersistent();

  handleSx(mock, "/SxSandboxResume", () => {
    throw new ClientError(
      "/SxSandboxResume",
      Status.FAILED_PRECONDITION,
      "cannot be resumed",
    );
  });

  await expect(sb.experimentalResume()).rejects.toThrow("cannot be resumed");
  mock.assertExhausted();
});

/** Advances `Date.now()` by 10 minutes on each read. */
function useFakeClock() {
  let now = 0;
  return vi.spyOn(Date, "now").mockImplementation(() => (now += 10 * 60_000));
}

function busyResume(mock: MockGrpcClient) {
  handleSx(mock, "/SxSandboxResume", () => {
    throw new ClientError("/SxSandboxResume", Status.UNAVAILABLE, "busy");
  });
}

test("resume waits out a long drain of the previous session", async () => {
  const { sb, mock } = await createPersistent();
  const clock = useFakeClock();
  try {
    // The previous session drains, then saves its state, for 20 minutes.
    busyResume(mock);
    busyResume(mock);
    handleSx(mock, "/SxSandboxResume", () => ({
      sandboxId: SESSION_2,
    }));
    await sb.experimentalResume();
  } finally {
    clock.mockRestore();
  }

  expectSidecarCreate(mock, SESSION_2);
  expect(await createSidecar(sb)).toBe(SIDECAR_ID);
  mock.assertExhausted();
});

test("resume gives up after 20 minutes", async () => {
  const { sb, mock } = await createPersistent();
  const clock = useFakeClock();
  try {
    busyResume(mock);
    busyResume(mock);
    busyResume(mock);
    await expect(sb.experimentalResume()).rejects.toThrow("busy");
  } finally {
    clock.mockRestore();
  }
  mock.assertExhausted();
});

test("terminate stops the persistent Sandbox for good", async () => {
  const { sb, mock } = await createPersistent();

  handleSx(mock, "/SxSandboxTerminate", (req: any) => {
    expect(req.sxId).toBe(PERSISTENT_ID);
    return {};
  });
  await sb.terminate();
  expect(await sb.poll()).toBe(137);

  await expect(sb.experimentalPause()).rejects.toThrow(/has been terminated/);
  await expect(sb.experimentalResume()).rejects.toThrow(/has been terminated/);

  // Operations fail without a request to the last session.
  await expect(createSidecar(sb)).rejects.toThrow(/has been terminated/);
  mock.assertExhausted();
});

test("wait resolves once the persistent Sandbox is terminated", async () => {
  const { sb, mock } = await createPersistent();
  handleSx(mock, "/SxSandboxTerminate", () => ({}));
  handleSx(mock, "/SxSandboxGet", () => ({
    currentSandboxId: SESSION_1,
  }));

  const waited = sb.wait();
  await sb.terminate();
  expect(await waited).toBe(137);
  mock.assertExhausted();
});

test.each(["running", "paused"])(
  "reattached %s handle polls for external termination",
  async (state) => {
    const { mc, mock } = setup();
    const response = {
      currentSandboxId: state === "running" ? SESSION_1 : undefined,
    };
    const sandboxA = await mc.sandboxes.fromId(PERSISTENT_ID);
    const sandboxB = await mc.sandboxes.fromId(PERSISTENT_ID);
    handleSx(mock, "/SxSandboxGet", () => response);
    expect(await sandboxB.poll()).toBeNull();
    handleSx(mock, "/SxSandboxTerminate", () => ({}));
    await sandboxA.terminate();
    handleSx(mock, "/SxSandboxGet", () => ({
      terminatedAt: new Date(0),
    }));
    expect(await sandboxB.poll()).toBe(137);
    expect(await sandboxB.poll()).toBe(137);
    mock.assertExhausted();
  },
);

test.each(["running", "paused"])(
  "reattached %s handle waits for external termination",
  async (state) => {
    const { mc, mock } = setup();
    const response = {
      currentSandboxId: state === "running" ? SESSION_1 : undefined,
    };
    const sandboxA = await mc.sandboxes.fromId(PERSISTENT_ID);
    const sandboxB = await mc.sandboxes.fromId(PERSISTENT_ID);
    handleSx(mock, "/SxSandboxTerminate", () => ({}));
    handleSx(mock, "/SxSandboxGet", async () => {
      await sandboxA.terminate();
      return response;
    });
    handleSx(mock, "/SxSandboxGet", () => ({
      terminatedAt: new Date(0),
    }));
    expect(await sandboxB.wait()).toBe(137);
    mock.assertExhausted();
  },
);

test.each(["poll", "wait"] as const)(
  "%s propagates persistent lookup errors",
  async (operation) => {
    const { sb, mock } = await createPersistent();
    const error = new ClientError("/SxSandboxGet", Status.NOT_FOUND, "unknown");
    handleSx(mock, "/SxSandboxGet", () => {
      throw error;
    });
    await expect(sb[operation]()).rejects.toBe(error);
    mock.assertExhausted();
  },
);

test.each(["stdin", "stdout", "stderr"] as const)(
  "detached sessionless persistent %s does not resume",
  async (streamName) => {
    const { mc, mock } = setup();
    const sandbox = await mc.sandboxes.fromId(PERSISTENT_ID);
    if (streamName === "stdin") {
      const stream = sandbox.stdin;
      sandbox.detach();
      await expect(stream.writeText("hello")).rejects.toBeInstanceOf(
        ClientClosedError,
      );
    } else {
      const stream = sandbox[streamName];
      sandbox.detach();
      await expect(stream.readText()).rejects.toBeInstanceOf(ClientClosedError);
    }
    mock.assertExhausted();
  },
);

test.each(["stdin", "stdout", "stderr"] as const)(
  "persistent %s is unsupported",
  async (streamName) => {
    const { mc, mock } = setup();
    const sandbox = await mc.sandboxes.fromId(PERSISTENT_ID);
    const unsupported = /isn't supported for persistent Sandboxes/;
    if (streamName === "stdin") {
      await expect(sandbox.stdin.writeText("hello")).rejects.toThrow(
        unsupported,
      );
    } else {
      await expect(sandbox[streamName].readText()).rejects.toThrow(unsupported);
    }
    mock.assertExhausted();
  },
);

test("logs span every session of a persistent Sandbox", async () => {
  const { sb, mock } = await createPersistent();
  mock.handleUnary("/AppFetchLogs", (req: any) => {
    expect(req.appId).toBe("ap-1234");
    expect(req.sandboxId).toBe(PERSISTENT_ID);
    expect(req.taskId).toBe("");
    return {
      batches: [
        {
          taskId: "ta-first-session",
          items: [{ data: "first session\n", timestamp: Date.now() / 1000 }],
        },
      ],
    };
  });

  const messages = [];
  for await (const entry of sb.logs.tail({ entries: 1 })) {
    messages.push(entry.message);
  }
  expect(messages).toEqual(["first session\n"]);
  mock.assertExhausted();
});

test("operations that only apply to a session are rejected", async () => {
  const { sb, mock } = await createPersistent();

  await expect(sb.setTags({ a: "b" })).rejects.toThrow(
    /tags of a persistent Sandbox can't be changed/,
  );
  await expect(sb.experimentalSetName("other")).rejects.toThrow(
    /can't be changed/,
  );
  await expect(sb.experimentalSnapshot()).rejects.toThrow(/Memory snapshots/);
  await expect(sb.status()).rejects.toThrow(/Status/);
  await expect(
    // eslint-disable-next-line @typescript-eslint/no-deprecated -- tests the deprecated method
    sb.updateNetworkPolicy({
      outboundCidrAllowlist: ["10.0.0.0/8"],
      outboundDomainAllowlist: [],
    }),
  ).rejects.toThrow(/network access/);
  await expect(
    // eslint-disable-next-line @typescript-eslint/no-deprecated -- tests the deprecated method
    sb.experimentalUpdateOutboundPolicy(new ExperimentalOutboundPolicy()),
  ).rejects.toThrow(/outbound policy/);
  await expect(
    sb.setOutboundPolicy(new OutboundPolicy({ routes: [OutboundRoute.any()] })),
  ).rejects.toThrow(/Setting the outbound policy/);
  await expect(sb.mountImage("/mnt")).rejects.toThrow(/Mounting images/);
  await expect(sb.unmountImage("/mnt")).rejects.toThrow(/Mounting images/);
  mock.assertExhausted();
});

test.each([
  ["V1", V1_SANDBOX_ID],
  ["V2", SESSION_1],
])("%s Sandboxes don't support pause and resume", async (_name, sandboxId) => {
  const { mc } = setup();
  const sb = new Sandbox(newSandboxImpl(mc, sandboxId));
  await expect(sb.experimentalPause()).rejects.toThrow(
    /requires a persistent Sandbox/,
  );
  await expect(sb.experimentalResume()).rejects.toThrow(
    /requires a persistent Sandbox/,
  );
});

test("an exec reports a stopped session whose command router it cannot reach", async () => {
  vi.stubEnv("MODAL_SANDBOX_EXPLICIT_RESUME", "1");
  const { mc, mock } = setup();
  const sb = await mc.sandboxes.fromId(PERSISTENT_ID);

  handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
    currentSandboxId: SESSION_1,
    generation: 1,
    stopped: { generation: 1 },
  }));

  await expect(sb.exec(["echo", "hello"])).rejects.toThrow(SandboxPaused);
  mock.assertExhausted();
});

test("a poll that finishes after resume cannot expire the new assignment", async () => {
  const { sb, mock } = await createPersistent();
  handleSx(mock, "/SxSandboxGet", async () => {
    await sb.experimentalResume();
    return { currentSandboxId: SESSION_1, generation: 1 };
  });
  handleSx(mock, "/SxSandboxResume", () => ({ sandboxId: SESSION_2 }));
  expect(await sb.poll()).toBeNull();
  expectSidecarCreate(mock, SESSION_2);
  expect(await createSidecar(sb)).toBe(SIDECAR_ID);
  mock.assertExhausted();
});

test("termination without a final session clears the session used for exit reads", async () => {
  const { sb, mock } = await createPersistent();
  handleSx(mock, "/SxSandboxTerminate", () => ({ generation: 0 }));
  await sb.terminate();
  await expect(
    sb.experimentalGetExitSnapshot({ timeoutMs: 0 }),
  ).rejects.toThrow("terminated without a session");
  mock.assertExhausted();
});

test("create polls SxSandboxSessionWaitStart until access is returned", async () => {
  const { mc, mock, app, image } = setup();
  handleSx(mock, "/SxSandboxCreate", () => ({
    sxId: PERSISTENT_ID,
    generation: 1,
    waitStart: { generation: 1, pollAfterMs: 1 },
  }));
  handleSx(mock, "/SxSandboxSessionWaitStart", (req: any) => {
    expect(req.generation).toBe(1);
    expect(req.waitUntilReady).toBe(false);
    return {
      generation: 1,
      waitStart: { generation: 1, pollAfterMs: 1 },
    };
  });
  handleSx(mock, "/SxSandboxSessionWaitStart", (req: any) => {
    expect(req.generation).toBe(1);
    return {
      currentSandboxId: SESSION_1,
      generation: 1,
      access: {
        generation: 1,
        sbId: SESSION_1,
        taskId: `ta-${SESSION_1}`,
        commandRouterAccess: {
          url: "https://router.modal.host",
          jwt: "jwt-1",
        },
      },
    };
  });
  const sb = await mc.sandboxes.create(app, image, {
    experimentalPersistent: true,
  });
  expectSidecarCreate(mock, SESSION_1);
  expect(await createSidecar(sb)).toBe(SIDECAR_ID);
  mock.assertExhausted();
});

test("resume loops through waitResume and waitStart with afterGeneration", async () => {
  const { sb, mock } = await createPersistent();
  handleSx(mock, "/SxSandboxPause", () => ({
    sandboxId: SESSION_1,
    stopped: { generation: 1 },
  }));
  await sb.experimentalPause({ wait: true });

  handleSx(mock, "/SxSandboxResume", (req: any) => {
    expect(req.afterGeneration).toBe(1);
    return { generation: 1, waitResume: { generation: 1, pollAfterMs: 1 } };
  });
  handleSx(mock, "/SxSandboxResume", (req: any) => {
    expect(req.afterGeneration).toBe(1);
    return { generation: 2, waitStart: { generation: 2, pollAfterMs: 1 } };
  });
  handleSx(mock, "/SxSandboxSessionWaitStart", (req: any) => {
    expect(req.generation).toBe(2);
    expect(req.waitUntilReady).toBe(false);
    return {
      currentSandboxId: SESSION_2,
      generation: 2,
      access: {
        generation: 2,
        sbId: SESSION_2,
        taskId: `ta-${SESSION_2}`,
        commandRouterAccess: {
          url: "https://router.modal.host",
          jwt: "jwt-2",
        },
      },
    };
  });
  await sb.experimentalResume();
  expectSidecarCreate(mock, SESSION_2);
  expect(await createSidecar(sb)).toBe(SIDECAR_ID);
  mock.assertExhausted();
});

test("waitUntilReady uses SxSandboxSessionWaitStart with waitUntilReady=true", async () => {
  const { sb, mock } = await createPersistent();
  handleSx(mock, "/SxSandboxSessionWaitStart", (req: any) => {
    expect(req.generation).toBe(1);
    expect(req.waitUntilReady).toBe(true);
    return { generation: 1, waitStart: { generation: 1, pollAfterMs: 1 } };
  });
  handleSx(mock, "/SxSandboxSessionWaitStart", (req: any) => {
    expect(req.generation).toBe(1);
    expect(req.waitUntilReady).toBe(true);
    return {
      currentSandboxId: SESSION_1,
      generation: 1,
      access: {
        generation: 1,
        sbId: SESSION_1,
        taskId: `ta-${SESSION_1}`,
        commandRouterAccess: {
          url: "https://router.modal.host",
          jwt: "jwt-1",
        },
      },
    };
  });
  await sb.waitUntilReady(10_000);
  mock.assertExhausted();
});

test("exit snapshot failure surfaces SnapshotCreationError from WaitStop", async () => {
  const { sb, mock } = await createPersistent();
  handleSx(mock, "/SxSandboxTerminate", () => ({
    lastSessionSandboxId: SESSION_1,
  }));
  await sb.terminate();
  handleSx(mock, "/SxSandboxSessionWaitStop", () => ({
    generation: 1,
    terminatedAt: new Date(0),
    stopped: { generation: 1, error: "snapshot failed on worker" },
  }));
  await expect(
    sb.experimentalGetExitSnapshot({ timeoutMs: 5_000 }),
  ).rejects.toThrow(SnapshotCreationError);
  mock.assertExhausted();
});

test("create keeps handle when gen 1 stopped during WaitStart", async () => {
  vi.stubEnv("MODAL_SANDBOX_EXPLICIT_RESUME", "1");
  const { mc, mock, app, image } = setup();
  handleSx(mock, "/SxSandboxCreate", () => ({
    sxId: PERSISTENT_ID,
    generation: 1,
    waitStart: { generation: 1, pollAfterMs: 1 },
  }));
  handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
    generation: 1,
    stopped: { generation: 1 },
  }));
  const sb = await mc.sandboxes.create(app, image, {
    experimentalPersistent: true,
  });
  expect(sb.sandboxId).toBe(PERSISTENT_ID);
  await expect(createSidecar(sb)).rejects.toThrow(SandboxPaused);
  mock.assertExhausted();
});

test("pause(wait=true) surfaces stopped.error as RemoteError", async () => {
  const { sb, mock } = await createPersistent();
  handleSx(mock, "/SxSandboxPause", () => ({
    generation: 1,
    waitStop: { generation: 1 },
  }));
  handleSx(mock, "/SxSandboxSessionWaitStop", () => ({
    generation: 1,
    stopped: { generation: 1, error: "pause snapshot failed" },
  }));
  await expect(sb.experimentalPause({ wait: true })).rejects.toThrow(
    RemoteError,
  );
  mock.assertExhausted();
});

test("waitStart surfaces stopped.error on paused sandbox without implicit resume", async () => {
  const { sb, mock } = await createPersistent();
  handleSx(mock, "/SxSandboxPause", () => ({
    generation: 1,
    stopped: { generation: 1 },
  }));
  await sb.experimentalPause();
  handleSx(mock, "/SxSandboxResume", () => ({
    generation: 2,
    waitStart: { generation: 2 },
  }));
  handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
    generation: 2,
    stopped: { generation: 2, error: "quota exceeded" },
  }));
  await expect(createSidecar(sb)).rejects.toThrow(RemoteError);
  mock.assertExhausted();
});

test("checkSessionAfterError surfaces FAILED_PRECONDITION instead of swallowing it", async () => {
  const { sb, mock } = await createPersistent();
  expectSidecarCreate(
    mock,
    SESSION_1,
    new ClientError("/SandboxContainerCreateV2", Status.UNAVAILABLE, "gone"),
  );
  mock.handleUnary(
    "/modal.client.ModalClient/SxSandboxSessionWaitStart",
    () => {
      throw new ClientError(
        "/SxSandboxSessionWaitStart",
        Status.FAILED_PRECONDITION,
        "session failed unexpectedly",
      );
    },
  );
  await expect(createSidecar(sb)).rejects.toThrow(ConflictError);
  mock.assertExhausted();
});

test("waitUntilReady retries transient UNAVAILABLE and times out at caller deadline", async () => {
  const { sb, mock } = await createPersistent();
  mock.handleUnary(
    "/modal.client.ModalClient/SxSandboxSessionWaitStart",
    () => {
      throw new ClientError(
        "/SxSandboxSessionWaitStart",
        Status.UNAVAILABLE,
        "transient spanner hiccup",
      );
    },
  );
  handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
    generation: 1,
    access: {
      generation: 1,
      sbId: SESSION_1,
      taskId: `ta-${SESSION_1}`,
      commandRouterAccess: { url: "https://router.modal.host", jwt: "jwt-1" },
    },
  }));
  await sb.waitUntilReady(5_000);

  mock.handleUnary(
    "/modal.client.ModalClient/SxSandboxSessionWaitStart",
    async () => {
      await new Promise((resolve) => setTimeout(resolve, 200));
      return {
        sandbox: SxSandboxInfo.create({ generation: 1 }),
        waitStart: { generation: 1, pollAfterMs: 500 },
      };
    },
  );
  await expect(sb.waitUntilReady(50)).rejects.toThrow(TimeoutError);
  mock.assertExhausted();
});

test("cold attach treats stopped.error on paused sandbox as paused and resumes implicitly", async () => {
  const { mc, mock } = setup();
  const sb = await mc.sandboxes.fromId(PERSISTENT_ID);

  handleSx(mock, "/SxSandboxSessionWaitStart", () => ({
    generation: 2,
    stopped: { generation: 2, error: "earlier spend limit exceeded" },
  }));
  handleSx(mock, "/SxSandboxResume", (req) => {
    expect(req.afterGeneration).toBe(2);
    return {
      generation: 3,
      access: {
        generation: 3,
        sbId: SESSION_2,
        taskId: `ta-${SESSION_2}`,
        commandRouterAccess: { url: "https://router.modal.host", jwt: "jwt-3" },
      },
    };
  });
  expectSidecarCreate(mock, SESSION_2);
  await createSidecar(sb);
  mock.assertExhausted();
});

test("rejects unset outcomes in create and pause(wait=true)", async () => {
  const { mc, mock, app, image } = setup();
  mock.handleUnary("/modal.client.ModalClient/SxSandboxCreate", () => ({
    sxId: PERSISTENT_ID,
    sandbox: SxSandboxInfo.create({ generation: 1 }),
  }));
  await expect(
    mc.sandboxes.create(app, image, { experimentalPersistent: true }),
  ).rejects.toThrow(ExecutionError);

  const created = await createPersistent();
  created.mock.handleUnary("/modal.client.ModalClient/SxSandboxPause", () => ({
    sandbox: SxSandboxInfo.create({ generation: 1 }),
  }));
  await expect(created.sb.experimentalPause({ wait: true })).rejects.toThrow(
    ExecutionError,
  );
  mock.assertExhausted();
  created.mock.assertExhausted();
});

test("pause(wait=true) applies sandbox metadata from WaitStop", async () => {
  const { sb, mock } = await createPersistent();
  handleSx(mock, "/SxSandboxPause", () => ({
    generation: 1,
    waitStop: { generation: 1 },
  }));
  handleSx(mock, "/SxSandboxSessionWaitStop", () => ({
    generation: 1,
    terminatedAt: new Date(0),
    stopped: { generation: 1 },
  }));
  await sb.experimentalPause({ wait: true });
  // poll() sees the terminated metadata applied from WaitStop without issuing SxSandboxGet.
  expect(await sb.poll()).not.toBeNull();
  mock.assertExhausted();
});

test("process wait detects stopped session even after handle moved to newer generation", async () => {
  const { sb, mock } = await createPersistent();
  let waitEntered!: () => void;
  const waitEnteredPromise = new Promise<void>((r) => (waitEntered = r));
  let releaseWait!: () => void;
  const releaseWaitPromise = new Promise<void>((r) => (releaseWait = r));

  const connectSpy = vi
    .spyOn(TaskCommandRouterClientImpl, "connect")
    .mockImplementationOnce(
      async (
        cpClient,
        taskId,
        sandboxId,
        isV2,
        _access,
        logger,
        _profile,
        fetchAccess,
      ) => {
        const tcr: any = new TaskCommandRouterClientImpl(
          cpClient,
          taskId,
          sandboxId,
          isV2,
          "https://router.modal.host",
          "jwt-1",
          () => ({ close() {} }) as any,
          logger,
          0,
          undefined,
          fetchAccess,
        );
        tcr.stub = {
          taskExecStart: vi.fn(async () => ({ execId: "ex-1" })),
          taskExecWait: vi.fn(async () => {
            waitEntered();
            await releaseWaitPromise;
            throw new ClientError("/TaskExecWait", Status.NOT_FOUND, "gone");
          }),
        };
        return tcr;
      },
    );

  try {
    const proc = await sb.exec(["true"]);
    const waitPromise = proc.wait();
    await waitEnteredPromise;

    handleSx(mock, "/SxSandboxResume", () => ({
      generation: 2,
      access: {
        generation: 2,
        sbId: SESSION_2,
        taskId: `ta-${SESSION_2}`,
        commandRouterAccess: { url: "https://router.modal.host", jwt: "jwt-2" },
      },
    }));
    await sb.experimentalResume();

    handleSx(mock, "/SxSandboxSessionWaitStart", (req) => {
      expect(req.generation).toBe(1);
      return {
        generation: 2,
        stopped: { generation: 1 },
      };
    });
    releaseWait();
    await expect(waitPromise).rejects.toThrow(SandboxPaused);
    // Handle stayed on generation 2 (not expired by generation 1's check).
    expectSidecarCreate(mock, SESSION_2);
    expect(await createSidecar(sb)).toBe(SIDECAR_ID);
    mock.assertExhausted();
  } finally {
    connectSpy.mockRestore();
  }
});

test("process wait and poll after session replacement raise SandboxPaused, while detach raises ClientClosedError", async () => {
  const { sb, mock } = await createPersistent();

  const connectSpy = vi
    .spyOn(TaskCommandRouterClientImpl, "connect")
    .mockImplementation(
      async (
        cpClient,
        taskId,
        sandboxId,
        isV2,
        _access,
        logger,
        _profile,
        fetchAccess,
      ) => {
        const tcr: any = new TaskCommandRouterClientImpl(
          cpClient,
          taskId,
          sandboxId,
          isV2,
          "https://router.modal.host",
          "jwt-1",
          () => ({ close() {} }) as any,
          logger,
          0,
          undefined,
          fetchAccess,
        );
        tcr.stub = {
          taskExecStart: vi.fn(async () => ({ execId: "ex-1" })),
        };
        return tcr;
      },
    );

  try {
    const proc1 = await sb.exec(["true"]);

    handleSx(mock, "/SxSandboxResume", () => ({
      generation: 2,
      access: {
        generation: 2,
        sbId: SESSION_2,
        taskId: `ta-${SESSION_2}`,
        commandRouterAccess: { url: "https://router.modal.host", jwt: "jwt-2" },
      },
    }));
    await sb.experimentalResume();

    handleSx(mock, "/SxSandboxSessionWaitStart", (req) => {
      expect(req.generation).toBe(1);
      return { generation: 2, stopped: { generation: 1 } };
    });
    await expect(proc1._poll()).rejects.toThrow(SandboxPaused);

    handleSx(mock, "/SxSandboxSessionWaitStart", (req) => {
      expect(req.generation).toBe(1);
      return { generation: 2, stopped: { generation: 1 } };
    });
    await expect(proc1.wait()).rejects.toThrow(SandboxPaused);

    const proc2 = await sb.exec(["true"]);
    sb.detach();
    await expect(proc2._poll()).rejects.toThrow(ClientClosedError);
    await expect(proc2.wait()).rejects.toThrow(ClientClosedError);
    mock.assertExhausted();
  } finally {
    connectSpy.mockRestore();
  }
});
