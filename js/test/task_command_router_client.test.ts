import { expect, test, vi } from "vitest";
import { ContainerProcess } from "modal";
import { IdleCountdown } from "../src/idle_countdown";
import {
  parseJwtExpiration,
  callWithRetriesOnTransientErrors,
  requestNotStarted,
  ServerThrottledError,
  TaskCommandError,
  TaskCommandRouterClientImpl,
  TaskShuttingDownError,
  throttleMiddleware,
  type StdinSource,
} from "../src/task_command_router_client";
import { type CallOptions, ClientError, Metadata, Status } from "nice-grpc";
import { Any } from "../proto/google/protobuf/any";
import { RPCRetryPolicy, RPCStatus } from "../proto/modal_proto/api";
import {
  SandboxStdinWriteV2Request,
  SandboxStdioFileDescriptor,
  SandboxStdioReadV2Request,
  SandboxStdioReadV2Response,
  TaskExecPollResponse,
  TaskExecStdinStatusResponse,
  TaskExecStdinWriteStreamRequest,
  TaskExecStopReason,
  TaskErrorDetail,
  TaskErrorDetail_RequestProgress,
  TaskErrorDetail_TaskState,
  TaskExecStartRequest,
  TaskExecTerminateResponse,
  TaskExecWaitResponse,
  TaskShuttingDown,
  TaskSnapshotFilesystemRequest,
} from "../proto/modal_proto/task_command_router";
import { FileDescriptor } from "../proto/modal_proto/api";
import {
  ClientClosedError,
  SandboxPaused,
  SandboxTerminatedError,
  TimeoutError,
} from "../src/errors";
import { PersistentCommandRouterClient } from "../src/sandbox_impl_persistent";

const mockLogger = {
  debug: vi.fn(),
  info: vi.fn(),
  warn: vi.fn(),
  error: vi.fn(),
};

/**
 * A client built the way the real one is, with its stub swapped for a fake.
 *
 * Constructing rather than assembling matters: the field initialisers only run
 * as part of construction, and a client missing one fails in ways that do not
 * look like a missing field.
 */
function makeTestClient(stub: unknown): any {
  const client: any = new TaskCommandRouterClientImpl(
    undefined as any, // serverClient, set by the tests that need it
    "ta-1",
    "sb-1",
    true,
    "https://example.com",
    "fake-jwt",
    () => ({ close() {} }) as any, // never dialled: the stub below replaces it
    mockLogger as any,
    0, // idle release off; these tests are about the calls, not the connection
  );
  client.stub = stub;
  return client;
}

test("ContainerProcess.terminate requests a stop without waiting for exit", async () => {
  const terminate = vi
    .fn()
    .mockResolvedValue(TaskExecTerminateResponse.create());
  const wait = vi.fn().mockResolvedValue({ signal: 15 });
  const client = makeTestClient({
    taskExecTerminate: terminate,
    taskExecWait: wait,
  });
  const process = new ContainerProcess("ta-1", "ex-1", client);

  await expect(process.terminate()).resolves.toBeUndefined();
  expect(terminate).toHaveBeenCalledExactlyOnceWith({
    taskId: "ta-1",
    execId: "ex-1",
  });
  expect(wait).not.toHaveBeenCalled();
  await expect(process.wait()).resolves.toBe(143);
});

test("closeWhenIdle lets concurrent operations finish and rejects new ones", async () => {
  const resolvers: (() => void)[] = [];
  const start = vi.fn(
    () => new Promise<void>((resolve) => resolvers.push(resolve)),
  );
  const client = makeTestClient({ taskExecStart: start });
  const close = vi.spyOn(client.channel, "close");
  const first = client.execStart(TaskExecStartRequest.create());
  const second = client.execStart(TaskExecStartRequest.create());
  client.closeWhenIdle();
  expect(close).not.toHaveBeenCalled();
  await expect(client.execStart(TaskExecStartRequest.create())).rejects.toThrow(
    ClientClosedError,
  );
  resolvers[0]();
  await first;
  expect(close).not.toHaveBeenCalled();
  resolvers[1]();
  await second;
  expect(close).toHaveBeenCalledTimes(1);
  expect(client.inFlight).toBe(0);
  client.closeWhenIdle();
  expect(close).toHaveBeenCalledTimes(1);
});

test("closeWhenIdle keeps a unary lease through backoff and auth refresh", async () => {
  const client = makeTestClient({});
  const close = vi.spyOn(client.channel, "close");
  client.refreshJwt = vi.fn(async () => {
    expect(close).not.toHaveBeenCalled();
  });
  const start = vi
    .fn()
    .mockImplementationOnce(async () => {
      client.closeWhenIdle();
      throw unavailable();
    })
    .mockRejectedValueOnce(
      new ClientError("/test", Status.UNAUTHENTICATED, "refresh"),
    )
    .mockResolvedValue({ execId: "ex-1" });
  client.stub = { taskExecStart: start };
  await expect(
    client.execStart(TaskExecStartRequest.create()),
  ).resolves.toEqual({ execId: "ex-1" });
  expect(start).toHaveBeenCalledTimes(3);
  expect(client.refreshJwt).toHaveBeenCalledTimes(1);
  expect(close).toHaveBeenCalledTimes(1);
  expect(client.inFlight).toBe(0);
});

test.each([
  new ClientError("/test", Status.NOT_FOUND, "session stopped"),
  new TaskShuttingDownError("/test", "session stopped"),
])("execStart preserves uncertainty before %s", async (rejection) => {
  const lost = unavailable();
  const start = vi
    .fn()
    .mockRejectedValueOnce(lost)
    .mockRejectedValue(rejection);
  const client = makeTestClient({ taskExecStart: start });
  const request = TaskExecStartRequest.create({ execId: "exec-1" });
  try {
    await expect(client.execStart(request)).rejects.toBe(lost);
    expect(start).toHaveBeenCalledTimes(2);
    expect(start.mock.calls.every(([actual]) => actual === request)).toBe(true);
  } finally {
    client.close();
  }
});

test("execStart can recover and keeps uncertainty per call", async () => {
  const rejection = new ClientError(
    "/test",
    Status.NOT_FOUND,
    "session stopped",
  );
  const start = vi
    .fn()
    .mockRejectedValueOnce(unavailable())
    .mockResolvedValueOnce({})
    .mockRejectedValue(rejection);
  const client = makeTestClient({ taskExecStart: start });
  try {
    await expect(
      client.execStart(TaskExecStartRequest.create({ execId: "exec-1" })),
    ).resolves.toEqual({});
    await expect(
      client.execStart(TaskExecStartRequest.create({ execId: "exec-2" })),
    ).rejects.toBe(rejection);
    expect(start).toHaveBeenCalledTimes(3);
  } finally {
    client.close();
  }
});

test("closeWhenIdle keeps a pending stdio pull leased across retries", async () => {
  const client = makeTestClient({});
  const close = vi.spyOn(client.channel, "close");
  let calls = 0;
  const aborted: boolean[] = [];
  client.stub = {
    async *sandboxStdioReadV2(
      _request: unknown,
      options: { signal: AbortSignal },
    ) {
      calls++;
      if (calls === 1) {
        client.closeWhenIdle();
        aborted.push(options.signal.aborted);
        throw unavailable();
      }
      aborted.push(options.signal.aborted);
      expect(close).not.toHaveBeenCalled();
      yield SandboxStdioReadV2Response.create({ data: new Uint8Array([42]) });
    },
  };
  const iterable = client.sandboxStdioReadV2(
    "ta-1",
    FileDescriptor.FILE_DESCRIPTOR_STDOUT,
  );
  const reader = iterable[Symbol.asyncIterator]();
  expect(await reader.next()).toMatchObject({
    done: false,
    value: { data: new Uint8Array([42]) },
  });
  expect(calls).toBe(2);
  expect(aborted).toEqual([false, false]);
  expect(close).toHaveBeenCalledTimes(1);
  await expect(reader.next()).rejects.toThrow(ClientClosedError);
  expect(client.inFlight).toBe(0);
});

function mockJwt(exp: number | string | null): string {
  const header = btoa(JSON.stringify({ alg: "HS256", typ: "JWT" }));
  const payload =
    exp !== null ? btoa(JSON.stringify({ exp })) : btoa(JSON.stringify({}));
  const signature = "fake-signature";
  return `${header}.${payload}.${signature}`;
}

test("execWait does not retry a call the caller aborted", async () => {
  let calls = 0;
  const client = makeTestClient({
    taskExecWait: (_req: unknown, opts: { signal?: AbortSignal }) => {
      calls++;
      return new Promise((_resolve, reject) => {
        opts.signal?.addEventListener(
          "abort",
          () => reject(new ClientError("/test", Status.CANCELLED, "cancel")),
          { once: true },
        );
      });
    },
  });

  const caller = new AbortController();
  const wait = client.execWait("ta-1", "exec-1", null, caller.signal);
  const settled = wait.catch((err: unknown) => err);

  await new Promise((resolve) => globalThis.setTimeout(resolve, 50));
  expect(calls).toBe(1);

  caller.abort();
  const err = await settled;
  expect(err).not.toBeInstanceOf(ClientError);
  expect(calls).toBe(1);
});

test("parseJwtExpiration with valid JWT", () => {
  const exp = Math.floor(Date.now() / 1000) + 3600;
  const jwt = mockJwt(exp);
  const result = parseJwtExpiration(jwt, mockLogger);
  expect(result).toBe(exp);
});

test("parseJwtExpiration without exp claim", () => {
  const jwt = mockJwt(null);
  const result = parseJwtExpiration(jwt, mockLogger);
  expect(result).toBeNull();
});

test("parseJwtExpiration with malformed JWT (wrong number of parts)", () => {
  const jwt = "only.two";
  const result = parseJwtExpiration(jwt, mockLogger);
  expect(result).toBeNull();
});

test("parseJwtExpiration with invalid base64", () => {
  const jwt = "invalid.!!!invalid!!!.signature";
  const result = parseJwtExpiration(jwt, mockLogger);
  expect(result).toBeNull();
  expect(mockLogger.warn).toHaveBeenCalled();
});

test("parseJwtExpiration with non-numeric exp", () => {
  const jwt = mockJwt("not-a-number");
  const result = parseJwtExpiration(jwt, mockLogger);
  expect(result).toBeNull();
});

test("callWithRetriesOnTransientErrors success on first attempt", async () => {
  const func = vi.fn().mockResolvedValue("success");
  const result = await callWithRetriesOnTransientErrors(func);
  expect(result).toBe("success");
  expect(func).toHaveBeenCalledTimes(1);
});

test.each([
  [Status.DEADLINE_EXCEEDED, "timeout"],
  [Status.UNAVAILABLE, "unavailable"],
  [Status.CANCELLED, "cancelled"],
  [Status.INTERNAL, "internal error"],
  [Status.UNKNOWN, "unknown error"],
])(
  "callWithRetriesOnTransientErrors retries on %s",
  async (status, message) => {
    const func = vi
      .fn()
      .mockRejectedValueOnce(new ClientError("/test", status, message))
      .mockResolvedValue("success");
    const result = await callWithRetriesOnTransientErrors(func, 10);
    expect(result).toBe("success");
    expect(func).toHaveBeenCalledTimes(2);
  },
);

test("callWithRetriesOnTransientErrors non-retryable error", async () => {
  const error = new ClientError("/test", Status.INVALID_ARGUMENT, "invalid");
  const func = vi.fn().mockRejectedValue(error);
  await expect(callWithRetriesOnTransientErrors(func, 10)).rejects.toThrow(
    error,
  );
  expect(func).toHaveBeenCalledTimes(1);
});

test("callWithRetriesOnTransientErrors max retries exceeded", async () => {
  const error = new ClientError("/test", Status.UNAVAILABLE, "unavailable");
  const func = vi.fn().mockRejectedValue(error);
  const maxRetries = 3;
  await expect(
    callWithRetriesOnTransientErrors(func, 10, 2, maxRetries),
  ).rejects.toThrow(error);
  expect(func).toHaveBeenCalledTimes(maxRetries + 1);
});

test.each([Status.DEADLINE_EXCEEDED, Status.CANCELLED])(
  "callWithRetriesOnTransientErrors does not retry excluded status %s",
  async (excludedStatus) => {
    const error = new ClientError("/test", excludedStatus, "excluded");
    const func = vi.fn().mockRejectedValue(error);
    await expect(
      callWithRetriesOnTransientErrors(func, 10, 2, 10, null, undefined, [
        Status.DEADLINE_EXCEEDED,
        Status.CANCELLED,
      ]),
    ).rejects.toThrow(error);
    // Excluded codes are not retried, even though they're in the
    // general retryable set.
    expect(func).toHaveBeenCalledTimes(1);
  },
);

test("callWithRetriesOnTransientErrors exclude codes does not affect other retryable codes", async () => {
  const transient = new ClientError("/test", Status.UNAVAILABLE, "unavailable");
  const func = vi.fn().mockRejectedValueOnce(transient).mockResolvedValue("ok");
  const result = await callWithRetriesOnTransientErrors(
    func,
    10,
    2,
    10,
    null,
    undefined,
    [Status.DEADLINE_EXCEEDED, Status.CANCELLED],
  );
  expect(result).toBe("ok");
  expect(func).toHaveBeenCalledTimes(2);
});

test("callWithRetriesOnTransientErrors deadline exceeded", async () => {
  const error = new ClientError("/test", Status.UNAVAILABLE, "unavailable");
  const func = vi.fn().mockRejectedValue(error);
  const deadline = Date.now() + 50;
  await expect(
    callWithRetriesOnTransientErrors(func, 100, 2, null, deadline),
  ).rejects.toThrow();
});

// Regression test for a preemptive-deadline error-translation bug.
//
// `callWithRetriesOnTransientErrors` throws `RetryDeadlineExceededError`
// as soon as the *next* backoff sleep would overshoot the deadline — at
// that moment `Date.now()` is still strictly before the deadline.
// `snapshotFilesystem`'s outer translation only converts to TimeoutError
// when `Date.now() >= overallDeadlineMs`, so the internal sentinel leaks
// through to the caller instead of TimeoutError.
test("snapshotFilesystem preemptive deadline returns TimeoutError", async () => {
  const mockStub = {
    taskSnapshotFilesystem: vi
      .fn()
      .mockRejectedValue(
        new ClientError("/test", Status.UNAVAILABLE, "transient"),
      ),
  };

  const client = makeTestClient(mockStub);

  // With baseDelay=10ms doubling each retry, a 100ms timeout will reach
  // a point where Date.now()+nextDelay >= deadline before Date.now()
  // itself crosses it, triggering the preemptive throw.
  await expect(
    client.snapshotFilesystem(
      TaskSnapshotFilesystemRequest.create({ taskId: "t" }),
      { timeoutMs: 100 },
    ),
  ).rejects.toBeInstanceOf(TimeoutError);
});

function throttled(retryAfterSecs: number): ServerThrottledError {
  return new ServerThrottledError(
    "/test",
    "rate limit exceeded",
    retryAfterSecs,
  );
}

test("callWithRetriesOnTransientErrors throttled retries do not count toward maxRetries", async () => {
  let attempts = 0;
  const func = vi.fn(async () => {
    attempts++;
    if (attempts <= 3) throw throttled(0.01);
    return "ok";
  });
  expect(await callWithRetriesOnTransientErrors(func, 10, 2, 1)).toBe("ok");
  expect(attempts).toBe(4);
});

test("callWithRetriesOnTransientErrors maxThrottleWaitSecs 0 disables throttled retries", async () => {
  const error = throttled(0.01);
  const func = vi.fn().mockRejectedValue(error);
  await expect(
    callWithRetriesOnTransientErrors(func, 10, 2, 10, null, undefined, [], 0),
  ).rejects.toBe(error);
  expect(func).toHaveBeenCalledTimes(1);
});

test("snapshotFilesystem retries RESOURCE_EXHAUSTED carrying a server retry policy", async () => {
  const attemptTimes: number[] = [];
  const mockStub = {
    taskSnapshotFilesystem: vi.fn(async () => {
      attemptTimes.push(Date.now());
      if (attemptTimes.length === 1) throw throttled(0.2);
      return { imageId: "im-123" };
    }),
  };
  const client = makeTestClient(mockStub);
  const response = await client.snapshotFilesystem(
    TaskSnapshotFilesystemRequest.create({ taskId: "t" }),
    { timeoutMs: 5000 },
  );
  expect(response.imageId).toBe("im-123");
  expect(attemptTimes).toHaveLength(2);
  expect(attemptTimes[1] - attemptTimes[0]).toBeGreaterThanOrEqual(190);
});

test("snapshotFilesystem does not retry RESOURCE_EXHAUSTED without a retry policy", async () => {
  const error = new ClientError(
    "/test",
    Status.RESOURCE_EXHAUSTED,
    "rate limit exceeded",
  );
  const mockStub = { taskSnapshotFilesystem: vi.fn().mockRejectedValue(error) };
  const client = makeTestClient(mockStub);
  await expect(
    client.snapshotFilesystem(
      TaskSnapshotFilesystemRequest.create({ taskId: "t" }),
      { timeoutMs: 5000 },
    ),
  ).rejects.toBe(error);
  expect(mockStub.taskSnapshotFilesystem).toHaveBeenCalledTimes(1);
});

test("snapshotFilesystem gives up without sleeping when the server delay does not fit the deadline", async () => {
  const mockStub = {
    taskSnapshotFilesystem: vi.fn().mockRejectedValue(throttled(10)),
  };
  const client = makeTestClient(mockStub);
  const startedAt = Date.now();
  await expect(
    client.snapshotFilesystem(
      TaskSnapshotFilesystemRequest.create({ taskId: "t" }),
      { timeoutMs: 300 },
    ),
  ).rejects.toBeInstanceOf(TimeoutError);
  expect(Date.now() - startedAt).toBeLessThan(300);
  expect(mockStub.taskSnapshotFilesystem).toHaveBeenCalledTimes(1);
});

test("snapshotFilesystem with throttle retries disabled surfaces RESOURCE_EXHAUSTED", async () => {
  const error = throttled(10);
  const mockStub = { taskSnapshotFilesystem: vi.fn().mockRejectedValue(error) };
  const client = makeTestClient(mockStub);
  client.maxThrottleWaitSecs = 0;
  await expect(
    client.snapshotFilesystem(
      TaskSnapshotFilesystemRequest.create({ taskId: "t" }),
      { timeoutMs: 300 },
    ),
  ).rejects.toBe(error);
  expect(mockStub.taskSnapshotFilesystem).toHaveBeenCalledTimes(1);
});

test("sandboxWaitUntilReady throttled beyond the deadline throws TimeoutError", async () => {
  const mockStub = {
    sandboxWaitUntilReady: vi.fn().mockRejectedValue(throttled(10)),
  };
  const client = makeTestClient(mockStub);
  await expect(
    client.sandboxWaitUntilReady("ta-1", 300),
  ).rejects.toBeInstanceOf(TimeoutError);
  expect(mockStub.sandboxWaitUntilReady).toHaveBeenCalledTimes(1);
});

test("execWait throttled beyond the deadline throws a deadline error", async () => {
  const mockStub = { taskExecWait: vi.fn().mockRejectedValue(throttled(10)) };
  const client = makeTestClient(mockStub);
  await expect(
    client.execWait("ta-1", "exec-1", Date.now() + 300),
  ).rejects.toThrow("Deadline exceeded while waiting for exec exec-1");
  expect(mockStub.taskExecWait).toHaveBeenCalledTimes(1);
});

test("execPoll throttled beyond the deadline throws a deadline error", async () => {
  const mockStub = { taskExecPoll: vi.fn().mockRejectedValue(throttled(10)) };
  const client = makeTestClient(mockStub);
  await expect(
    client.execPoll("ta-1", "exec-1", Date.now() + 300),
  ).rejects.toThrow("Deadline exceeded while polling for exec exec-1");
  expect(mockStub.taskExecPoll).toHaveBeenCalledTimes(1);
});

function throttleTrailer(retryAfterSecs: number): Metadata {
  const statusBytes = RPCStatus.encode(
    RPCStatus.fromPartial({
      code: Status.RESOURCE_EXHAUSTED,
      message: "server throttled",
      details: [
        Any.fromPartial({
          typeUrl: "type.googleapis.com/modal.client.RPCRetryPolicy",
          value: RPCRetryPolicy.encode(
            RPCRetryPolicy.fromPartial({ retryAfterSecs }),
          ).finish(),
        }),
      ],
    }),
  ).finish();
  const trailer = new Metadata();
  trailer.set("grpc-status-details-bin", Buffer.from(statusBytes));
  return trailer;
}

function makeMiddlewareCall(trailer: Metadata, err?: Error) {
  let metadata: Metadata | undefined;
  const call: any = {
    method: { path: "/test", requestStream: false, responseStream: false },
    request: {},
    requestStream: false,
    responseStream: false,
    async *next(_request: unknown, options: CallOptions) {
      metadata = options.metadata;
      options.onTrailer?.(trailer);
      if (err) throw err;
      yield {};
    },
  };
  return { call, metadata: () => metadata };
}

async function drain(gen: AsyncIterable<unknown>) {
  for await (const _ of gen) {
    // Drain the response.
  }
}

test("throttleMiddleware sends x-throttle-retry-attempt", async () => {
  const { call, metadata } = makeMiddlewareCall(new Metadata());
  await drain(
    throttleMiddleware()(call, {
      metadata: new Metadata({ authorization: "Bearer t" }),
    }),
  );
  expect(metadata()?.get("x-throttle-retry-attempt")).toBe("0");
  expect(metadata()?.get("authorization")).toBe("Bearer t");
});

test("throttleMiddleware sends the throttled retry count on each attempt", async () => {
  const sent: (string | undefined)[] = [];
  const middleware = throttleMiddleware();
  const result = await callWithRetriesOnTransientErrors(async () => {
    const attempt = sent.length;
    const { call, metadata } = makeMiddlewareCall(
      attempt < 2 ? throttleTrailer(0.01) : new Metadata(),
      attempt < 2
        ? new ClientError("/test", Status.RESOURCE_EXHAUSTED, "throttled")
        : undefined,
    );
    try {
      await drain(middleware(call, {}));
    } finally {
      sent.push(metadata()?.get("x-throttle-retry-attempt"));
    }
    return "ok";
  });
  expect(result).toBe("ok");
  expect(sent).toEqual(["0", "1", "2"]);
});

test("throttleMiddleware surfaces a retry policy as ServerThrottledError", async () => {
  const { call } = makeMiddlewareCall(
    throttleTrailer(1.5),
    new ClientError("/test", Status.RESOURCE_EXHAUSTED, "server throttled"),
  );
  const err = await drain(throttleMiddleware()(call, {})).catch((e) => e);
  expect(err).toBeInstanceOf(ServerThrottledError);
  expect(err).toBeInstanceOf(ClientError);
  expect(err.code).toBe(Status.RESOURCE_EXHAUSTED);
  expect(err.retryAfterSecs).toBe(1.5);
});

test("throttleMiddleware surfaces a shutdown detail as TaskShuttingDownError", async () => {
  const statusBytes = RPCStatus.encode(
    RPCStatus.create({
      code: Status.FAILED_PRECONDITION,
      message: "Modal Sandbox is shutting down.",
      details: [
        Any.create({
          typeUrl: "type.modal.com/modal.task_command_router.TaskShuttingDown",
          value: TaskShuttingDown.encode(TaskShuttingDown.create()).finish(),
        }),
      ],
    }),
  ).finish();
  const trailer = new Metadata();
  trailer.set("grpc-status-details-bin", Buffer.from(statusBytes));
  const rejection = new ClientError(
    "/test",
    Status.FAILED_PRECONDITION,
    "Modal Sandbox is shutting down.",
  );

  const { call } = makeMiddlewareCall(trailer, rejection);
  const err = await drain(throttleMiddleware()(call, {})).catch((e) => e);
  expect(err).toBeInstanceOf(TaskShuttingDownError);
  expect(err.code).toBe(Status.FAILED_PRECONDITION);

  const { call: plainCall } = makeMiddlewareCall(new Metadata(), rejection);
  const plainErr = await drain(throttleMiddleware()(plainCall, {})).catch(
    (e) => e,
  );
  expect(plainErr).toBe(rejection);
});

function taskErrorTrailer(detail: TaskErrorDetail): Metadata {
  const statusBytes = RPCStatus.encode(
    RPCStatus.create({
      details: [
        Any.create({
          typeUrl:
            "type.googleapis.com/modal.task_command_router.TaskErrorDetail",
          value: TaskErrorDetail.encode(detail).finish(),
        }),
      ],
    }),
  ).finish();
  const trailer = new Metadata();
  trailer.set("grpc-status-details-bin", Buffer.from(statusBytes));
  return trailer;
}

test("throttleMiddleware surfaces a task error detail on any code", async () => {
  const detail = TaskErrorDetail.create({
    taskState: TaskErrorDetail_TaskState.TASK_STATE_RUNNING,
    requestProgress:
      TaskErrorDetail_RequestProgress.REQUEST_PROGRESS_NOT_STARTED,
  });
  const { call } = makeMiddlewareCall(
    taskErrorTrailer(detail),
    new ClientError("/test", Status.UNAVAILABLE, "can't reach the runtime"),
  );
  const err = await drain(throttleMiddleware()(call, {})).catch((e) => e);
  expect(err).toBeInstanceOf(TaskCommandError);
  expect(err.code).toBe(Status.UNAVAILABLE);
  expect(err.taskErrorDetail).toEqual(detail);
  expect(requestNotStarted(err)).toBe(true);
});

test("execStart attempts that never started leave no uncertainty", async () => {
  const notStarted = new TaskCommandError(
    "/test",
    Status.UNAVAILABLE,
    "can't reach the runtime",
    TaskErrorDetail.create({
      taskState: TaskErrorDetail_TaskState.TASK_STATE_RUNNING,
      requestProgress:
        TaskErrorDetail_RequestProgress.REQUEST_PROGRESS_NOT_STARTED,
    }),
  );
  const rejection = new TaskCommandError(
    "/test",
    Status.FAILED_PRECONDITION,
    "session stopped",
    TaskErrorDetail.create({
      taskState: TaskErrorDetail_TaskState.TASK_STATE_TEARING_DOWN,
      requestProgress:
        TaskErrorDetail_RequestProgress.REQUEST_PROGRESS_NOT_STARTED,
    }),
  );
  const start = vi
    .fn()
    .mockRejectedValueOnce(notStarted)
    .mockRejectedValue(rejection);
  const client = makeTestClient({ taskExecStart: start });
  try {
    await expect(
      client.execStart(TaskExecStartRequest.create({ execId: "exec-1" })),
    ).rejects.toBe(rejection);
    expect(start).toHaveBeenCalledTimes(2);
  } finally {
    client.close();
  }
});

test("throttleMiddleware leaves RESOURCE_EXHAUSTED without a policy alone", async () => {
  const error = new ClientError(
    "/test",
    Status.RESOURCE_EXHAUSTED,
    "no policy",
  );
  const { call } = makeMiddlewareCall(new Metadata(), error);
  await expect(drain(throttleMiddleware()(call, {}))).rejects.toBe(error);
});

// ---------------------------------------------------------------------------
// execStdinWriteStream
// ---------------------------------------------------------------------------

/** One scripted failure for a single TaskExecStdinWriteStream call. */
interface ScriptedFailure {
  /**
   * Payload bytes to accept before throwing `error`. Use `Infinity` with
   * `afterEnd` to consume the whole stream (including End) and then fail,
   * simulating a lost response.
   */
  acceptBytes: number;
  error: Error;
  afterEnd?: boolean;
}

/**
 * In-memory fake of the server side of TaskExecStdinWriteStream and
 * TaskExecStdinStatus, with scripted per-call failures.
 */
class FakeStdinStreamServer {
  buffer: number[] = [];
  closed = false;
  writeStreamCalls = 0;
  statusCalls = 0;
  /** Start offset observed on each TaskExecStdinWriteStream call. */
  startOffsets: number[] = [];
  /** Data message sizes observed on each TaskExecStdinWriteStream call. */
  dataSizes: number[][] = [];
  /** Failures applied to successive calls, in order. */
  failures: ScriptedFailure[];

  constructor(failures: ScriptedFailure[] = []) {
    this.failures = failures;
  }

  stub() {
    return {
      taskExecStdinWriteStream: async (
        requests: AsyncIterable<TaskExecStdinWriteStreamRequest>,
      ) => {
        this.writeStreamCalls++;
        const failure = this.failures.shift();
        let accepted = 0;
        const sizes: number[] = [];
        this.dataSizes.push(sizes);
        for await (const req of requests) {
          if (req.start !== undefined) {
            this.startOffsets.push(req.start.offset);
            this.buffer = this.buffer.slice(0, req.start.offset);
          } else if (req.data !== undefined) {
            if (
              failure !== undefined &&
              !failure.afterEnd &&
              accepted >= failure.acceptBytes
            ) {
              throw failure.error;
            }
            sizes.push(req.data.length);
            this.buffer.push(...req.data);
            accepted += req.data.length;
          } else if (req.end !== undefined) {
            this.closed = true;
          }
        }
        if (failure !== undefined) {
          throw failure.error;
        }
        return {};
      },
      taskExecStdinStatus: async () => {
        this.statusCalls++;
        return TaskExecStdinStatusResponse.create({
          numBytesWritten: this.buffer.length,
          closed: this.closed,
        });
      },
    };
  }
}

function makeStdinStreamClient(server: FakeStdinStreamServer): any {
  return makeTestClient(server.stub());
}

function bytesSource(bytes: Uint8Array): StdinSource {
  return {
    readFrom(offset: number): AsyncIterable<Uint8Array> {
      return (async function* () {
        yield bytes.subarray(offset);
      })();
    },
  };
}

const unavailable = () =>
  new ClientError("/test", Status.UNAVAILABLE, "unavailable");

test("closeWhenIdle lets a stdin upload resume and query its status", async () => {
  const server = new FakeStdinStreamServer([
    { acceptBytes: 4, error: unavailable() },
  ]);
  const client = makeStdinStreamClient(server);
  const data = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const source: StdinSource = {
    async *readFrom(offset) {
      client.closeWhenIdle();
      yield data.subarray(offset);
    },
  };
  await expect(
    client.execStdinWriteStream("ta-1", "ex-1", source, 4),
  ).resolves.toBe(8);
  expect(server.startOffsets).toEqual([0, 4]);
  expect(server.statusCalls).toBe(1);
  expect(new Uint8Array(server.buffer)).toEqual(data);
  expect(client.inFlight).toBe(0);
  expect(client.closed).toBe(true);
});

test("execStdinWriteStream streams start, data chunks, and end", async () => {
  const server = new FakeStdinStreamServer();
  const client = makeStdinStreamClient(server);
  const data = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);

  const total = await client.execStdinWriteStream(
    "ta-1",
    "ex-1",
    bytesSource(data),
    4, // chunkSize
  );

  expect(total).toBe(10);
  expect(server.startOffsets).toEqual([0]);
  expect(server.dataSizes).toEqual([[4, 4, 2]]);
  expect(new Uint8Array(server.buffer)).toEqual(data);
  expect(server.closed).toBe(true);
  expect(server.statusCalls).toBe(0);
});

test("execStdinWriteStream empty source sends start and end only", async () => {
  const server = new FakeStdinStreamServer();
  const client = makeStdinStreamClient(server);

  const total = await client.execStdinWriteStream(
    "ta-1",
    "ex-1",
    bytesSource(new Uint8Array(0)),
    4,
  );

  expect(total).toBe(0);
  expect(server.startOffsets).toEqual([0]);
  expect(server.dataSizes).toEqual([[]]);
  expect(server.buffer).toEqual([]);
  expect(server.closed).toBe(true);
});

test("execStdinWriteStream resumes from reported offset after midstream failure", async () => {
  const server = new FakeStdinStreamServer([
    { acceptBytes: 8, error: unavailable() },
  ]);
  const client = makeStdinStreamClient(server);
  const data = new Uint8Array(12).map((_, i) => i);

  const total = await client.execStdinWriteStream(
    "ta-1",
    "ex-1",
    bytesSource(data),
    4,
  );

  expect(total).toBe(12);
  expect(server.writeStreamCalls).toBe(2);
  expect(server.statusCalls).toBe(1);
  // The second attempt resumed from the server's canonical offset.
  expect(server.startOffsets).toEqual([0, 8]);
  expect(new Uint8Array(server.buffer)).toEqual(data);
  expect(server.closed).toBe(true);
});

test("execStdinWriteStream throws after exhausting resume attempts", async () => {
  // 10 total attempts: the initial one plus 9 resumes.
  const failures = Array.from({ length: 10 }, () => ({
    acceptBytes: 0,
    error: unavailable(),
  }));
  const server = new FakeStdinStreamServer(failures);
  const client = makeStdinStreamClient(server);

  await expect(
    client.execStdinWriteStream(
      "ta-1",
      "ex-1",
      bytesSource(new Uint8Array([1, 2, 3])),
      4,
    ),
  ).rejects.toThrow("unavailable");

  expect(server.writeStreamCalls).toBe(10);
  expect(server.statusCalls).toBe(9);
  expect(server.closed).toBe(false);
});

test("execStdinWriteStream treats closed stream with all bytes written as success", async () => {
  // The server consumes the whole stream (including End) but the response is
  // lost to a transient error.
  const server = new FakeStdinStreamServer([
    { acceptBytes: Infinity, error: unavailable(), afterEnd: true },
  ]);
  const client = makeStdinStreamClient(server);
  const data = new Uint8Array([9, 8, 7, 6, 5]);

  const total = await client.execStdinWriteStream(
    "ta-1",
    "ex-1",
    bytesSource(data),
    4,
  );

  expect(total).toBe(5);
  expect(server.writeStreamCalls).toBe(1);
  expect(server.statusCalls).toBe(1);
  expect(new Uint8Array(server.buffer)).toEqual(data);
  expect(server.closed).toBe(true);
});

test("execStdinWriteStream does not resume on a local source error", async () => {
  const server = new FakeStdinStreamServer();
  const client = makeStdinStreamClient(server);
  // ENOENT-style Node system errors carry a string `code`, which must not be
  // mistaken for a resumable connection error.
  const sourceError = Object.assign(new Error("boom"), { code: "ENOENT" });
  const failingSource = {
    // eslint-disable-next-line require-yield
    async *readFrom(): AsyncIterable<Uint8Array> {
      throw sourceError;
    },
  };

  await expect(
    client.execStdinWriteStream("ta-1", "ex-1", failingSource, 4),
  ).rejects.toThrow("boom");

  expect(server.statusCalls).toBe(0);
});

test("execStdinWriteStream does not resume on FAILED_PRECONDITION", async () => {
  const server = new FakeStdinStreamServer([
    {
      acceptBytes: 0,
      error: new ClientError("/test", Status.FAILED_PRECONDITION, "dropped"),
    },
  ]);
  const client = makeStdinStreamClient(server);

  await expect(
    client.execStdinWriteStream(
      "ta-1",
      "ex-1",
      bytesSource(new Uint8Array([1, 2, 3])),
      4,
    ),
  ).rejects.toThrow("dropped");

  expect(server.writeStreamCalls).toBe(1);
  expect(server.statusCalls).toBe(0);
});

class FakeSandboxStdioServer {
  readOffsets: number[] = [];
  readFds: SandboxStdioFileDescriptor[] = [];
  stdinBuffer: number[] = [];
  stdinClosed = false;

  constructor(
    private readonly output: Partial<
      Record<SandboxStdioFileDescriptor, Uint8Array>
    > = {},
    private readonly opts: {
      chunkSize?: number;
      droppedPrefix?: number;
      failures?: number;
    } = {},
  ) {}

  stub() {
    let failuresRemaining = this.opts.failures ?? 0;
    return {
      sandboxStdioReadV2: (req: SandboxStdioReadV2Request) => {
        this.readOffsets.push(req.offset);
        this.readFds.push(req.fileDescriptor);
        const fail = failuresRemaining > 0;
        if (fail) failuresRemaining--;
        const full = this.output[req.fileDescriptor] ?? new Uint8Array(0);
        const chunkSize = this.opts.chunkSize || full.length;
        let offset = Math.max(req.offset, this.opts.droppedPrefix ?? 0);
        return (async function* () {
          while (offset < full.length) {
            const end = Math.min(offset + chunkSize, full.length);
            yield SandboxStdioReadV2Response.create({
              data: full.subarray(offset, end),
              startingOffset: offset,
            });
            offset = end;
            if (fail) throw unavailable();
          }
        })();
      },
      sandboxStdinWriteV2: async (req: SandboxStdinWriteV2Request) => {
        this.stdinBuffer = this.stdinBuffer.slice(0, req.offset);
        this.stdinBuffer.push(...req.data);
        if (req.eof) this.stdinClosed = true;
        return {};
      },
    };
  }
}

function makeSandboxStdioClient(server: FakeSandboxStdioServer): any {
  const client = Object.create(TaskCommandRouterClientImpl.prototype) as any;
  client.stub = server.stub();
  client.logger = mockLogger;
  client.closed = false;
  // The stdio streams take part in the idle-release bookkeeping. A channel that
  // is already there keeps beginOp from dialling, and a zero timeout keeps
  // endOp from scheduling a release.
  client.channel = {};
  client.liveStreams = new Set();
  client.generation = 0;
  client.inFlight = 0;
  client.idle = new IdleCountdown();
  client.idleTimeoutMs = 0;
  return client;
}

function deterministicBytes(n: number): Uint8Array {
  return new Uint8Array(n).map((_, i) => i % 251);
}

async function collectStdio(
  stream: AsyncIterable<SandboxStdioReadV2Response>,
): Promise<Uint8Array> {
  const chunks: number[] = [];
  for await (const item of stream) {
    chunks.push(...item.data);
  }
  return new Uint8Array(chunks);
}

test("sandboxStdioReadV2 does not reopen when the caller aborts mid-backoff", async () => {
  let opens = 0;
  const client = Object.create(TaskCommandRouterClientImpl.prototype) as any;
  client.logger = mockLogger;
  client.closed = false;
  client.channel = {};
  client.liveStreams = new Set();
  client.generation = 0;
  client.inFlight = 0;
  client.idle = new IdleCountdown();
  client.idleTimeoutMs = 0;
  client.stub = {
    sandboxStdioReadV2: () => {
      opens++;
      return (async function* () {
        throw new ClientError("/test", Status.UNAVAILABLE, "unavailable");
        yield SandboxStdioReadV2Response.create({});
      })();
    },
  };

  const caller = new AbortController();
  const stream = client.sandboxStdioReadV2(
    "ta-1",
    FileDescriptor.FILE_DESCRIPTOR_STDOUT,
    caller.signal,
  );
  let chunks = 0;
  const drained = (async () => {
    for await (const _ of stream) {
      chunks++;
    }
  })().catch(() => undefined);

  await new Promise((resolve) => globalThis.setTimeout(resolve, 5));
  caller.abort();

  const started = Date.now();
  await drained;
  expect(chunks).toBe(0);
  expect(Date.now() - started).toBeLessThan(1000);
  expect(opens).toBe(1);
});

test("sandboxStdioReadV2 does not retry a call the caller aborted", async () => {
  let opens = 0;
  const client = Object.create(TaskCommandRouterClientImpl.prototype) as any;
  client.logger = mockLogger;
  client.closed = false;
  client.channel = {};
  client.liveStreams = new Set();
  client.generation = 0;
  client.inFlight = 0;
  client.idle = new IdleCountdown();
  client.idleTimeoutMs = 0;
  client.stub = {
    sandboxStdioReadV2: (_req: unknown, opts: { signal?: AbortSignal }) => {
      opens++;
      return (async function* () {
        await new Promise((_resolve, reject) => {
          opts.signal?.addEventListener(
            "abort",
            () => reject(new ClientError("/test", Status.CANCELLED, "cancel")),
            { once: true },
          );
        });
        yield SandboxStdioReadV2Response.create({});
      })();
    },
  };

  const caller = new AbortController();
  const stream = client.sandboxStdioReadV2(
    "ta-1",
    FileDescriptor.FILE_DESCRIPTOR_STDOUT,
    caller.signal,
  );
  let chunks = 0;
  const drained = (async () => {
    for await (const _ of stream) {
      chunks++;
    }
  })().catch(() => undefined);

  await new Promise((resolve) => globalThis.setTimeout(resolve, 50));
  expect(opens).toBe(1);

  const started = Date.now();
  caller.abort();
  await drained;
  expect(chunks).toBe(0);
  expect(Date.now() - started).toBeLessThan(1000);
  expect(opens).toBe(1);
});

test("sandboxStdioReadV2 streams the whole buffer in one call", async () => {
  const stdout = deterministicBytes(5000);
  const server = new FakeSandboxStdioServer(
    {
      [SandboxStdioFileDescriptor.SANDBOX_STDIO_FILE_DESCRIPTOR_STDOUT]: stdout,
    },
    { chunkSize: 1000 },
  );
  const client = makeSandboxStdioClient(server);

  const got = await collectStdio(
    client.sandboxStdioReadV2("ta-1", FileDescriptor.FILE_DESCRIPTOR_STDOUT),
  );

  expect(got).toEqual(stdout);
  expect(server.readOffsets).toEqual([0]);
});

test("sandboxStdioReadV2 resumes from the next byte after a transient error", async () => {
  const stdout = deterministicBytes(5000);
  const server = new FakeSandboxStdioServer(
    {
      [SandboxStdioFileDescriptor.SANDBOX_STDIO_FILE_DESCRIPTOR_STDOUT]: stdout,
    },
    { chunkSize: 1000, failures: 1 },
  );
  const client = makeSandboxStdioClient(server);

  const got = await collectStdio(
    client.sandboxStdioReadV2("ta-1", FileDescriptor.FILE_DESCRIPTOR_STDOUT),
  );

  expect(got).toEqual(stdout);
  expect(server.readOffsets).toEqual([0, 1000]);
});

test("sandboxStdioReadV2 reopens a released stream without retrying it", async () => {
  const staleNext = vi
    .fn()
    .mockResolvedValueOnce({
      done: false,
      value: SandboxStdioReadV2Response.create({
        data: new Uint8Array([1]),
        startingOffset: 0,
      }),
    })
    .mockRejectedValue(new ClientError("/test", Status.UNAVAILABLE, "stale"));
  const replacementNext = vi.fn().mockResolvedValue({ done: true });
  const readOffsets: number[] = [];
  const client = makeSandboxStdioClient(new FakeSandboxStdioServer());
  client.logger = { ...mockLogger, debug: vi.fn() };
  client.stub = {
    sandboxStdioReadV2: (req: SandboxStdioReadV2Request) => {
      readOffsets.push(req.offset);
      const next = req.offset === 0 ? staleNext : replacementNext;
      return { [Symbol.asyncIterator]: () => ({ next }) };
    },
  };

  const iterable = client.sandboxStdioReadV2(
    "ta-1",
    FileDescriptor.FILE_DESCRIPTOR_STDOUT,
  );
  const stream = iterable[Symbol.asyncIterator]();
  const first = await stream.next();
  expect(first).toMatchObject({
    done: false,
    value: { data: new Uint8Array([1]) },
  });

  // Model the reconnect performed after the idle countdown releases the old
  // channel. The next pull must replace its stream before touching it.
  client.generation++;

  await expect(stream.next()).resolves.toEqual({
    done: true,
    value: undefined,
  });
  expect(staleNext).toHaveBeenCalledTimes(1);
  expect(replacementNext).toHaveBeenCalledTimes(1);
  expect(readOffsets).toEqual([0, 1]);
  expect(client.logger.debug).not.toHaveBeenCalled();
});

test("sandboxStdioReadV2 rebases the resume offset onto the worker's starting offset", async () => {
  const stdout = deterministicBytes(5000);
  const server = new FakeSandboxStdioServer(
    {
      [SandboxStdioFileDescriptor.SANDBOX_STDIO_FILE_DESCRIPTOR_STDOUT]: stdout,
    },
    { chunkSize: 1000, droppedPrefix: 1500, failures: 1 },
  );
  const client = makeSandboxStdioClient(server);

  const got = await collectStdio(
    client.sandboxStdioReadV2("ta-1", FileDescriptor.FILE_DESCRIPTOR_STDOUT),
  );

  expect(got).toEqual(stdout.subarray(1500));
  expect(server.readOffsets).toEqual([0, 2500]);
});

test("sandboxStdioReadV2 maps stderr onto the Sandbox stdio descriptor", async () => {
  const stderr = deterministicBytes(64);
  const server = new FakeSandboxStdioServer({
    [SandboxStdioFileDescriptor.SANDBOX_STDIO_FILE_DESCRIPTOR_STDERR]: stderr,
  });
  const client = makeSandboxStdioClient(server);

  const got = await collectStdio(
    client.sandboxStdioReadV2("ta-1", FileDescriptor.FILE_DESCRIPTOR_STDERR),
  );

  expect(got).toEqual(stderr);
  expect(server.readFds).toEqual([
    SandboxStdioFileDescriptor.SANDBOX_STDIO_FILE_DESCRIPTOR_STDERR,
  ]);
});

test("sandboxStdioReadV2 rejects descriptors without a Sandbox stdio equivalent", async () => {
  const server = new FakeSandboxStdioServer();
  const client = makeSandboxStdioClient(server);

  await expect(
    collectStdio(
      client.sandboxStdioReadV2("ta-1", FileDescriptor.FILE_DESCRIPTOR_INFO),
    ),
  ).rejects.toThrow("Unsupported file descriptor");
});

test("sandboxStdinWriteV2 writes at the given offset and closes on eof", async () => {
  const server = new FakeSandboxStdioServer();
  const client = makeSandboxStdioClient(server);

  await client.sandboxStdinWriteV2("ta-1", 0, new Uint8Array([1, 2, 3]), false);
  await client.sandboxStdinWriteV2("ta-1", 3, new Uint8Array(0), true);

  expect(new Uint8Array(server.stdinBuffer)).toEqual(new Uint8Array([1, 2, 3]));
  expect(server.stdinClosed).toBe(true);
});

test("refreshJwt recovers after transient failure", async () => {
  let callCount = 0;
  const mockServerClient = {
    taskGetCommandRouterAccess: vi.fn().mockImplementation(async () => {
      callCount++;
      if (callCount === 1) {
        throw new Error("Transient network error");
      }
      return {
        url: "https://example.com",
        jwt: mockJwt(Math.floor(Date.now() / 1000) + 3600),
      };
    }),
  };

  const client = makeTestClient(undefined);
  client.serverClient = mockServerClient;
  // The V1 access path, which is what this mock implements.
  client.isV2 = false;
  client.taskId = "test-task";
  client.serverUrl = "https://example.com";
  client.jwt = mockJwt(0); // Expired JWT
  client.jwtExp = 0; // Expired, so refresh will attempt
  client.jwtRefreshLock = Promise.resolve();
  client.logger = mockLogger;
  client.closed = false;

  const refreshJwt = client.refreshJwt.bind(client);

  await expect(refreshJwt()).rejects.toThrow("Transient network error");
  expect(callCount).toBe(1);

  await expect(refreshJwt()).resolves.not.toThrow();
  expect(callCount).toBe(2);
});

// A connection nobody ever uses still has to go back: the countdown starts when
// the client is built, not when its first operation finishes.
test("an unused command router client releases its connection", async () => {
  let closed = false;
  const client: any = new TaskCommandRouterClientImpl(
    undefined as any, // serverClient: never reached, nothing is called
    "ta-1",
    "sb-1",
    true,
    "https://example.com",
    "fake-jwt",
    () =>
      ({
        close() {
          closed = true;
        },
      }) as any,
    mockLogger as any,
    20, // give the connection back 20ms after it goes idle
  );
  expect(client).toBeDefined();

  const deadline = Date.now() + 2000;
  while (!closed && Date.now() < deadline) {
    await new Promise((resolve) => globalThis.setTimeout(resolve, 10));
  }
  expect(closed).toBe(true);
});

function makePersistentTestClient(
  stub: unknown,
  checkSessionAlive: (markExpired: boolean) => Promise<void>,
): PersistentCommandRouterClient {
  return new PersistentCommandRouterClient(
    makeTestClient(stub),
    checkSessionAlive,
  );
}

test("execWait translates TASK_SHUTDOWN stopReason via checkSessionAlive", async () => {
  const check = vi.fn(async (markExpired: boolean) => {
    expect(markExpired).toBe(true);
    throw new SandboxPaused("paused");
  });
  const client = makePersistentTestClient(
    {
      taskExecWait: vi.fn(async () =>
        TaskExecWaitResponse.create({
          signal: 9,
          stopReason: TaskExecStopReason.TASK_EXEC_STOP_REASON_TASK_SHUTDOWN,
        }),
      ),
    },
    check,
  );
  await expect(client.execWait("ta-1", "ex-1")).rejects.toThrow(SandboxPaused);
  expect(check).toHaveBeenCalledTimes(1);
});

test("execPoll translates TASK_SHUTDOWN stopReason via checkSessionAlive", async () => {
  const check = vi.fn(async (markExpired: boolean) => {
    expect(markExpired).toBe(true);
    throw new SandboxTerminatedError("terminated");
  });
  const client = makePersistentTestClient(
    {
      taskExecPoll: vi.fn(async () =>
        TaskExecPollResponse.create({
          signal: 15,
          stopReason: TaskExecStopReason.TASK_EXEC_STOP_REASON_TASK_SHUTDOWN,
        }),
      ),
    },
    check,
  );
  await expect(client.execPoll("ta-1", "ex-1")).rejects.toThrow(
    SandboxTerminatedError,
  );
  expect(check).toHaveBeenCalledTimes(1);
});

test("execWait checks session liveness on NotFound and FailedPrecondition", async () => {
  for (const status of [Status.NOT_FOUND, Status.FAILED_PRECONDITION]) {
    const check = vi.fn(async (markExpired: boolean) => {
      expect(markExpired).toBe(false);
      throw new SandboxPaused("paused");
    });
    const client = makePersistentTestClient(
      {
        taskExecWait: vi.fn(async () => {
          throw new ClientError("/TaskExecWait", status, "gone");
        }),
      },
      check,
    );
    await expect(client.execWait("ta-1", "ex-1")).rejects.toThrow(
      SandboxPaused,
    );
    expect(check).toHaveBeenCalledTimes(1);
  }
});

test("execWait checks session liveness after 3 consecutive non-deadline transient errors", async () => {
  const check = vi.fn(async (markExpired: boolean) => {
    expect(markExpired).toBe(false);
    throw new SandboxPaused("worker lost");
  });
  let calls = 0;
  const client = makePersistentTestClient(
    {
      taskExecWait: vi.fn(async () => {
        calls++;
        throw new ClientError(
          "/TaskExecWait",
          Status.UNAVAILABLE,
          "worker gone",
        );
      }),
    },
    check,
  );
  await expect(client.execWait("ta-1", "ex-1")).rejects.toThrow(SandboxPaused);
  expect(calls).toBe(3);
  expect(check).toHaveBeenCalledTimes(1);
});

test("execWait checks session liveness after elapsed time on DEADLINE_EXCEEDED retries", async () => {
  const check = vi.fn(async (markExpired: boolean) => {
    expect(markExpired).toBe(false);
    throw new SandboxPaused("worker hung");
  });
  let now = 1_000_000;
  const perfNowSpy = vi.spyOn(performance, "now").mockImplementation(() => now);
  try {
    let calls = 0;
    const client = makePersistentTestClient(
      {
        taskExecWait: vi.fn(async () => {
          calls++;
          now += 60_000;
          throw new ClientError(
            "/TaskExecWait",
            Status.DEADLINE_EXCEEDED,
            "60s attempt timed out",
          );
        }),
      },
      check,
    );
    await expect(client.execWait("ta-1", "ex-1")).rejects.toThrow(
      SandboxPaused,
    );
    expect(calls).toBe(1);
    expect(check).toHaveBeenCalledTimes(1);
  } finally {
    perfNowSpy.mockRestore();
  }
});

test("execWait and execPoll check session liveness on closed router unless handle is closed", async () => {
  const checkOpen = vi.fn(async (markExpired: boolean) => {
    expect(markExpired).toBe(false);
    throw new SandboxPaused("session replaced");
  });
  const inner1 = makeTestClient({});
  inner1.closeWhenIdle();
  const openHandleClient = new PersistentCommandRouterClient(
    inner1,
    checkOpen,
    () => false,
  );
  await expect(openHandleClient.execWait("ta-1", "ex-1")).rejects.toThrow(
    SandboxPaused,
  );
  await expect(openHandleClient.execPoll("ta-1", "ex-1")).rejects.toThrow(
    SandboxPaused,
  );
  expect(checkOpen).toHaveBeenCalledTimes(2);

  const checkClosed = vi.fn(async () => {
    throw new SandboxPaused("should not probe");
  });
  const inner2 = makeTestClient({});
  inner2.closeWhenIdle();
  const closedHandleClient = new PersistentCommandRouterClient(
    inner2,
    checkClosed,
    () => true,
  );
  await expect(closedHandleClient.execWait("ta-1", "ex-1")).rejects.toThrow(
    ClientClosedError,
  );
  await expect(closedHandleClient.execPoll("ta-1", "ex-1")).rejects.toThrow(
    ClientClosedError,
  );
  expect(checkClosed).not.toHaveBeenCalled();
});

test("execPoll checks session liveness on every retryable status once retries exhaust", async () => {
  for (const status of [
    Status.NOT_FOUND,
    Status.FAILED_PRECONDITION,
    Status.UNAVAILABLE,
    Status.INTERNAL,
    Status.UNKNOWN,
    Status.CANCELLED,
  ]) {
    const check = vi.fn(async (markExpired: boolean) => {
      expect(markExpired).toBe(false);
      throw new SandboxPaused("paused");
    });
    const inner = makeTestClient({
      taskExecPoll: vi.fn(async () => {
        throw new ClientError("/TaskExecPoll", status, "router failure");
      }),
    });
    const origRetry = inner.callWithRetries.bind(inner);
    inner.callWithRetries = (
      fn: () => Promise<unknown>,
      _baseDelayMs: number,
      _delayFactor: number,
      _maxRetries: number,
      ...rest: unknown[]
    ) => origRetry(fn, 0, 1, 1, ...rest);
    const client = new PersistentCommandRouterClient(inner, check);
    await expect(client.execPoll("ta-1", "ex-1")).rejects.toThrow(
      SandboxPaused,
    );
    expect(check).toHaveBeenCalledTimes(1);
  }
});

test("execTerminate checks session liveness on errors and closed router unless handle is closed", async () => {
  // Closed router with open handle -> probes liveness and surfaces SandboxPaused.
  const innerClosed = makeTestClient({});
  await innerClosed.closeWhenIdle();
  const checkOpen = vi.fn(async (markExpired: boolean) => {
    expect(markExpired).toBe(false);
    throw new SandboxPaused("paused");
  });
  const openHandleClient = new PersistentCommandRouterClient(
    innerClosed,
    checkOpen,
    () => false,
  );
  await expect(openHandleClient.execTerminate("ta-1", "ex-1")).rejects.toThrow(
    SandboxPaused,
  );
  expect(checkOpen).toHaveBeenCalledTimes(1);

  // Closed handle (detached) -> propagates ClientClosedError without probing.
  const checkClosed = vi.fn(async () => {
    throw new SandboxPaused("paused");
  });
  const closedHandleClient = new PersistentCommandRouterClient(
    innerClosed,
    checkClosed,
    () => true,
  );
  await expect(
    closedHandleClient.execTerminate("ta-1", "ex-1"),
  ).rejects.toThrow(ClientClosedError);
  expect(checkClosed).not.toHaveBeenCalled();

  // Status errors -> probes liveness and surfaces SandboxPaused.
  for (const status of [
    Status.NOT_FOUND,
    Status.FAILED_PRECONDITION,
    Status.UNAVAILABLE,
    Status.INTERNAL,
    Status.UNKNOWN,
    Status.CANCELLED,
    Status.DEADLINE_EXCEEDED,
  ]) {
    const check = vi.fn(async (markExpired: boolean) => {
      expect(markExpired).toBe(false);
      throw new SandboxPaused("paused");
    });
    const inner = makeTestClient({
      taskExecTerminate: vi.fn(async () => {
        throw new ClientError("/TaskExecTerminate", status, "router failure");
      }),
    });
    const origRetry = inner.callWithRetries.bind(inner);
    inner.callWithRetries = (
      fn: () => Promise<unknown>,
      _baseDelayMs: number,
      _delayFactor: number,
      _maxRetries: number,
      ...rest: unknown[]
    ) => origRetry(fn, 0, 1, 1, ...rest);
    const client = new PersistentCommandRouterClient(inner, check);
    await expect(client.execTerminate("ta-1", "ex-1")).rejects.toThrow(
      SandboxPaused,
    );
    expect(check).toHaveBeenCalledTimes(1);
  }

  // Live session -> re-throws original router error.
  const checkAlive = vi.fn(async () => {});
  const innerAlive = makeTestClient({
    taskExecTerminate: vi.fn(async () => {
      throw new ClientError(
        "/TaskExecTerminate",
        Status.NOT_FOUND,
        "exec gone",
      );
    }),
  });
  const aliveClient = new PersistentCommandRouterClient(innerAlive, checkAlive);
  await expect(aliveClient.execTerminate("ta-1", "ex-1")).rejects.toThrow(
    ClientError,
  );
  expect(checkAlive).toHaveBeenCalledTimes(1);
});
