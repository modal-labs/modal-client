import { ClientError, Status } from "nice-grpc";
import { isRetryableGrpc } from "./client";
import { setTimeout } from "timers/promises";
import {
  FileDescriptor,
  GenericResult,
  GenericResult_GenericStatus,
  SxSandboxCreateConnectTokenRequest,
  SxSandboxCreateRequest,
  SxSandboxGetRequest,
  type SxSandboxInfo,
  SxSandboxPauseRequest,
  SxSandboxResumeRequest,
  type SxSandboxSessionAccess,
  type SxSandboxSessionStopped,
  type SxSandboxSessionWait,
  SxSandboxSessionWaitStartRequest,
  SxSandboxSessionWaitStopRequest,
  SxSandboxTagsGetRequest,
  SxSandboxTerminateRequest,
  SxSandboxTunnelsListRequest,
} from "../proto/modal_proto/api";
import {
  type TaskExecPollResponse,
  type TaskExecStartRequest,
  TaskExecStopReason,
  type TaskExecWaitResponse,
  TaskErrorDetail_TaskState,
} from "../proto/modal_proto/task_command_router";
import type { App } from "./app";
import type { ModalClient } from "./client";
import {
  AlreadyExistsError,
  ClientClosedError,
  ConflictError,
  ExecutionError,
  InvalidError,
  RemoteError,
  SandboxPaused,
  SandboxTerminatedError,
  SnapshotCreationError,
  TimeoutError,
} from "./errors";
import { Image } from "./image";
import type { ExperimentalOutboundPolicy } from "./experimental_outbound_policy";
import {
  type SandboxCreateConnectCredentials,
  type SandboxCreateParams,
  type SandboxExperimentalGetExitSnapshotParams,
  type SandboxMountImageParams,
  type SandboxReloadVolumesParams,
  type SandboxSnapshotDirectoryParams,
  type SandboxSnapshotFilesystemParams,
  type SandboxStatus,
  type SandboxUpdateNetworkPolicyParams,
  type Tunnel,
  buildSandboxCreateV2RequestProto,
  DRAIN_TIMEOUT_SECS_OPTION,
  getReturnCode,
  SESSION_IDLE_TIMEOUT_OPTION,
  SESSION_TIMEOUT_OPTION,
  hydrateSandboxSecrets,
  warnDeprecatedNetworkParams,
} from "./sandbox";
import {
  type SandboxImpl,
  type SidecarCreateRequest,
  type SidecarCreateResult,
  tunnelsFromProtos,
} from "./sandbox_common";
import {
  SandboxImplV2,
  inputStreamSbV2,
  outputStreamSbV2,
} from "./sandbox_impl_v2";
import type { SandboxSnapshot } from "./sandbox_snapshot";
import { resolvableSecrets, secretSources } from "./secret";
import {
  decodeTextIter,
  type ModalReadStream,
  type ModalWriteStream,
  streamConsumingIter,
  toModalReadStream,
  toModalWriteStream,
} from "./streams";
import {
  type CommandRouterAccess,
  type ExecCommandRouterClient,
  requestNotStarted,
  TaskCommandError,
  TaskShuttingDownError,
  type TaskCommandRouterClientImpl,
} from "./task_command_router_client";
import type { SandboxLogFilters } from "./logs";

/**
 * Default lifetime limits of each session of a persistent Sandbox. A session
 * that hits one is paused.
 *
 * @internal
 * @hidden
 */
export const PERSISTENT_SANDBOX_SESSION_TIMEOUT_MS = 60 * 60 * 1000;
/** @internal @hidden */
export const PERSISTENT_SANDBOX_SESSION_IDLE_TIMEOUT_MS = 5 * 60 * 1000;
/**
 * How long a session lets running commands finish before it stops, by default
 * and at most.
 *
 * @internal
 * @hidden
 */
export const PERSISTENT_SANDBOX_DRAIN_TIMEOUT_MS = 60 * 1000;
/** @internal @hidden */
export const PERSISTENT_SANDBOX_MAX_DRAIN_TIMEOUT_MS = 10 * 60 * 1000;

/**
 * The duration the experimental option `name` sets, in milliseconds, or
 * `defaultMs` when it is unset. The option is a positive whole number of
 * seconds, at most `maxMs` when given.
 */
function persistentOptionMs(
  options: Record<string, any> | undefined,
  name: string,
  defaultMs: number,
  maxMs = Infinity,
): number {
  const value: unknown = options?.[name];
  if (value === undefined) {
    return defaultMs;
  }
  if (
    typeof value !== "number" ||
    !Number.isInteger(value) ||
    value <= 0 ||
    value * 1000 > maxMs
  ) {
    const range =
      maxMs === Infinity
        ? "a positive whole number"
        : `a whole number between 1 and ${maxMs / 1000}`;
    throw new InvalidError(
      `Experimental option "${name}" must be ${range}, got ${String(value)}.`,
    );
  }
  return value * 1000;
}

// Resuming is UNAVAILABLE while the previous session drains and saves its
// state, or another resume is in progress, so it is retried for the longest
// drain plus time to save the state.
const RESUME_RETRY_TIMEOUT_MS =
  PERSISTENT_SANDBOX_MAX_DRAIN_TIMEOUT_MS + 10 * 60 * 1000;
// Pausing is UNAVAILABLE while a session is starting, so it is retried this
// long.
const PAUSE_RETRY_TIMEOUT_MS = 120_000;
// Busy retries back off between these delays.
const BUSY_RETRY_MIN_DELAY_MS = 1000;
const BUSY_RETRY_MAX_DELAY_MS = 10_000;

/**
 * Call `call` until it succeeds, retrying retryable errors until `deadlineMs`.
 * Only for calls that are idempotent. It backs off on its own, so `call`
 * should disable the client's per-call retries.
 */
async function retryWhileBusy<T>(
  deadlineMs: number,
  call: () => Promise<T>,
): Promise<T> {
  let delayMs = BUSY_RETRY_MIN_DELAY_MS;
  while (true) {
    try {
      return await call();
    } catch (err) {
      if (!isRetryableGrpc(err) || Date.now() > deadlineMs) {
        throw err;
      }
    }
    await setTimeout(delayMs);
    delayMs = Math.min(delayMs * 2, BUSY_RETRY_MAX_DELAY_MS);
  }
}

// Maximum delay honored from a server `pollAfterMs` hint.
const MAX_POLL_AFTER_MS = 30_000;
// Client timeout for ~50s server-side long-poll RPCs (`WaitStart` / `WaitStop`).
const LONG_POLL_TIMEOUT_MS = 65_000;
// Default delay between `SxSandboxResume` retries on `waitResume` when the server omits `pollAfterMs`.
const DEFAULT_WAIT_RESUME_DELAY_MS = 1_000;

function pollSleepMs(
  wait: SxSandboxSessionWait,
  deadlineMs: number | undefined,
  defaultMs = 0,
): number {
  let delayMs = wait.pollAfterMs ?? defaultMs;
  delayMs = Math.min(Math.max(delayMs, 0), MAX_POLL_AFTER_MS);
  if (deadlineMs !== undefined) {
    delayMs = Math.min(delayMs, Math.max(0, deadlineMs - Date.now()));
  }
  return delayMs;
}

function waitCallOptions(
  deadlineMs: number | undefined,
  firstAttempt: boolean,
): { options: { timeoutMs: number; retries?: number }; remainingMs?: number } {
  if (deadlineMs === undefined) {
    return { options: { timeoutMs: LONG_POLL_TIMEOUT_MS } };
  }
  const remaining = deadlineMs - Date.now();
  if (remaining <= 0 && firstAttempt) {
    return {
      options: { timeoutMs: 5_000, retries: 0 },
      remainingMs: 0,
    };
  }
  const clamped = Math.max(1, remaining);
  return {
    options: {
      timeoutMs: Math.min(LONG_POLL_TIMEOUT_MS, clamped),
      retries: 0,
    },
    remainingMs: clamped,
  };
}

function isDeadlineExceeded(err: unknown): boolean {
  return (
    err instanceof TimeoutError ||
    (err instanceof ClientError && err.code === Status.DEADLINE_EXCEEDED)
  );
}

// How often wait() checks whether the persistent Sandbox has been terminated.
const WAIT_POLL_INTERVAL_MS = 1000;

const TERMINATED_RESULT = GenericResult.create({
  status: GenericResult_GenericStatus.GENERIC_STATUS_TERMINATED,
});
/** How many times one operation resumes a session that stopped while the operation was being sent. */
const MAX_RESUMES_PER_OPERATION = 3;
const PAUSED_MESSAGE =
  "The current Sandbox session has stopped or is shutting down. Call experimentalResume() and retry.";

/** Errors caused by the caller rather than by the session, which a new session can't fix. */
function isNonRecoverableError(err: unknown): boolean {
  return (
    err instanceof InvalidError ||
    err instanceof SandboxTerminatedError ||
    err instanceof ClientClosedError
  );
}

const STOPPING_TASK_STATES: ReadonlySet<TaskErrorDetail_TaskState> = new Set([
  TaskErrorDetail_TaskState.TASK_STATE_DRAINING,
  TaskErrorDetail_TaskState.TASK_STATE_TEARING_DOWN,
  TaskErrorDetail_TaskState.TASK_STATE_FINISHED,
]);

/** Whether the server said the session takes no new work. */
function sessionStopping(err: unknown): boolean {
  if (err instanceof TaskShuttingDownError) return true;
  const taskState =
    err instanceof TaskCommandError
      ? err.taskErrorDetail?.taskState
      : undefined;
  return taskState !== undefined && STOPPING_TASK_STATES.has(taskState);
}

function canReportPaused(err: unknown): boolean {
  return sessionStopping(err) || !isNonRecoverableError(err);
}

const SESSION_LIVENESS_CHECK_INTERVAL = 3;
const SESSION_LIVENESS_TIME_PROBE_INITIAL_MS = 60_000;
const SESSION_LIVENESS_TIME_PROBE_MAX_MS = 300_000;
// Per-call timeout for advisory session liveness probes (`WaitStart` with `waitUntilReady: false`).
const LIVENESS_PROBE_TIMEOUT_MS = 10_000;

/** @internal @hidden */
export type SessionLivenessChecker = (
  markExpired: boolean,
  timeoutMs?: number,
) => Promise<void>;

/**
 * Wraps a {@link TaskCommandRouterClientImpl} for a persistent Sandbox session,
 * translating session teardown and prolonged transient failures during
 * `execPoll`/`execWait` into `SandboxPaused` or `SandboxTerminatedError`.
 *
 * @internal
 * @hidden
 */
export class PersistentCommandRouterClient implements ExecCommandRouterClient {
  readonly #inner: TaskCommandRouterClientImpl;
  readonly #checkSessionAlive: SessionLivenessChecker;
  readonly #isHandleClosed: () => boolean;

  constructor(
    inner: TaskCommandRouterClientImpl,
    checkSessionAlive: SessionLivenessChecker,
    isHandleClosed: () => boolean = () => false,
  ) {
    this.#inner = inner;
    this.#checkSessionAlive = checkSessionAlive;
    this.#isHandleClosed = isHandleClosed;
  }

  async #checkLivenessWithDeadline(
    markExpired: boolean,
    deadline: number | null,
    execId: string,
    opName: string,
  ): Promise<void> {
    if (deadline === null) {
      await this.#checkSessionAlive(markExpired);
      return;
    }
    const remainingMs = deadline - Date.now();
    if (remainingMs <= 0) {
      throw new Error(`Deadline exceeded while ${opName} for exec ${execId}`);
    }
    await this.#checkSessionAlive(markExpired, remainingMs);
    if (Date.now() >= deadline) {
      throw new Error(`Deadline exceeded while ${opName} for exec ${execId}`);
    }
  }

  execStart(
    ...args: Parameters<TaskCommandRouterClientImpl["execStart"]>
  ): ReturnType<TaskCommandRouterClientImpl["execStart"]> {
    return this.#inner.execStart(...args);
  }

  execStdioRead(
    ...args: Parameters<TaskCommandRouterClientImpl["execStdioRead"]>
  ): ReturnType<TaskCommandRouterClientImpl["execStdioRead"]> {
    return this.#inner.execStdioRead(...args);
  }

  execStdinWrite(
    ...args: Parameters<TaskCommandRouterClientImpl["execStdinWrite"]>
  ): ReturnType<TaskCommandRouterClientImpl["execStdinWrite"]> {
    return this.#inner.execStdinWrite(...args);
  }

  execStdinStatus(
    ...args: Parameters<TaskCommandRouterClientImpl["execStdinStatus"]>
  ): ReturnType<TaskCommandRouterClientImpl["execStdinStatus"]> {
    return this.#inner.execStdinStatus(...args);
  }

  execStdinWriteStream(
    ...args: Parameters<TaskCommandRouterClientImpl["execStdinWriteStream"]>
  ): ReturnType<TaskCommandRouterClientImpl["execStdinWriteStream"]> {
    return this.#inner.execStdinWriteStream(...args);
  }

  async execTerminate(
    ...args: Parameters<TaskCommandRouterClientImpl["execTerminate"]>
  ): Promise<void> {
    try {
      await this.#inner.execTerminate(...args);
    } catch (err) {
      if (err instanceof ClientClosedError) {
        if (!this.#isHandleClosed()) {
          await this.#checkSessionAlive(false);
        }
        throw err;
      }
      if (
        err instanceof ClientError &&
        (err.code === Status.NOT_FOUND ||
          err.code === Status.FAILED_PRECONDITION ||
          err.code === Status.UNAVAILABLE ||
          err.code === Status.INTERNAL ||
          err.code === Status.UNKNOWN ||
          err.code === Status.CANCELLED ||
          err.code === Status.DEADLINE_EXCEEDED)
      ) {
        await this.#checkSessionAlive(false);
      }
      throw err;
    }
  }

  async execPoll(
    taskId: string,
    execId: string,
    deadline: number | null = null,
  ): Promise<TaskExecPollResponse> {
    try {
      const resp = await this.#inner.execPoll(taskId, execId, deadline);
      if (
        resp.stopReason ===
        TaskExecStopReason.TASK_EXEC_STOP_REASON_TASK_SHUTDOWN
      ) {
        await this.#checkLivenessWithDeadline(
          true,
          deadline,
          execId,
          "polling",
        );
      }
      return resp;
    } catch (err) {
      if (err instanceof ClientClosedError) {
        if (!this.#isHandleClosed()) {
          await this.#checkLivenessWithDeadline(
            false,
            deadline,
            execId,
            "polling",
          );
        }
        throw err;
      }
      if (
        err instanceof ClientError &&
        (err.code === Status.NOT_FOUND ||
          err.code === Status.FAILED_PRECONDITION ||
          err.code === Status.UNAVAILABLE ||
          err.code === Status.INTERNAL ||
          err.code === Status.UNKNOWN ||
          err.code === Status.CANCELLED)
      ) {
        await this.#checkLivenessWithDeadline(
          false,
          deadline,
          execId,
          "polling",
        );
      }
      throw err;
    }
  }

  async execWait(
    taskId: string,
    execId: string,
    deadline: number | null = null,
    signal?: AbortSignal,
  ): Promise<TaskExecWaitResponse> {
    let nextLivenessProbe = SESSION_LIVENESS_CHECK_INTERVAL;
    let livenessProbeGap = SESSION_LIVENESS_CHECK_INTERVAL;
    let timeProbeGapMs = SESSION_LIVENESS_TIME_PROBE_INITIAL_MS;
    let nextTimeProbeMs = timeProbeGapMs;
    const onTransientError = async (
      consecutiveFailures: number,
      elapsedMs: number,
    ) => {
      if (consecutiveFailures <= 1) {
        nextLivenessProbe = SESSION_LIVENESS_CHECK_INTERVAL;
        livenessProbeGap = SESSION_LIVENESS_CHECK_INTERVAL;
      }
      const failureDue = consecutiveFailures >= nextLivenessProbe;
      const timeDue = elapsedMs >= nextTimeProbeMs;
      if (!failureDue && !timeDue) {
        return;
      }
      if (failureDue) {
        livenessProbeGap = Math.min(livenessProbeGap * 2, 30);
        nextLivenessProbe = consecutiveFailures + livenessProbeGap;
      }
      if (timeDue) {
        timeProbeGapMs = Math.min(
          timeProbeGapMs * 2,
          SESSION_LIVENESS_TIME_PROBE_MAX_MS,
        );
      }
      nextTimeProbeMs = elapsedMs + timeProbeGapMs;
      await this.#checkLivenessWithDeadline(false, deadline, execId, "waiting");
    };

    try {
      const resp = await this.#inner.execWaitWithRetryHook(
        taskId,
        execId,
        deadline,
        signal,
        onTransientError,
      );
      if (
        resp.stopReason ===
        TaskExecStopReason.TASK_EXEC_STOP_REASON_TASK_SHUTDOWN
      ) {
        await this.#checkLivenessWithDeadline(
          true,
          deadline,
          execId,
          "waiting",
        );
      }
      return resp;
    } catch (err) {
      if (err instanceof ClientClosedError) {
        if (!this.#isHandleClosed()) {
          await this.#checkLivenessWithDeadline(
            false,
            deadline,
            execId,
            "waiting",
          );
        }
        throw err;
      }
      if (
        err instanceof ClientError &&
        (err.code === Status.NOT_FOUND ||
          err.code === Status.FAILED_PRECONDITION)
      ) {
        await this.#checkLivenessWithDeadline(
          false,
          deadline,
          execId,
          "waiting",
        );
      }
      throw err;
    }
  }
}

/**
 * Backs a persistent Sandbox, whose object ID is its persistent Sandbox ID.
 *
 * Work that a new session can run resumes a stopped session, unless implicit
 * resume is disabled for the handle.
 *
 * @internal
 * @hidden
 */
export class SandboxImplPersistent implements SandboxImpl {
  readonly client: ModalClient;
  /** The persistent Sandbox ID. */
  readonly sandboxId: string;
  /**
   * What the server last reported about the Sandbox, or undefined if it
   * hasn't yet. Every lifecycle call returns all of it, so each response
   * replaces it.
   */
  #metadata: SxSandboxInfo | undefined;
  #lookup: Promise<void> | undefined;

  /**
   * The current session, which this handle sends work to, keyed by
   * `#sessionGeneration`. It may reject work at any time, since it can expire
   * without this handle knowing.
   */
  #session: SandboxImplV2 | undefined;
  readonly #sessionGenerations = new WeakMap<SandboxImplV2, number>();
  #sessionGeneration = 0;
  /** First generation discovered via `SxSandboxGet` before any access is adopted. */
  #discoveredGeneration = 0;
  #firstLookup: Promise<void> | undefined;
  /**
   * Set once this handle knows that the current session has expired. Only
   * adopting live access clears it.
   */
  #expired = false;
  #closed = false;

  readonly #disableImplicitResume: boolean;
  /** Lets concurrent operations on this handle share one implicit resume. */
  #implicitResume: Promise<void> | undefined;

  constructor(client: ModalClient, sandboxId: string, info?: SxSandboxInfo) {
    this.client = client;
    this.sandboxId = sandboxId;
    this.#disableImplicitResume = client.profile.sandboxExplicitResume;
    if (info) this.#applyMetadata(info);
  }

  get #terminated(): boolean {
    return this.#metadata?.terminatedAt !== undefined;
  }

  /** Create a persistent Sandbox and return the implementation for its first session. */
  static async create(
    client: ModalClient,
    app: App,
    image: Image,
    params: SandboxCreateParams,
  ): Promise<SandboxImpl> {
    if (params.timeoutMs !== undefined || params.idleTimeoutMs !== undefined) {
      throw new InvalidError(
        "Persistent Sandboxes manage their own session timeouts and don't support `timeoutMs` or `idleTimeoutMs`.",
      );
    }
    const options = params.experimentalOptions;
    const drainTimeoutSecs =
      persistentOptionMs(
        options,
        DRAIN_TIMEOUT_SECS_OPTION,
        PERSISTENT_SANDBOX_DRAIN_TIMEOUT_MS,
        PERSISTENT_SANDBOX_MAX_DRAIN_TIMEOUT_MS,
      ) / 1000;
    const sessionTimeoutMs = persistentOptionMs(
      options,
      SESSION_TIMEOUT_OPTION,
      PERSISTENT_SANDBOX_SESSION_TIMEOUT_MS,
    );
    const sessionIdleTimeoutMs = persistentOptionMs(
      options,
      SESSION_IDLE_TIMEOUT_OPTION,
      PERSISTENT_SANDBOX_SESSION_IDLE_TIMEOUT_MS,
    );
    if (params.gpu || params.pty) {
      throw new InvalidError(
        "GPUs and PTYs are not supported by persistent Sandboxes yet.",
      );
    }
    if (params.experimentalEnableSnapshot) {
      throw new InvalidError(
        "Memory snapshots are not supported by persistent Sandboxes.",
      );
    }
    if (Object.keys(params.env ?? {}).length > 0) {
      throw new InvalidError(
        "`env` is not supported by persistent Sandboxes yet.",
      );
    }
    if (params.outboundPolicy?._ephemeralSecretRefs().size) {
      throw new InvalidError(
        "Ephemeral credentials are not supported by persistent Sandboxes yet.",
      );
    }

    await image.build(app);

    const secrets = params.secrets ?? [];
    const resolvable = resolvableSecrets(secrets);
    await hydrateSandboxSecrets(
      client,
      [
        ...resolvable,
        // eslint-disable-next-line @typescript-eslint/no-deprecated -- implements the deprecated parameter
        ...(params.experimentalOutboundPolicy?._secrets() ?? []),
        ...(params.outboundPolicy?._secrets() ?? []),
      ],
      params.cloudBucketMounts,
    );
    // Every session is created from the same definition, so credentials must
    // live in server-side Secrets rather than inline in the request.
    const sources = secretSources(secrets);
    if (sources.some((source) => source.env !== undefined)) {
      throw new InvalidError(
        "Ephemeral credentials are not supported by persistent Sandboxes yet.",
      );
    }

    const v2Req = await buildSandboxCreateV2RequestProto(
      app.appId,
      image.imageId,
      {
        ...params,
        secrets: resolvable,
        timeoutMs: sessionTimeoutMs,
        idleTimeoutMs: sessionIdleTimeoutMs,
        experimentalPersistent: true,
        drainTimeoutSecs,
      },
      sources,
    );
    warnDeprecatedNetworkParams(client.logger, params);
    let resp;
    try {
      resp = await client.cpClient.sxSandboxCreate(
        SxSandboxCreateRequest.create({
          appId: v2Req.appId,
          definition: v2Req.definition,
          tags: v2Req.tags,
        }),
      );
    } catch (err) {
      if (err instanceof ClientError && err.code === Status.ALREADY_EXISTS) {
        throw new AlreadyExistsError(err.details || err.message);
      }
      throw err;
    }
    client.logger.debug(
      "Created persistent Sandbox",
      "persistent_sandbox_id",
      resp.sxId,
      "sandbox_id",
      resp.sandboxId,
    );
    const impl = new SandboxImplPersistent(client, resp.sxId, resp.sandbox);
    if (resp.access) {
      impl.#adoptAccess(resp.access);
    } else if (resp.waitStart) {
      try {
        const access = await impl.#waitStart(resp.waitStart.generation, {
          raiseOnStoppedError: true,
        });
        impl.#adoptAccess(access);
      } catch (err) {
        if (err instanceof SandboxPaused) {
          // Session 1 stopped before the wait resolved (e.g. fast entrypoint or
          // concurrent pause); return the handle so callers retain the Sandbox ID.
          impl.#sessionGeneration = resp.waitStart.generation;
          impl.#expired = true;
        } else if (err instanceof ConflictError) {
          throw new ConflictError(
            `Persistent Sandbox ${resp.sxId} failed to start: ${err.message}`,
          );
        } else {
          throw err;
        }
      }
    } else {
      throw new ExecutionError(
        "SxSandboxCreate returned unexpected empty outcome",
      );
    }
    return impl;
  }

  /** The session operations are currently forwarded to. */
  get session(): SandboxImplV2 | undefined {
    return this.#session;
  }

  // Session lookup and resume

  #makeFetchAccess(generation: number): () => Promise<CommandRouterAccess> {
    return async () => {
      const access = await this.#waitStart(generation);
      if (!access.commandRouterAccess) {
        throw new ExecutionError(
          "SxSandboxSessionWaitStart returned access without commandRouterAccess",
        );
      }
      return {
        url: access.commandRouterAccess.url,
        jwt: access.commandRouterAccess.jwt,
      };
    };
  }

  async #probeSessionLiveness(
    generation: number,
    timeoutMs?: number,
  ): Promise<boolean> {
    const effectiveTimeoutMs =
      timeoutMs === undefined
        ? LIVENESS_PROBE_TIMEOUT_MS
        : Math.min(LIVENESS_PROBE_TIMEOUT_MS, Math.max(1, timeoutMs));
    const callOptions = { timeoutMs: effectiveTimeoutMs, retries: 0 };
    try {
      const resp = await this.client.cpClient.sxSandboxSessionWaitStart(
        SxSandboxSessionWaitStartRequest.create({
          sxId: this.sandboxId,
          generation,
          waitUntilReady: false,
        }),
        callOptions,
      );
      if (
        resp.sandbox?.terminatedAt ||
        this.#sessionGeneration === generation
      ) {
        if (resp.sandbox) this.#applyMetadata(resp.sandbox);
      }
      if (resp.waitStop || resp.stopped) {
        if (this.#sessionGeneration === generation) {
          this.#expired = true;
        }
        return true;
      }
      return false;
    } catch (err) {
      if (
        err instanceof ClientError &&
        err.code === Status.FAILED_PRECONDITION
      ) {
        if (this.#sessionGeneration === generation) {
          this.#expired = true;
        }
        throw new ConflictError(err.details || err.message);
      }
      // Swallow transient liveness lookup errors so callers preserve their retry/error behavior.
      return false;
    }
  }

  #makeCheckSessionAlive(generation: number): SessionLivenessChecker {
    return async (markExpired: boolean, timeoutMs?: number) => {
      if (markExpired && this.#sessionGeneration === generation) {
        this.#expired = true;
      }
      const sessionStopped = await this.#probeSessionLiveness(
        generation,
        timeoutMs,
      );
      this.#checkNotTerminated();
      if (sessionStopped || markExpired) {
        throw new SandboxPaused(PAUSED_MESSAGE);
      }
    };
  }

  #adoptAccess(access: SxSandboxSessionAccess): boolean {
    const previous = this.#session;
    const prevGen = this.#sessionGeneration;
    if (prevGen > 0 && access.generation < prevGen) {
      // Never let a delayed response from an older generation replace a newer session.
      return false;
    }
    this.#sessionGeneration = access.generation;
    this.#discoveredGeneration = Math.max(
      this.#discoveredGeneration,
      access.generation,
    );
    this.#expired = false;
    const initCommandRouterAccess = access.commandRouterAccess
      ? {
          url: access.commandRouterAccess.url,
          jwt: access.commandRouterAccess.jwt,
        }
      : undefined;
    if (
      previous &&
      prevGen === access.generation &&
      previous.sandboxId === access.sbId
    ) {
      previous.refreshSessionAccess(
        access.taskId || undefined,
        initCommandRouterAccess,
      );
      return true;
    }
    const session = new SandboxImplV2(this.client, access.sbId, {
      taskId: access.taskId || undefined,
      initCommandRouterAccess,
      fetchAccess: this.#makeFetchAccess(access.generation),
    });
    this.#sessionGenerations.set(session, access.generation);
    this.#session = session;
    previous?.close();
    if (this.#closed) session.close();
    return true;
  }

  async #longPoll<T>(
    deadlineMs: number | undefined,
    timeoutMessage: string,
    call: (options: {
      timeoutMs: number;
      retries?: number;
    }) => Promise<
      { done: true; value: T } | { done: false; wait: SxSandboxSessionWait }
    >,
  ): Promise<T> {
    let attempts = 0;
    let transientDelayMs = 100;
    while (true) {
      if (
        attempts > 0 &&
        deadlineMs !== undefined &&
        Date.now() >= deadlineMs
      ) {
        throw new TimeoutError(timeoutMessage);
      }
      const { options, remainingMs } = waitCallOptions(
        deadlineMs,
        attempts === 0,
      );
      attempts++;
      let step;
      try {
        step = await call(options);
      } catch (err) {
        if (deadlineMs !== undefined) {
          if (isDeadlineExceeded(err)) {
            if (Date.now() >= deadlineMs) {
              throw new TimeoutError(timeoutMessage);
            }
            if (
              remainingMs !== undefined &&
              remainingMs > LONG_POLL_TIMEOUT_MS
            ) {
              continue;
            }
          }
          if (isRetryableGrpc(err) && Date.now() < deadlineMs) {
            const sleepMs = Math.min(transientDelayMs, deadlineMs - Date.now());
            if (sleepMs > 0) await setTimeout(sleepMs);
            transientDelayMs = Math.min(transientDelayMs * 2, 3_000);
            continue;
          }
        }
        throw err;
      }
      transientDelayMs = 100;
      if (step.done) return step.value;
      if (deadlineMs !== undefined && Date.now() >= deadlineMs) {
        throw new TimeoutError(timeoutMessage);
      }
      const delayMs = pollSleepMs(step.wait, deadlineMs);
      if (delayMs > 0) await setTimeout(delayMs);
    }
  }

  async #waitStart(
    generation: number,
    opts?: {
      waitUntilReady?: boolean;
      timeoutMs?: number;
      raiseOnStoppedError?: boolean;
    },
  ): Promise<SxSandboxSessionAccess> {
    const waitUntilReady = opts?.waitUntilReady ?? false;
    const raiseOnStoppedError = opts?.raiseOnStoppedError ?? false;
    const deadlineMs =
      opts?.timeoutMs === undefined ? undefined : Date.now() + opts.timeoutMs;
    const timeoutMessage = `Timed out waiting for persistent Sandbox ${this.sandboxId} to start.`;
    let targetGen = generation;
    return this.#longPoll(deadlineMs, timeoutMessage, async (options) => {
      let resp;
      try {
        resp = await this.client.cpClient.sxSandboxSessionWaitStart(
          SxSandboxSessionWaitStartRequest.create({
            sxId: this.sandboxId,
            generation: targetGen,
            waitUntilReady,
          }),
          options,
        );
      } catch (err) {
        if (
          err instanceof ClientError &&
          (err.code === Status.FAILED_PRECONDITION ||
            err.code === Status.ABORTED)
        ) {
          await this.#refreshMetadata().catch(() => {});
          this.#checkNotTerminated();
          throw new ConflictError(err.details || err.message);
        }
        throw err;
      }
      if (resp.sandbox) this.#applyMetadata(resp.sandbox);
      if (resp.access) {
        return { done: true, value: resp.access };
      }
      if (resp.waitStart) {
        targetGen = resp.waitStart.generation || targetGen;
        return { done: false, wait: resp.waitStart };
      }
      if (resp.waitStop || resp.stopped) {
        const stoppedGen =
          resp.waitStop?.generation || resp.stopped?.generation || targetGen;
        if (stoppedGen > 0 && this.#sessionGeneration === 0) {
          this.#discoveredGeneration = Math.max(
            this.#discoveredGeneration,
            stoppedGen,
          );
        }
        if (
          this.#sessionGeneration === 0 ||
          this.#sessionGeneration === stoppedGen
        ) {
          this.#expired = true;
        }
        const stoppedErr = resp.stopped?.error || "";
        if (this.#terminated) {
          throw new SandboxTerminatedError(
            stoppedErr ||
              `Persistent Sandbox ${this.sandboxId} has been terminated.`,
          );
        }
        if (raiseOnStoppedError && stoppedErr) {
          throw new RemoteError(stoppedErr);
        }
        throw new SandboxPaused(PAUSED_MESSAGE);
      }
      throw new ExecutionError(
        "SxSandboxSessionWaitStart returned unexpected empty outcome",
      );
    });
  }

  async #waitStop(
    generation: number,
    opts?: { deadlineMs?: number; timeoutMessage?: string },
  ): Promise<SxSandboxSessionStopped> {
    const timeoutMessage =
      opts?.timeoutMessage ??
      `Timed out waiting for persistent Sandbox ${this.sandboxId} to stop.`;
    return this.#longPoll(opts?.deadlineMs, timeoutMessage, async (options) => {
      const resp = await this.client.cpClient.sxSandboxSessionWaitStop(
        SxSandboxSessionWaitStopRequest.create({
          sxId: this.sandboxId,
          generation,
        }),
        options,
      );
      if (resp.sandbox) this.#applyMetadata(resp.sandbox);
      if (resp.stopped) {
        return { done: true, value: resp.stopped };
      }
      if (resp.waitStop) {
        return { done: false, wait: resp.waitStop };
      }
      throw new ExecutionError(
        "SxSandboxSessionWaitStop returned unexpected empty outcome",
      );
    });
  }

  /**
   * Return the Sandbox's metadata, looking it up unless this handle already
   * has it. The metadata may be out of date.
   */
  async #ensureMetadata(): Promise<SxSandboxInfo> {
    if (!this.#metadata) await this.#refreshMetadata();
    if (!this.#metadata)
      throw new Error(`Persistent Sandbox ${this.sandboxId} has no metadata.`);
    return this.#metadata;
  }

  /**
   * Return the current live session, discovering live access on cold attach.
   * Throws `SandboxPaused` when the session is stopped or expired.
   */
  async #acquireLiveSession(deadlineMs?: number): Promise<SandboxImplV2> {
    this.#checkOpen();
    this.#checkNotTerminated();
    if (this.#expired) throw new SandboxPaused(PAUSED_MESSAGE);
    if (!this.#session) {
      if (deadlineMs !== undefined) {
        const access = await this.#waitStart(this.#discoveredGeneration, {
          timeoutMs: Math.max(0, deadlineMs - Date.now()),
        });
        this.#adoptAccess(access);
      } else {
        this.#firstLookup ??= (async () => {
          this.#checkOpen();
          this.#checkNotTerminated();
          if (this.#expired) throw new SandboxPaused(PAUSED_MESSAGE);
          if (!this.#session) {
            const access = await this.#waitStart(this.#discoveredGeneration);
            this.#adoptAccess(access);
          }
        })().finally(() => {
          this.#firstLookup = undefined;
        });
        await this.#firstLookup;
      }
    }
    this.#checkNotTerminated();
    if (!this.#session || this.#expired)
      throw new SandboxPaused(PAUSED_MESSAGE);
    return this.#session;
  }

  /** Return a session that replaces `stopped`, resuming unless a concurrent operation already has. */
  async #resumeImplicitly(
    stopped: SandboxImplV2 | undefined,
    deadlineMs?: number,
  ): Promise<SandboxImplV2> {
    if (this.#implicitResume) {
      try {
        await this.#implicitResume;
      } catch {
        // Re-check state below so each waiter decides whether to retry or fail.
      }
    }
    this.#checkOpen();
    this.#checkNotTerminated();
    if (!this.#session || this.#session === stopped || this.#expired) {
      const afterGeneration =
        this.#sessionGeneration > 0
          ? this.#sessionGeneration
          : this.#discoveredGeneration;
      this.#implicitResume ??= this.#resumeWithAfterGen(
        afterGeneration,
        deadlineMs,
      ).finally(() => {
        this.#implicitResume = undefined;
      });
      await this.#implicitResume;
    }
    if (!this.#session) throw new SandboxPaused(PAUSED_MESSAGE);
    return this.#session;
  }

  /**
   * Run `op` on the session. Each time the session has stopped accepting work,
   * run it on a resumed session. Another caller can pause a session that was
   * just resumed, so the operation may resume more than once. With implicit
   * resume disabled, or for session-bound work, a stopped session is reported
   * instead.
   */
  async #run<T>(
    op: (session: SandboxImplV2) => Promise<T>,
    sessionBound = false,
    canRetry: (err: unknown) => boolean = canReportPaused,
    deadlineMs?: number,
  ): Promise<T> {
    let resumesLeft = MAX_RESUMES_PER_OPERATION;
    const tryResume = async (
      stopped: SandboxImplV2 | undefined,
    ): Promise<void> => {
      resumesLeft--;
      try {
        await this.#resumeImplicitly(stopped, deadlineMs);
      } catch (resumeErr) {
        if (resumeErr instanceof SandboxPaused && resumesLeft > 0) {
          return;
        }
        throw resumeErr;
      }
    };
    while (true) {
      let session: SandboxImplV2;
      try {
        session = await this.#acquireLiveSession(deadlineMs);
      } catch (err) {
        if (
          !(err instanceof SandboxPaused) ||
          resumesLeft <= 0 ||
          sessionBound ||
          this.#disableImplicitResume
        ) {
          throw err;
        }
        await tryResume(this.#session);
        continue;
      }
      try {
        return await op(session);
      } catch (err) {
        if (resumesLeft <= 0 || !canRetry(err)) throw err;
        try {
          await this.#checkSessionAfterError(session, err);
        } catch (paused) {
          if (
            !(paused instanceof SandboxPaused) ||
            sessionBound ||
            this.#disableImplicitResume
          ) {
            throw paused;
          }
          await tryResume(session);
          continue;
        }
        throw err;
      }
    }
  }

  async #checkSessionAfterError(
    session: SandboxImplV2,
    err: unknown,
  ): Promise<void> {
    if (this.#session === session && !this.#terminated) {
      if (sessionStopping(err)) this.#expired = true;
      await this.#probeSessionLiveness(this.#sessionGeneration);
    }
    this.#checkNotTerminated();
    if (session !== this.#session || this.#expired)
      throw new SandboxPaused(PAUSED_MESSAGE);
  }

  /**
   * Look up the persistent Sandbox and replace what this handle knows about
   * it. A live status update can expire the current session.
   */
  async #refreshMetadata(): Promise<void> {
    // Concurrent callers share one lookup.
    this.#lookup ??= this.#lookUp().finally(() => {
      this.#lookup = undefined;
    });
    return await this.#lookup;
  }

  async #lookUp(): Promise<void> {
    const observed = this.#session;
    const resp = await this.client.cpClient.sxSandboxGet(
      SxSandboxGetRequest.create({
        sxId: this.sandboxId,
      }),
    );
    if (observed === this.#session || resp.sandbox?.terminatedAt)
      this.#applyMetadata(resp.sandbox);
  }

  /** Apply monotonic Sandbox metadata. Termination is terminal; newer generations expire an unresumed handle. */
  #applyMetadata(info: SxSandboxInfo | undefined, resume = false): void {
    if (!info)
      throw new Error(
        `Persistent Sandbox ${this.sandboxId} response has no metadata.`,
      );
    const terminal = info.terminatedAt !== undefined;
    if (this.#terminated && !terminal) return;
    if (
      this.#sessionGeneration > 0 &&
      info.generation > 0 &&
      info.generation < this.#sessionGeneration &&
      !terminal
    ) {
      return;
    }
    this.#metadata = info;
    if (terminal) {
      this.#expired = true;
      return;
    }
    if (this.#sessionGeneration > 0) {
      if (!resume && info.generation > this.#sessionGeneration) {
        this.#expired = true;
      }
    } else if (info.generation > 0) {
      if (this.#discoveredGeneration === 0) {
        this.#discoveredGeneration = info.generation;
      } else if (!resume && info.generation > this.#discoveredGeneration) {
        this.#expired = true;
      }
    }
  }

  #checkOpen(): void {
    if (this.#closed) {
      throw new ClientClosedError(
        "Unable to perform operation on a detached sandbox",
      );
    }
  }

  #checkNotTerminated(): void {
    if (this.#terminated) {
      throw new SandboxTerminatedError(
        `Persistent Sandbox ${this.sandboxId} has been terminated.`,
      );
    }
  }

  // Operations

  // Each session runs its own entrypoint, so the entrypoint's stdio streams
  // can't follow one process across sessions. They fail when used.
  async #stdioUnsupported(): Promise<[string, TaskCommandRouterClientImpl]> {
    this.#checkOpen();
    throw new InvalidError(
      "Reading or writing the entrypoint's stdin, stdout or stderr isn't supported for persistent Sandboxes yet. " +
        "Use `exec()` to run commands.",
    );
  }

  stdin(): ModalWriteStream<string> {
    return toModalWriteStream(inputStreamSbV2(() => this.#stdioUnsupported()));
  }

  outputStream(
    fileDescriptor: FileDescriptor,
    ensureAttached: () => void,
  ): ModalReadStream<string> {
    ensureAttached();
    const abort = new AbortController();
    return toModalReadStream(
      streamConsumingIter(
        decodeTextIter(
          outputStreamSbV2(
            () => this.#stdioUnsupported(),
            this.sandboxId,
            fileDescriptor,
            this.client.logger,
            abort.signal,
          ),
        ),
        () => abort.abort(),
      ),
    );
  }

  async getTags(): Promise<Record<string, string>> {
    // A persistent Sandbox's tags are set when it's created, so reading them
    // never resumes it.
    const resp = await this.client.cpClient.sxSandboxTagsGet(
      SxSandboxTagsGetRequest.create({ sxId: this.sandboxId }),
    );
    const tags: Record<string, string> = {};
    for (const tag of resp.tags) {
      tags[tag.tagName] = tag.tagValue;
    }
    return tags;
  }

  async setTags(_tags: Record<string, string>): Promise<void> {
    throw new InvalidError(
      "The tags of a persistent Sandbox can't be changed; pass them to `sandboxes.create` instead.",
    );
  }

  async setName(_name: string): Promise<void> {
    throw new InvalidError(
      "The name of a persistent Sandbox can't be changed.",
    );
  }

  async createConnectToken(
    port: number,
    userMetadata: string | undefined,
  ): Promise<SandboxCreateConnectCredentials> {
    // Connect tokens are addressed by the persistent Sandbox, not a session, so
    // they keep working across sessions and are created without resuming it.
    const resp = await this.client.cpClient.sxSandboxCreateConnectToken(
      SxSandboxCreateConnectTokenRequest.create({
        sxId: this.sandboxId,
        userMetadata,
        port,
      }),
    );
    return { url: resp.url, token: resp.token };
  }

  async terminate(): Promise<void> {
    const resp = await this.client.cpClient.sxSandboxTerminate(
      SxSandboxTerminateRequest.create({
        sxId: this.sandboxId,
      }),
    );
    this.#applyMetadata(resp.sandbox);
  }

  /**
   * Stop the current session, which saves its state for the next `resume`,
   * and optionally wait for it to stop. The session first lets running commands
   * finish for up to the Sandbox's drain timeout.
   *
   * Does nothing if the Sandbox is already paused. A paused Sandbox is never
   * resumed in order to pause it.
   */
  async pause(wait: boolean): Promise<void> {
    this.#checkNotTerminated();
    const observed = this.#session;
    const req = SxSandboxPauseRequest.create({
      sxId: this.sandboxId,
    });
    const resp = await retryWhileBusy(Date.now() + PAUSE_RETRY_TIMEOUT_MS, () =>
      this.client.cpClient.sxSandboxPause(req, { retries: 0 }),
    );
    if (observed === this.#session || resp.sandbox?.terminatedAt) {
      this.#applyMetadata(resp.sandbox);
      if (observed === this.#session) this.#expired = true;
    }
    if (!wait) return;
    if (resp.stopped) {
      if (resp.stopped.error) {
        throw new RemoteError(resp.stopped.error);
      }
      return;
    }
    if (resp.waitStop) {
      const stopped = await this.#waitStop(resp.waitStop.generation);
      if (stopped.error) {
        throw new RemoteError(stopped.error);
      }
      return;
    }
    throw new ExecutionError(
      "SxSandboxPause returned unexpected empty outcome",
    );
  }

  /** Start a session from the latest saved state, unless one is already running. */
  async resume(): Promise<void> {
    const afterGeneration =
      this.#expired && this.#sessionGeneration > 0
        ? this.#sessionGeneration
        : 0;
    await this.#resumeWithAfterGen(afterGeneration);
  }

  async #resumeWithAfterGen(
    afterGeneration: number,
    callerDeadlineMs?: number,
  ): Promise<void> {
    this.#checkNotTerminated();
    const defaultDeadlineMs = Date.now() + RESUME_RETRY_TIMEOUT_MS;
    const deadlineMs =
      callerDeadlineMs === undefined
        ? defaultDeadlineMs
        : Math.min(defaultDeadlineMs, callerDeadlineMs);
    const req = SxSandboxResumeRequest.create({
      sxId: this.sandboxId,
      afterGeneration,
    });
    while (true) {
      const resp = await retryWhileBusy(deadlineMs, async () => {
        try {
          return await this.client.cpClient.sxSandboxResume(req, {
            retries: 0,
          });
        } catch (err) {
          if (
            err instanceof ClientError &&
            (err.code === Status.FAILED_PRECONDITION ||
              err.code === Status.ABORTED)
          ) {
            // A terminated Sandbox can't be resumed. The original error is
            // kept if the status lookup itself fails.
            await this.#refreshMetadata().catch(() => {});
            this.#checkNotTerminated();
          }
          throw err;
        }
      });
      this.#applyMetadata(resp.sandbox, true);
      this.#checkNotTerminated();
      if (resp.access) {
        this.#adoptAccess(resp.access);
        return;
      }
      if (resp.waitStart) {
        const remainingMs = Math.max(0, deadlineMs - Date.now());
        const access = await this.#waitStart(resp.waitStart.generation, {
          timeoutMs: remainingMs,
          raiseOnStoppedError: true,
        });
        this.#adoptAccess(access);
        return;
      }
      if (resp.waitResume) {
        if (Date.now() >= deadlineMs) {
          throw new TimeoutError(
            `Timed out waiting to resume persistent Sandbox ${this.sandboxId}.`,
          );
        }
        const delayMs = pollSleepMs(
          resp.waitResume,
          deadlineMs,
          DEFAULT_WAIT_RESUME_DELAY_MS,
        );
        if (delayMs > 0) await setTimeout(delayMs);
        continue;
      }
      throw new ExecutionError(
        "SxSandboxResume returned unexpected empty outcome",
      );
    }
  }

  close(): void {
    this.#closed = true;
    this.#session?.close();
  }

  async wait(): Promise<number> {
    while ((await this.poll()) === null) {
      await setTimeout(WAIT_POLL_INTERVAL_MS);
    }
    return getReturnCode(TERMINATED_RESULT)!;
  }

  async poll(): Promise<number | null> {
    if (!this.#terminated) await this.#refreshMetadata();
    return this.#terminated ? getReturnCode(TERMINATED_RESULT) : null;
  }

  async status(): Promise<SandboxStatus> {
    throw new InvalidError(
      "Status isn't supported for persistent Sandboxes yet.",
    );
  }

  async waitForScheduling(timeoutMs: number): Promise<void> {
    await this.#run((s) => s.waitForScheduling(timeoutMs));
  }

  async tunnels(_timeoutMs: number): Promise<Record<number, Tunnel>> {
    // Tunnels are addressed by the persistent Sandbox, not a session, so they
    // are served without a running session and never go stale across sessions.
    const resp = await this.client.cpClient.sxSandboxTunnelsList(
      SxSandboxTunnelsListRequest.create({
        sxId: this.sandboxId,
      }),
    );
    return tunnelsFromProtos(resp.tunnels);
  }

  async getAppId(): Promise<string> {
    return (await this.#ensureMetadata()).appId;
  }

  async logFilters(): Promise<SandboxLogFilters> {
    return { sandboxId: this.sandboxId };
  }

  async getExitSnapshot(
    params: SandboxExperimentalGetExitSnapshotParams | undefined,
  ): Promise<Image> {
    // Pausing a persistent Sandbox is not an exit: only termination produces
    // its exit snapshot.
    const timeoutMs = params?.timeoutMs;
    const deadline =
      timeoutMs === undefined ? undefined : Date.now() + timeoutMs;
    const timeoutMessage = `Timed out waiting for exit snapshot for Sandbox ${this.sandboxId}`;
    while ((await this.poll()) === null) {
      if (
        deadline !== undefined &&
        Date.now() + WAIT_POLL_INTERVAL_MS > deadline
      ) {
        throw new TimeoutError(timeoutMessage);
      }
      await setTimeout(WAIT_POLL_INTERVAL_MS);
    }
    const generation = this.#metadata?.generation ?? 0;
    if (generation <= 0) {
      throw new InvalidError(
        `Persistent Sandbox ${this.sandboxId} has no exit snapshot: it was terminated without a session.`,
      );
    }
    const stopped = await this.#waitStop(generation, {
      deadlineMs: deadline,
      timeoutMessage,
    });
    if (stopped.exitSnapshotImageId) {
      return new Image(this.client, stopped.exitSnapshotImageId, "");
    }
    if (stopped.error) {
      throw new SnapshotCreationError(stopped.error);
    }
    throw new SnapshotCreationError(
      `Persistent Sandbox ${this.sandboxId} has no exit snapshot.`,
    );
  }

  async snapshotMemory(): Promise<SandboxSnapshot> {
    throw new InvalidError(
      "Memory snapshots aren't supported for persistent Sandboxes.",
    );
  }

  #wrapExecCommandRouter(
    session: SandboxImplV2,
    router: TaskCommandRouterClientImpl,
  ): ExecCommandRouterClient {
    const generation =
      this.#sessionGenerations.get(session) ?? this.#sessionGeneration;
    return new PersistentCommandRouterClient(
      router,
      this.#makeCheckSessionAlive(generation),
      () => this.#closed,
    );
  }

  async getCommandRouter(
    signal?: AbortSignal,
    sessionBound = false,
  ): Promise<[string, TaskCommandRouterClientImpl]> {
    this.#checkOpen();
    return await this.#run((s) => s.getCommandRouter(signal), sessionBound);
  }

  async getExecCommandRouter(
    signal?: AbortSignal,
    sessionBound = false,
  ): Promise<[string, ExecCommandRouterClient]> {
    this.#checkOpen();
    return await this.#run(async (s) => {
      const [taskId, router] = await s.getCommandRouter(signal);
      return [taskId, this.#wrapExecCommandRouter(s, router)];
    }, sessionBound);
  }

  async waitUntilReady(timeoutMs: number): Promise<void> {
    const deadlineMs = Date.now() + timeoutMs;
    await this.#run(
      async () => {
        while (true) {
          const remainingMs = Math.max(0, deadlineMs - Date.now());
          const access = await this.#waitStart(this.#sessionGeneration, {
            waitUntilReady: true,
            timeoutMs: remainingMs,
          });
          if (this.#adoptAccess(access)) return;
        }
      },
      false,
      canReportPaused,
      deadlineMs,
    );
  }

  async updateNetworkPolicy(
    _params: SandboxUpdateNetworkPolicyParams,
  ): Promise<void> {
    throw new InvalidError(
      "Updating network access isn't supported for persistent Sandboxes yet.",
    );
  }

  async updateOutboundPolicy(
    _outboundPolicy: ExperimentalOutboundPolicy,
  ): Promise<void> {
    throw new InvalidError(
      "Updating the outbound policy isn't supported for persistent Sandboxes yet.",
    );
  }

  async setOutboundPolicy(): Promise<void> {
    throw new InvalidError(
      "Setting the outbound policy isn't supported for persistent Sandboxes yet.",
    );
  }

  async snapshotFilesystem(
    containerId: string,
    params: SandboxSnapshotFilesystemParams | undefined,
  ): Promise<Image> {
    return await this.#run(
      (s) => s.snapshotFilesystem(containerId, params),
      !!containerId,
    );
  }

  async snapshotDirectory(
    path: string,
    params: SandboxSnapshotDirectoryParams | undefined,
  ): Promise<Image> {
    return await this.#run((s) => s.snapshotDirectory(path, params));
  }

  async mountImage(
    _path: string,
    _image: Image | undefined,
    _params: SandboxMountImageParams | undefined,
  ): Promise<void> {
    throw new InvalidError(
      "Mounting images isn't supported for persistent Sandboxes yet.",
    );
  }

  async unmountImage(_path: string): Promise<void> {
    throw new InvalidError(
      "Mounting images isn't supported for persistent Sandboxes yet.",
    );
  }

  async reloadVolumes(
    containerId: string,
    params: SandboxReloadVolumesParams | undefined,
  ): Promise<void> {
    await this.#run((s) => s.reloadVolumes(containerId, params), !!containerId);
  }

  async startExec(
    request: TaskExecStartRequest,
  ): Promise<ExecCommandRouterClient> {
    // A sidecar container doesn't carry over to a replacement session.
    const sessionBound = !!request.containerId;
    let routerOpened = false;
    return await this.#run(
      async (session) => {
        routerOpened = false;
        const [taskId, router] = await session.getCommandRouter();
        request.taskId = taskId;
        routerOpened = true;
        await router.execStart(request);
        return this.#wrapExecCommandRouter(session, router);
      },
      sessionBound,
      (err) => {
        const setupFailed =
          !routerOpened && !(err instanceof ClientClosedError);
        const rejected =
          err instanceof TaskShuttingDownError ||
          requestNotStarted(err) ||
          (err instanceof ClientError && err.code === Status.NOT_FOUND);
        // Only a command that never started can safely run on another session.
        return setupFailed || rejected;
      },
    );
  }

  async createSidecar(
    request: SidecarCreateRequest,
  ): Promise<SidecarCreateResult> {
    return await this.#run((s) => s.createSidecar(request));
  }
}
