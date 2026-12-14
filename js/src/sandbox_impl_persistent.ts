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
  SxSandboxPauseRequest,
  SxSandboxResumeRequest,
  SxSandboxTerminateRequest,
  SxSandboxTunnelsListRequest,
} from "../proto/modal_proto/api";
import type { App } from "./app";
import type { ModalClient } from "./client";
import {
  AlreadyExistsError,
  ClientClosedError,
  InvalidError,
  SandboxPaused,
  TimeoutError,
} from "./errors";
import type { Image } from "./image";
import type { ExperimentalOutboundPolicy } from "./experimental_outbound_policy";
import {
  type ContainerProcess,
  type SandboxCreateConnectCredentials,
  type SandboxCreateParams,
  type SandboxExecParams,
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
  requestNotStarted,
  TaskCommandError,
  TaskShuttingDownError,
  type TaskCommandRouterClientImpl,
} from "./task_command_router_client";
import type { SandboxLogFilters } from "./logs";
import { TaskErrorDetail_TaskState } from "../proto/modal_proto/task_command_router";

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

// How often wait() checks whether the persistent Sandbox has been terminated.
const WAIT_POLL_INTERVAL_MS = 1000;

const TERMINATED_RESULT = GenericResult.create({
  status: GenericResult_GenericStatus.GENERIC_STATUS_TERMINATED,
});
const PAUSED_MESSAGE =
  "The current Sandbox session has stopped or is shutting down. Call experimentalResume() and retry.";

/** Errors caused by the caller rather than by the session, which a new session can't fix. */
function isNonRecoverableError(err: unknown): boolean {
  return err instanceof InvalidError || err instanceof ClientClosedError;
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

/**
 * A failure to reach a session's command router, which comes before the
 * command is sent to it.
 */
class ExecNotSentError extends Error {
  constructor(readonly inner: unknown) {
    super(String(inner));
  }
}

/**
 * Whether a failed exec certainly didn't run its command, so it can be started
 * on another session.
 */
function execNeverRan(err: unknown): boolean {
  // Reaching the router takes no input from the caller, so only a closed
  // client is their doing.
  if (err instanceof ExecNotSentError) {
    return !(err.inner instanceof ClientClosedError);
  }
  if (err instanceof TaskShuttingDownError || requestNotStarted(err)) {
    return true;
  }
  // A NOT_FOUND status means the session was gone before the command could
  // reach it. Any other failure, including a dropped connection, may come
  // after the command started.
  return err instanceof ClientError && err.code === Status.NOT_FOUND;
}

/**
 * Backs a persistent Sandbox, whose object ID is its persistent Sandbox ID.
 *
 * A stopped session requires an explicit resume before running more work.
 *
 * @internal
 * @hidden
 */
export class SandboxImplPersistent implements SandboxImpl {
  readonly client: ModalClient;
  /** The persistent Sandbox ID. */
  readonly sandboxId: string;

  #session: SandboxImplV2 | undefined;
  #terminated = false;
  #closed = false;

  constructor(
    client: ModalClient,
    sandboxId: string,
    params: { session?: SandboxImplV2; terminated?: boolean },
  ) {
    this.client = client;
    this.sandboxId = sandboxId;
    this.#session = params.session;
    this.#terminated = params.terminated ?? false;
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
    return new SandboxImplPersistent(client, resp.sxId, {
      session: new SandboxImplV2(client, resp.sandboxId),
    });
  }

  /** The session operations are currently forwarded to. */
  get session(): SandboxImplV2 | undefined {
    return this.#session;
  }

  // Session lookup and resume

  async #currentSession(): Promise<SandboxImplV2> {
    this.#checkOpen();
    const session = await this.#sessionForReads();
    this.#checkNotTerminated();
    if (!session) throw new SandboxPaused(PAUSED_MESSAGE);
    return session;
  }

  /** Report a session that stopped accepting work if the operation can safely be retried. */
  async #run<T>(
    op: (session: SandboxImplV2) => Promise<T>,
    canReport: (err: unknown) => boolean = canReportPaused,
  ): Promise<T> {
    const session = await this.#currentSession();
    try {
      return await op(session);
    } catch (err) {
      if (
        !this.#terminated &&
        canReport(err) &&
        (await this.#sessionHasStopped(session, err))
      ) {
        throw new SandboxPaused(PAUSED_MESSAGE);
      }
      throw err;
    }
  }

  async #sessionHasStopped(
    session: SandboxImplV2,
    err: unknown,
  ): Promise<boolean> {
    try {
      const sessionId = await this.#getCurrentSessionId();
      if (this.#terminated) return false;
      if (sessionId !== session.sandboxId || sessionStopping(err)) return true;
      try {
        return (await session.poll()) !== null;
      } catch (pollError) {
        return (
          pollError instanceof ClientError &&
          pollError.code === Status.NOT_FOUND
        );
      }
    } catch {
      // Preserve the operation's error if its session status could not be checked.
      return false;
    }
  }

  /**
   * Look up the most recent session, which may have finished already. Returns
   * "" if there has never been one. Only termination is final: whether the
   * session is still running is learned from the session itself.
   */
  async #getCurrentSessionId(): Promise<string> {
    const resp = await this.client.cpClient.sxSandboxGet(
      SxSandboxGetRequest.create({
        sxId: this.sandboxId,
      }),
    );
    if (resp.terminatedAt !== undefined) this.#terminated = true;
    if (this.#terminated && resp.currentSandboxId !== undefined) {
      // The last session, which holds the exit snapshot and logs.
      this.#setSession(resp.currentSandboxId);
    }
    return resp.currentSandboxId ?? "";
  }

  /** Resume the persistent Sandbox, returning the ID of its running session. */
  async #resumeSession(): Promise<string> {
    const req = SxSandboxResumeRequest.create({
      sxId: this.sandboxId,
    });
    const resp = await retryWhileBusy(
      Date.now() + RESUME_RETRY_TIMEOUT_MS,
      () => this.client.cpClient.sxSandboxResume(req, { retries: 0 }),
    );
    return resp.sandboxId;
  }

  /**
   * Make `sessionId` the current session and close the session it replaces.
   *
   * Every session switch goes through here, so a replaced session never keeps
   * a connection open, and a detached Sandbox only ever holds closed sessions.
   */
  #setSession(sessionId: string): SandboxImplV2 {
    const previous = this.#session;
    if (previous?.sandboxId === sessionId) return previous;
    this.client.logger.debug(
      "Switching persistent Sandbox to session",
      "persistent_sandbox_id",
      this.sandboxId,
      "sandbox_id",
      sessionId,
    );
    const session = new SandboxImplV2(this.client, sessionId);
    this.#session = session;
    previous?.close();
    if (this.#closed) session.close();
    return session;
  }

  /** Return the last known session for reading its logs or metadata, without resuming. */
  async #sessionForReads(): Promise<SandboxImplV2 | undefined> {
    if (!this.#session && !this.#terminated) {
      const sessionId = await this.#getCurrentSessionId();
      if (!this.#session && sessionId) this.#setSession(sessionId);
    }
    return this.#session;
  }

  async #sessionForLogs(): Promise<SandboxImplV2> {
    const session = await this.#sessionForReads();
    if (!session) {
      throw new InvalidError(
        `Persistent Sandbox ${this.sandboxId} has no session to read logs from.`,
      );
    }
    return session;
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
      throw new InvalidError(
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
        "Use `exec()` to run commands, and `logs` to read the entrypoint's output.",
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
    const resp = await this.client.cpClient.sxSandboxGet(
      SxSandboxGetRequest.create({ sxId: this.sandboxId }),
    );
    const tags: Record<string, string> = {};
    for (const tag of resp.sandbox?.tags ?? []) {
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
    this.#terminated = true;
    // The last session, which holds the exit snapshot and logs.
    if (resp.lastSessionSandboxId !== undefined) {
      this.#setSession(resp.lastSessionSandboxId);
    }
  }

  /**
   * Stop the current session, which saves its state for the next `resume`,
   * and wait for it to stop. The session first lets running commands finish,
   * for up to `drainTimeoutMs`, or for the Sandbox's own drain timeout if it's
   * undefined.
   *
   * Does nothing if the Sandbox is already paused. A paused Sandbox is never
   * resumed in order to pause it.
   */
  async pause(drainTimeoutMs: number | undefined): Promise<void> {
    this.#checkNotTerminated();
    if (
      drainTimeoutMs !== undefined &&
      (drainTimeoutMs <= 0 ||
        drainTimeoutMs > PERSISTENT_SANDBOX_MAX_DRAIN_TIMEOUT_MS ||
        drainTimeoutMs % 1000 !== 0)
    ) {
      throw new InvalidError(
        `drainTimeoutMs must be a multiple of 1000 between 1000 and ${PERSISTENT_SANDBOX_MAX_DRAIN_TIMEOUT_MS}, got ${drainTimeoutMs}`,
      );
    }
    const req = SxSandboxPauseRequest.create({
      sxId: this.sandboxId,
      drainTimeoutSecs:
        drainTimeoutMs !== undefined ? drainTimeoutMs / 1000 : undefined,
    });
    const resp = await retryWhileBusy(Date.now() + PAUSE_RETRY_TIMEOUT_MS, () =>
      this.client.cpClient.sxSandboxPause(req, { retries: 0 }),
    );
    if (resp.sandboxId === undefined) return;
    // Wait on the session the pause stops, even if another handle has resumed
    // the Sandbox since.
    await this.#setSession(resp.sandboxId).wait();
  }

  /** Start a session from the latest saved state, unless one is already running. */
  async resume(): Promise<void> {
    this.#checkNotTerminated();
    this.#setSession(await this.#resumeSession());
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
    if (!this.#terminated) {
      if (this.#session) await this.#getCurrentSessionId();
      else await this.#sessionForReads();
    }
    return this.#terminated ? getReturnCode(TERMINATED_RESULT) : null;
  }

  async status(): Promise<SandboxStatus> {
    throw new InvalidError(
      "Status isn't supported for persistent Sandboxes yet.",
    );
  }

  async waitForScheduling(timeoutMs: number): Promise<void> {
    await (await this.#currentSession()).waitForScheduling(timeoutMs);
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

  // The app ID for logs is read from the last known session, so reading logs
  // never resumes a paused Sandbox.
  async getAppId(): Promise<string> {
    return await (await this.#sessionForLogs()).getAppId();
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
    while ((await this.poll()) === null) {
      if (
        deadline !== undefined &&
        Date.now() + WAIT_POLL_INTERVAL_MS > deadline
      ) {
        throw new TimeoutError(
          `Timed out waiting for exit snapshot for Sandbox ${this.sandboxId}`,
        );
      }
      await setTimeout(WAIT_POLL_INTERVAL_MS);
    }
    if (!this.#session) {
      throw new InvalidError(
        `Persistent Sandbox ${this.sandboxId} has no exit snapshot: it was terminated without a session.`,
      );
    }
    return await this.#session.getExitSnapshot(
      deadline === undefined
        ? undefined
        : { timeoutMs: Math.max(0, deadline - Date.now()) },
    );
  }

  async snapshotMemory(): Promise<SandboxSnapshot> {
    throw new InvalidError(
      "Memory snapshots aren't supported for persistent Sandboxes.",
    );
  }

  async getCommandRouter(
    signal?: AbortSignal,
  ): Promise<[string, TaskCommandRouterClientImpl]> {
    this.#checkOpen();
    return await this.#run((s) => s.getCommandRouter(signal));
  }

  async waitUntilReady(timeoutMs: number): Promise<void> {
    await this.#run((s) => s.waitUntilReady(timeoutMs));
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
    return await this.#run((s) => s.snapshotFilesystem(containerId, params));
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
    await this.#run((s) => s.reloadVolumes(containerId, params));
  }

  async exec(
    command: string[],
    params: SandboxExecParams | undefined,
    containerId?: string,
  ): Promise<ContainerProcess> {
    try {
      return await this.#run(async (s) => {
        try {
          await s.getCommandRouter();
        } catch (err) {
          throw new ExecNotSentError(err);
        }
        return await s.exec(command, params, containerId);
      }, execNeverRan);
    } catch (err) {
      throw err instanceof ExecNotSentError ? err.inner : err;
    }
  }

  async createSidecar(
    request: SidecarCreateRequest,
  ): Promise<SidecarCreateResult> {
    return await this.#run((s) => s.createSidecar(request));
  }
}
