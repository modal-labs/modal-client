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
  SxSandboxTerminateRequest,
  SxSandboxTunnelsListRequest,
} from "../proto/modal_proto/api";
import type { TaskExecStartRequest } from "../proto/modal_proto/task_command_router";
import type { App } from "./app";
import type { ModalClient } from "./client";
import {
  AlreadyExistsError,
  ClientClosedError,
  InvalidError,
  SandboxPaused,
  SandboxTerminatedError,
  TimeoutError,
} from "./errors";
import type { Image } from "./image";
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
   * The current session, which this handle sends work to. It may reject work
   * at any time, since it can expire without this handle knowing. After
   * termination, it is the last session.
   */
  #session: SandboxImplV2 | undefined;
  /**
   * Set once this handle knows that the current session has expired. Only a
   * new current session clears it.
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
    return new SandboxImplPersistent(client, resp.sxId, resp.sandbox);
  }

  /** The session operations are currently forwarded to. */
  get session(): SandboxImplV2 | undefined {
    return this.#session;
  }

  // Session lookup and resume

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
   * Return the session to send work to, going by metadata that may be out of
   * date. The returned session may still reject the work. Session-bound work
   * addresses a task, process or sidecar container of the current session, so
   * it never resumes.
   */
  async #sessionForWork(sessionBound = false): Promise<SandboxImplV2> {
    this.#checkOpen();
    await this.#ensureMetadata();
    const session = this.#session;
    this.#checkNotTerminated();
    if (!session || this.#expired) {
      if (sessionBound || this.#disableImplicitResume)
        throw new SandboxPaused(PAUSED_MESSAGE);
      return await this.#resumeImplicitly(session);
    }
    return session;
  }

  /** Return a session that replaces `stopped`, resuming unless a concurrent operation already has. */
  async #resumeImplicitly(
    stopped: SandboxImplV2 | undefined,
  ): Promise<SandboxImplV2> {
    if (this.#implicitResume) await this.#implicitResume;
    this.#checkOpen();
    this.#checkNotTerminated();
    if (!this.#session || this.#session === stopped || this.#expired) {
      this.#implicitResume ??= this.resume().finally(() => {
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
  ): Promise<T> {
    let session = await this.#sessionForWork(sessionBound);
    for (let resumesLeft = MAX_RESUMES_PER_OPERATION; ; resumesLeft--) {
      try {
        return await op(session);
      } catch (err) {
        if (!resumesLeft || !canReportPaused(err)) throw err;
        session = await this.#sessionAfterError(session, err, sessionBound);
      }
    }
  }

  /** Return a resumed session to retry on if `session` has stopped. Otherwise throw `err`. */
  async #sessionAfterError(
    session: SandboxImplV2,
    err: unknown,
    sessionBound: boolean,
  ): Promise<SandboxImplV2> {
    try {
      await this.#checkSessionAfterError(session, err);
    } catch (paused) {
      if (
        !(paused instanceof SandboxPaused) ||
        sessionBound ||
        this.#disableImplicitResume
      )
        throw paused;
      return await this.#resumeImplicitly(session);
    }
    throw err;
  }

  async #checkSessionAfterError(
    session: SandboxImplV2,
    err: unknown,
  ): Promise<void> {
    if (this.#session === session && !this.#terminated) {
      if (sessionStopping(err)) this.#expired = true;
      try {
        await this.#refreshMetadata();
      } catch {
        // Preserve the operation error when the status lookup fails.
      }
    }
    this.#checkNotTerminated();
    if (session !== this.#session || this.#expired)
      throw new SandboxPaused(PAUSED_MESSAGE);
  }

  /**
   * Look up the persistent Sandbox and replace what this handle knows about
   * it. A live status update can expire the current session. A terminal
   * response identifies the session for exit reads.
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

  /** Discovery and explicit resume assign a live session. Termination identifies the session for exit reads. */
  #applyMetadata(info: SxSandboxInfo | undefined, resume = false): void {
    if (!info)
      throw new Error(
        `Persistent Sandbox ${this.sandboxId} response has no metadata.`,
      );
    if (this.#terminated) return;
    const previous = this.#session;
    const terminal = info.terminatedAt !== undefined;
    const assign = !this.#metadata || resume || terminal;
    this.#metadata = info;
    if (
      previous &&
      (previous.sandboxId !== info.currentSandboxId ||
        info.currentSessionExpired ||
        terminal)
    ) {
      this.#expired = true;
    }
    if (!assign || previous?.sandboxId === info.currentSandboxId) return;
    this.#session = info.currentSandboxId
      ? new SandboxImplV2(this.client, info.currentSandboxId)
      : undefined;
    this.#expired = info.currentSessionExpired || terminal;
    previous?.close();
    if (this.#closed) this.#session?.close();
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
    this.#applyMetadata(resp.sandbox);
  }

  /**
   * Stop the current session, which saves its state for the next `resume`,
   * and optionally wait for it to stop. The session first lets running commands finish,
   * for up to `drainTimeoutMs`, or for the Sandbox's own drain timeout if it's
   * undefined.
   *
   * Does nothing if the Sandbox is already paused. A paused Sandbox is never
   * resumed in order to pause it.
   */
  async pause(
    drainTimeoutMs: number | undefined,
    wait: boolean,
  ): Promise<void> {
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
    const observed = this.#session;
    const req = SxSandboxPauseRequest.create({
      sxId: this.sandboxId,
      drainTimeoutSecs:
        drainTimeoutMs !== undefined ? drainTimeoutMs / 1000 : undefined,
    });
    const resp = await retryWhileBusy(Date.now() + PAUSE_RETRY_TIMEOUT_MS, () =>
      this.client.cpClient.sxSandboxPause(req, { retries: 0 }),
    );
    if (observed === this.#session || resp.sandbox?.terminatedAt)
      this.#applyMetadata(resp.sandbox);
    if (!wait || !resp.sandboxId) return;
    // Wait on the session the pause stops, even if another handle has resumed
    // the Sandbox since.
    await new SandboxImplV2(this.client, resp.sandboxId).wait();
  }

  /** Start a session from the latest saved state, unless one is already running. */
  async resume(): Promise<void> {
    this.#checkNotTerminated();
    const req = SxSandboxResumeRequest.create({
      sxId: this.sandboxId,
    });
    const resp = await retryWhileBusy(
      Date.now() + RESUME_RETRY_TIMEOUT_MS,
      async () => {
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
      },
    );
    this.#applyMetadata(resp.sandbox, true);
    this.#checkNotTerminated();
    if (this.#expired || !this.#session)
      throw new SandboxPaused(PAUSED_MESSAGE);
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
    await (await this.#sessionForWork()).waitForScheduling(timeoutMs);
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
    sessionBound = false,
  ): Promise<[string, TaskCommandRouterClientImpl]> {
    this.#checkOpen();
    return await this.#run((s) => s.getCommandRouter(signal), sessionBound);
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
  ): Promise<TaskCommandRouterClientImpl> {
    // A sidecar container doesn't carry over to a replacement session.
    const sessionBound = !!request.containerId;
    let session = await this.#sessionForWork(sessionBound);
    for (let resumesLeft = MAX_RESUMES_PER_OPERATION; ; resumesLeft--) {
      let router: TaskCommandRouterClientImpl | undefined;
      try {
        [request.taskId, router] = await session.getCommandRouter();
        await router.execStart(request);
        return router;
      } catch (err) {
        const setupFailed = !router && !(err instanceof ClientClosedError);
        const rejected =
          err instanceof TaskShuttingDownError ||
          requestNotStarted(err) ||
          (err instanceof ClientError && err.code === Status.NOT_FOUND);
        // Only a command that never started can safely run on another session.
        if (!resumesLeft || !(setupFailed || rejected)) throw err;
        session = await this.#sessionAfterError(session, err, sessionBound);
      }
    }
  }

  async createSidecar(
    request: SidecarCreateRequest,
  ): Promise<SidecarCreateResult> {
    return await this.#run((s) => s.createSidecar(request));
  }
}
