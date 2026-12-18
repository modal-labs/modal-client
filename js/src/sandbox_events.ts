import { isIP } from "node:net";
import { ClientError, Status } from "nice-grpc";
import {
  type SandboxEvent as ProtoEvent,
  SandboxEventState as ProtoEventState,
  SandboxEventType as ProtoEventType,
  SandboxGetEventsRequest,
  type SandboxGetEventsResponse,
} from "../proto/modal_proto/api";
import type { ModalClient } from "./client";
import { InvalidError } from "./errors";

/** The kind of activity recorded by a Sandbox event. */
export type SandboxEventType = "exec" | "tcp" | "http";

/** The state of a Sandbox event. */
export type SandboxEventState = "in_progress" | "completed";

/** Filters and time range for fetching Sandbox events. */
export interface SandboxEventFetchParams {
  /** Inclusive start. Defaults to when the Sandbox was created. */
  since?: Date;
  /** Exclusive end. Defaults to the current time. */
  until?: Date;
  /** Include only events of this type. */
  eventType?: SandboxEventType;
  /** Include only events in this state. */
  eventState?: SandboxEventState;
}

/** Filters and count for fetching the most recent Sandbox events. */
export interface SandboxEventTailParams {
  /** Maximum number of events, between 1 and 1,000. Defaults to 100. */
  count?: number;
  /** Include only events of this type. */
  eventType?: SandboxEventType;
  /** Include only events in this state. */
  eventState?: SandboxEventState;
}

/** A Sandbox command execution. `command` is only the first argument (argv[0]). */
export interface SandboxExecEvent {
  readonly type: "exec";
  readonly command: string;
  readonly exitCode?: number;
  readonly bytesIn?: number;
  readonly bytesStdout?: number;
  readonly bytesStderr?: number;
  readonly receivedAt: Date;
  readonly startedAt?: Date;
  readonly finishedAt?: Date;
  /** Time from start to finish, if both are known. */
  readonly durationMs?: number;
}

/** A TCP connection received by a Sandbox. */
export interface SandboxTCPEvent {
  readonly type: "tcp";
  /** The client's IP address, if recorded and valid. */
  readonly sourceIp?: string;
  readonly port: number;
  readonly bytesIn?: number;
  readonly bytesOut?: number;
  readonly errorReason?: string;
  readonly receivedAt: Date;
  readonly connectedAt?: Date;
  readonly closedAt?: Date;
  /** Time from receipt to close, if closed. */
  readonly durationMs?: number;
}

/** An HTTP request received by a Sandbox. `path` excludes the query string. */
export interface SandboxHTTPEvent {
  readonly type: "http";
  readonly method: string;
  readonly path: string;
  readonly statusCode?: number;
  /** The client's IP address, if recorded and valid. */
  readonly sourceIp?: string;
  readonly port: number;
  readonly bytesIn?: number;
  readonly bytesOut?: number;
  readonly receivedAt: Date;
  readonly connectedAt?: Date;
  readonly upgradedAt?: Date;
  readonly finishedAt?: Date;
  /** Time from receipt to finish, if finished. */
  readonly durationMs?: number;
  /** Whether the request was upgraded to a WebSocket connection. */
  readonly websocket: boolean;
}

/** Exec, TCP, or HTTP activity recorded by a Sandbox. */
export type SandboxEvent =
  | SandboxExecEvent
  | SandboxTCPEvent
  | SandboxHTTPEvent;

function toEventType(eventType?: SandboxEventType): ProtoEventType {
  switch (eventType) {
    case undefined:
      return ProtoEventType.SANDBOX_EVENT_TYPE_UNSPECIFIED;
    case "exec":
      return ProtoEventType.SANDBOX_EVENT_TYPE_EXEC;
    case "tcp":
      return ProtoEventType.SANDBOX_EVENT_TYPE_TCP;
    case "http":
      return ProtoEventType.SANDBOX_EVENT_TYPE_HTTP;
    default:
      throw new InvalidError('eventType must be "exec", "tcp", or "http".');
  }
}

function toEventState(eventState?: SandboxEventState): ProtoEventState {
  switch (eventState) {
    case undefined:
      return ProtoEventState.SANDBOX_EVENT_STATE_UNSPECIFIED;
    case "in_progress":
      return ProtoEventState.SANDBOX_EVENT_STATE_IN_PROGRESS;
    case "completed":
      return ProtoEventState.SANDBOX_EVENT_STATE_COMPLETED;
    default:
      throw new InvalidError(
        'eventState must be "in_progress" or "completed".',
      );
  }
}

function durationMs(start?: Date, end?: Date): number | undefined {
  return start && end ? end.getTime() - start.getTime() : undefined;
}

function* decodeEvents(events: ProtoEvent[]): Generator<SandboxEvent> {
  for (const { exec, tcp, http } of events) {
    if (exec) {
      yield {
        type: "exec",
        command: exec.command,
        exitCode: exec.exitCode,
        bytesIn: exec.bytesIn,
        bytesStdout: exec.bytesStdout,
        bytesStderr: exec.bytesStderr,
        receivedAt: exec.receivedAt ?? new Date(0),
        startedAt: exec.startedAt,
        finishedAt: exec.finishedAt,
        durationMs: durationMs(exec.startedAt, exec.finishedAt),
      };
    } else if (tcp) {
      const receivedAt = tcp.receivedAt ?? new Date(0);
      yield {
        type: "tcp",
        receivedAt,
        sourceIp: isIP(tcp.sourceIp) ? tcp.sourceIp : undefined,
        port: tcp.port,
        bytesIn: tcp.bytesIn,
        bytesOut: tcp.bytesOut,
        errorReason: tcp.errorReason,
        connectedAt: tcp.connectedAt,
        closedAt: tcp.closedAt,
        durationMs: durationMs(receivedAt, tcp.closedAt),
      };
    } else if (http) {
      const receivedAt = http.receivedAt ?? new Date(0);
      yield {
        type: "http",
        receivedAt,
        sourceIp: isIP(http.sourceIp) ? http.sourceIp : undefined,
        method: http.method,
        path: http.path,
        statusCode: http.statusCode,
        port: http.port,
        bytesIn: http.bytesIn,
        bytesOut: http.bytesOut,
        connectedAt: http.connectedAt,
        upgradedAt: http.upgradedAt,
        finishedAt: http.finishedAt,
        durationMs: durationMs(receivedAt, http.finishedAt),
        websocket: http.upgradedAt !== undefined,
      };
    }
  }
}

/** Namespace for fetching exec, TCP, and HTTP activity in a Sandbox. */
export class SandboxEvents {
  /** @ignore */
  constructor(
    private readonly client: ModalClient,
    private readonly sandboxId: string,
    private readonly ensureAttached: () => void,
  ) {}

  /**
   * Fetch Sandbox events in a time range, oldest first.
   *
   * Each result reflects the event's latest known state when it was fetched.
   * Recent events may not appear yet.
   *
   * Events correspond to command executions, HTTP requests, or TCP connections.
   * Exec events capture only the first argument passed to `exec()`. HTTP paths
   * exclude query strings.
   *
   * @example
   * ```typescript
   * import { ModalClient } from "modal";
   *
   * const client = new ModalClient();
   * const sandbox = await client.sandboxes.fromId("sb-...");
   * for await (const event of sandbox.events.fetch({
   *   since: new Date(Date.now() - 60 * 60 * 1_000),
   *   eventType: "exec",
   *   eventState: "completed",
   * })) {
   *   if (event.type === "exec") console.log(event.command, event.exitCode);
   * }
   * ```
   */
  async *fetch(
    params: SandboxEventFetchParams = {},
  ): AsyncIterable<SandboxEvent> {
    const { since, until } = params;
    if (
      (since !== undefined && !Number.isFinite(since.getTime())) ||
      (until !== undefined && !Number.isFinite(until.getTime()))
    ) {
      throw new InvalidError("since and until must be valid dates.");
    }
    if (since !== undefined && until !== undefined && since >= until) {
      throw new InvalidError("since must be before until.");
    }
    const eventType = toEventType(params.eventType);
    const state = toEventState(params.eventState);
    this.ensureAttached();
    const range = {
      since: since === undefined ? undefined : new Date(since),
      until: until === undefined ? undefined : new Date(until),
    };
    let pageToken = "";
    do {
      const response = await this.#getEvents(
        SandboxGetEventsRequest.create({
          sandboxId: this.sandboxId,
          range,
          eventType,
          state,
          pageToken,
        }),
      );
      yield* decodeEvents(response.events);
      pageToken = response.nextPageToken;
    } while (pageToken);
  }

  /**
   * Fetch up to `count` of the most recent matching Sandbox events, oldest first.
   * This does not follow new events.
   *
   * @example
   * ```typescript
   * for await (const event of sandbox.events.tail({ count: 10, eventType: "http" })) {
   *   if (event.type === "http") console.log(event.method, event.path, event.statusCode);
   * }
   * ```
   */
  async *tail(
    params: SandboxEventTailParams = {},
  ): AsyncIterable<SandboxEvent> {
    const { count = 100 } = params;
    if (!Number.isInteger(count) || count < 1 || count > 1_000) {
      throw new InvalidError("count must be an integer between 1 and 1000.");
    }
    const eventType = toEventType(params.eventType);
    const state = toEventState(params.eventState);
    this.ensureAttached();
    const response = await this.#getEvents(
      SandboxGetEventsRequest.create({
        sandboxId: this.sandboxId,
        tail: { count },
        eventType,
        state,
      }),
    );
    yield* decodeEvents(response.events);
  }

  async #getEvents(
    request: SandboxGetEventsRequest,
  ): Promise<SandboxGetEventsResponse> {
    try {
      return await this.client.cpClient.sandboxGetEvents(request);
    } catch (err) {
      if (err instanceof ClientError && err.code === Status.INVALID_ARGUMENT) {
        throw new InvalidError(err.details || err.message);
      }
      throw err;
    }
  }
}
