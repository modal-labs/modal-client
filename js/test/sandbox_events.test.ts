import { expect, test } from "vitest";
import {
  ClientClosedError,
  InvalidError,
  type SandboxEventState,
  type SandboxEventType,
} from "modal";
import {
  SandboxEventState as ProtoEventState,
  SandboxEventType as ProtoEventType,
  SandboxGetEventsRequest,
  SandboxGetEventsResponse,
} from "../proto/modal_proto/api";
import { createMockModalClients } from "../test-support/grpc_mock";

const receivedAt = new Date("2026-10-01T12:00:00Z");
const startedAt = new Date("2026-10-01T12:00:01Z");
const finishedAt = new Date("2026-10-01T12:00:03Z");

async function collect<T>(events: AsyncIterable<T>): Promise<T[]> {
  const result: T[] = [];
  for await (const event of events) result.push(event);
  return result;
}

test("Sandbox events fetch forwards bounds and filters across pages", async () => {
  const { mockClient, mockCpClient } = createMockModalClients();
  const sandbox = await mockClient.sandboxes.fromId("sb-test");
  const request = SandboxGetEventsRequest.create({
    sandboxId: sandbox.sandboxId,
    range: { since: receivedAt, until: finishedAt },
    eventType: ProtoEventType.SANDBOX_EVENT_TYPE_EXEC,
    state: ProtoEventState.SANDBOX_EVENT_STATE_COMPLETED,
  });
  mockCpClient.handleUnary("/SandboxGetEvents", (req) => {
    expect(req).toEqual(request);
    return SandboxGetEventsResponse.create({
      events: [{}],
      nextPageToken: "next",
    });
  });
  mockCpClient.handleUnary("/SandboxGetEvents", (req) => {
    expect(req).toEqual({ ...request, pageToken: "next" });
    return SandboxGetEventsResponse.create({
      events: [
        {
          exec: {
            command: "ls",
            receivedAt,
            startedAt,
            finishedAt,
            exitCode: 0,
            bytesStdout: 0,
          },
        },
        { exec: { command: "pwd", receivedAt: startedAt } },
      ],
    });
  });
  const events = await collect(
    sandbox.events.fetch({
      since: receivedAt,
      until: finishedAt,
      eventType: "exec",
      eventState: "completed",
    }),
  );
  expect(events).toEqual([
    {
      type: "exec",
      command: "ls",
      receivedAt,
      startedAt,
      finishedAt,
      exitCode: 0,
      bytesStdout: 0,
      durationMs: 2000,
    },
    { type: "exec", command: "pwd", receivedAt: startedAt },
  ]);
  mockCpClient.assertExhausted();
});

test("Sandbox events tail returns one page, with TCP and HTTP activity", async () => {
  const { mockClient, mockCpClient } = createMockModalClients();
  const sandbox = await mockClient.sandboxes.fromId("sb-test");
  mockCpClient.handleUnary("/SandboxGetEvents", (req) => {
    expect(req).toEqual(
      SandboxGetEventsRequest.create({
        sandboxId: sandbox.sandboxId,
        tail: { count: 100 },
      }),
    );
    return SandboxGetEventsResponse.create({
      events: [
        {
          tcp: {
            sourceIp: "2001:db8::1",
            port: 443,
            receivedAt,
            closedAt: startedAt,
            errorReason: "",
          },
        },
        {
          http: {
            method: "GET",
            path: "/ws",
            statusCode: 101,
            sourceIp: "unknown",
            port: 443,
            receivedAt: startedAt,
            upgradedAt: startedAt,
            finishedAt,
            bytesOut: 0,
          },
        },
      ],
      nextPageToken: "ignored",
    });
  });
  expect(await collect(sandbox.events.tail())).toEqual([
    {
      type: "tcp",
      sourceIp: "2001:db8::1",
      port: 443,
      receivedAt,
      closedAt: startedAt,
      errorReason: "",
      durationMs: 1000,
    },
    {
      type: "http",
      method: "GET",
      path: "/ws",
      statusCode: 101,
      port: 443,
      receivedAt: startedAt,
      upgradedAt: startedAt,
      finishedAt,
      bytesOut: 0,
      durationMs: 2000,
      websocket: true,
    },
  ]);
  mockCpClient.assertExhausted();
});

test("Sandbox events fetch stops on early exit and surfaces a later page error", async () => {
  const { mockClient, mockCpClient } = createMockModalClients();
  const sandbox = await mockClient.sandboxes.fromId("sb-test");
  const firstPage = (req: unknown) => {
    expect(req).toEqual(
      SandboxGetEventsRequest.create({
        sandboxId: sandbox.sandboxId,
        range: {},
      }),
    );
    return SandboxGetEventsResponse.create({
      events: [{ exec: { command: "ls", receivedAt } }],
      nextPageToken: "next",
    });
  };
  mockCpClient.handleUnary("/SandboxGetEvents", firstPage);
  const events = sandbox.events.fetch();
  for await (const event of events) {
    expect(event).toMatchObject({ type: "exec", command: "ls" });
    break;
  }
  mockCpClient.assertExhausted();

  mockCpClient.handleUnary("/SandboxGetEvents", firstPage);
  const failure = new Error("could not get the next page");
  mockCpClient.handleUnary("/SandboxGetEvents", () => {
    throw failure;
  });
  await expect(collect(sandbox.events.fetch())).rejects.toBe(failure);
  mockCpClient.assertExhausted();
});

test("Sandbox events rejects invalid options, persistent Sandboxes and detached handles", async () => {
  const { mockClient } = createMockModalClients();
  const sandbox = await mockClient.sandboxes.fromId("sb-test");
  const events = sandbox.events;
  for (const count of [0, 1001, 1.5]) {
    await expect(collect(events.tail({ count }))).rejects.toBeInstanceOf(
      InvalidError,
    );
  }
  await expect(
    collect(events.fetch({ since: receivedAt, until: receivedAt })),
  ).rejects.toBeInstanceOf(InvalidError);
  await expect(
    collect(events.fetch({ since: new Date(NaN) })),
  ).rejects.toBeInstanceOf(InvalidError);
  await expect(
    collect(events.fetch({ eventType: "tpc" as SandboxEventType })),
  ).rejects.toBeInstanceOf(InvalidError);
  await expect(
    collect(events.tail({ eventState: "done" as SandboxEventState })),
  ).rejects.toBeInstanceOf(InvalidError);
  const persistent = await mockClient.sandboxes.fromId("sx-test");
  expect(() => persistent.events).toThrow(/persistent Sandboxes/);
  sandbox.detach();
  expect(() => sandbox.events).toThrow(ClientClosedError);
  await expect(collect(events.tail())).rejects.toBeInstanceOf(
    ClientClosedError,
  );
});
