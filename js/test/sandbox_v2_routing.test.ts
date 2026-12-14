import { afterEach, describe, expect, test, vi } from "vitest";
import { App, ExecutionError, Image, InvalidError, ModalClient } from "modal";
import { ClientError, Status } from "nice-grpc";

const V1_SANDBOX_ID = "sb-nGEijt9WbBMlGrsPH9FOaC";
const V2_SANDBOX_ID = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV";

afterEach(() => {
  vi.unstubAllEnvs();
});

function makeRoutingStub(
  opts: {
    getByNameError?: ClientError;
    getByNameEntry?: any;
    listPageError?: ClientError;
    listPages?: any[];
  } = {},
) {
  const stub = {
    v1Creates: 0,
    v2Creates: 0,
    v1Lookups: 0,
    v2Lookups: 0,
    v1Lists: 0,
    v2Lists: 0,
    v1TaskLookups: 0,
    listV2Req: undefined as any,
    getByNameReq: undefined as any,
    listPageReqs: [] as any[],
    async sandboxCreate(_req: any) {
      stub.v1Creates++;
      return { sandboxId: V1_SANDBOX_ID };
    },
    async sandboxGetTaskId(_req: any) {
      stub.v1TaskLookups++;
      return { taskId: "ta-v1-123" };
    },
    async sandboxCreateV2(_req: any) {
      stub.v2Creates++;
      return { sandboxId: V2_SANDBOX_ID, taskId: "ta-v2-123", tunnels: [] };
    },
    async sandboxGetFromName(_req: any) {
      stub.v1Lookups++;
      return { sandboxId: V1_SANDBOX_ID };
    },
    async sandboxGetByName(req: any) {
      stub.v2Lookups++;
      stub.getByNameReq = req;
      if (opts.getByNameError) throw opts.getByNameError;
      return {
        sandbox: opts.getByNameEntry ?? { sandbox: { id: V2_SANDBOX_ID } },
      };
    },
    async sandboxList(_req: any) {
      stub.v1Lists++;
      return { sandboxes: [] };
    },
    async sandboxListV2(req: any) {
      stub.v2Lists++;
      stub.listV2Req = req;
      return { sandboxes: [] };
    },
    async sandboxListPage(req: any) {
      stub.listPageReqs.push(req);
      if (opts.listPageError) throw opts.listPageError;
      return (
        opts.listPages?.[stub.listPageReqs.length - 1] ?? {
          sandboxes: [],
          nextPageToken: "",
        }
      );
    },
  };
  return stub;
}

function makeClient(stub: unknown, sandboxV2?: boolean): ModalClient {
  // Undefined leaves the setting at its default (V2); false opts out.
  vi.stubEnv(
    "MODAL_SANDBOX_V2",
    sandboxV2 === undefined ? undefined : sandboxV2 ? "1" : "0",
  );
  return new ModalClient({
    cpClient: stub as any,
    tokenId: "test-id",
    tokenSecret: "test-secret",
  });
}

const app = new App("ap-1234");

// Sandboxes are created on the V2 backend unless the sandboxV2 setting
// (MODAL_SANDBOX_V2) is disabled.
describe("MODAL_SANDBOX_V2 routing for create", () => {
  test("routes to the V2 backend by default", async () => {
    const stub = makeRoutingStub();
    const client = makeClient(stub);
    const image = new Image(client, "im-123", "");

    const sb = await client.sandboxes.create(app, image);
    expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
    expect(stub.v2Creates).toBe(1);
    expect(stub.v1Creates).toBe(0);
  });

  test("routes to the V2 backend when the flag is set", async () => {
    const stub = makeRoutingStub();
    const client = makeClient(stub, true);
    const image = new Image(client, "im-123", "");

    const sb = await client.sandboxes.create(app, image);
    expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
    expect(stub.v2Creates).toBe(1);
    expect(stub.v1Creates).toBe(0);
  });

  test("stays on V1 when a GPU is requested", async () => {
    const stub = makeRoutingStub();
    const client = makeClient(stub, true);
    const image = new Image(client, "im-123", "");

    const sb = await client.sandboxes.create(app, image, { gpu: "T4" });
    expect(sb.sandboxId).toBe(V1_SANDBOX_ID);
    expect(stub.v1Creates).toBe(1);
    expect(stub.v1TaskLookups).toBe(1);
    expect(stub.v2Creates).toBe(0);
  });

  test("stays on V1 when a list of GPUs is requested", async () => {
    const stub = makeRoutingStub();
    const client = makeClient(stub, true);
    const image = new Image(client, "im-123", "");

    const sb = await client.sandboxes.create(app, image, {
      gpu: ["A10G", "T4"],
    });
    expect(sb.sandboxId).toBe(V1_SANDBOX_ID);
    expect(stub.v1Creates).toBe(1);
    expect(stub.v1TaskLookups).toBe(1);
    expect(stub.v2Creates).toBe(0);
  });

  test("stays on V1 when the flag is disabled", async () => {
    const stub = makeRoutingStub();
    const client = makeClient(stub, false);
    const image = new Image(client, "im-123", "");

    const sb = await client.sandboxes.create(app, image);
    expect(sb.sandboxId).toBe(V1_SANDBOX_ID);
    expect(stub.v1Creates).toBe(1);
    expect(stub.v1TaskLookups).toBe(1);
    expect(stub.v2Creates).toBe(0);
  });
});

describe("MODAL_SANDBOX_V2 routing for fromName", () => {
  test("returns the V2 Sandbox when one matches", async () => {
    const stub = makeRoutingStub();
    const client = makeClient(stub, true);

    const sb = await client.sandboxes.fromName("my-app", "my-sandbox");
    expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
    expect(stub.v2Lookups).toBe(1);
    expect(stub.v1Lookups).toBe(0);
  });

  test("returns a persistent Sandbox", async () => {
    const stub = makeRoutingStub({
      getByNameEntry: { sxSandbox: { sxId: "sx-123" } },
    });
    const client = makeClient(stub, true);

    const sb = await client.sandboxes.fromName("my-app", "my-sandbox", {
      environment: "my-env",
    });
    expect(sb.sandboxId).toBe("sx-123");
    expect(stub.getByNameReq.name).toBe("my-sandbox");
    expect(stub.getByNameReq.appName).toBe("my-app");
    expect(stub.getByNameReq.environmentName).toBe("my-env");
    expect(stub.v1Lookups).toBe(0);
  });

  test("raises for a kind of Sandbox it doesn't know", async () => {
    const stub = makeRoutingStub({ getByNameEntry: {} });
    const client = makeClient(stub, true);

    await expect(
      client.sandboxes.fromName("my-app", "my-sandbox"),
    ).rejects.toThrow(ExecutionError);
    expect(stub.v1Lookups).toBe(0);
  });

  test("falls back to V1 when V2 has no match", async () => {
    const stub = makeRoutingStub({
      getByNameError: new ClientError(
        "/modal.client.ModalClient/SandboxGetByName",
        Status.NOT_FOUND,
        "no such sandbox",
      ),
    });
    const client = makeClient(stub, true);

    const sb = await client.sandboxes.fromName("my-app", "my-sandbox");
    expect(sb.sandboxId).toBe(V1_SANDBOX_ID);
    expect(stub.v2Lookups).toBe(1);
    expect(stub.v1Lookups).toBe(1);
  });

  test("propagates V2 errors other than not-found", async () => {
    const stub = makeRoutingStub({
      getByNameError: new ClientError(
        "/modal.client.ModalClient/SandboxGetByName",
        Status.INTERNAL,
        "boom",
      ),
    });
    const client = makeClient(stub, true);

    await expect(
      client.sandboxes.fromName("my-app", "my-sandbox"),
    ).rejects.toThrow();
    expect(stub.v1Lookups).toBe(0);
  });

  test("resolves through the V2 backend by default", async () => {
    const stub = makeRoutingStub();
    const client = makeClient(stub);

    const sb = await client.sandboxes.fromName("my-app", "my-sandbox");
    expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
    expect(stub.v2Lookups).toBe(1);
    expect(stub.v1Lookups).toBe(0);
  });

  test("stays on V1 when the flag is disabled", async () => {
    const stub = makeRoutingStub();
    const client = makeClient(stub, false);

    const sb = await client.sandboxes.fromName("my-app", "my-sandbox");
    expect(sb.sandboxId).toBe(V1_SANDBOX_ID);
    expect(stub.v1Lookups).toBe(1);
    expect(stub.v2Lookups).toBe(0);
  });
});

describe("MODAL_SANDBOX_V2 routing for list", () => {
  test("lists an App through the paged list when the flag is set", async () => {
    const stub = makeRoutingStub();
    const client = makeClient(stub, true);

    let yielded = 0;
    for await (const _ of client.sandboxes.list({
      appId: "ap-1234",
      tags: { env: "prod" },
    })) {
      yielded++;
    }

    expect(yielded).toBe(0);
    expect(stub.listPageReqs).toEqual([
      {
        appId: "ap-1234",
        tags: [{ tagName: "env", tagValue: "prod" }],
        pageToken: "",
      },
    ]);
    expect(stub.v2Lists).toBe(0);
    expect(stub.v1Lists).toBe(0);
  });

  test("lists an App's persistent Sandboxes across pages", async () => {
    const persistentId = "sx-" + "1".repeat(25);
    const stub = makeRoutingStub({
      listPages: [
        {
          sandboxes: [
            { sandbox: { id: V2_SANDBOX_ID, metadata: { appId: "ap-1234" } } },
            { sxSandbox: { sxId: persistentId, appId: "ap-1234" } },
          ],
          nextPageToken: "page-2",
        },
        {
          // A kind of Sandbox this client doesn't know is skipped.
          sandboxes: [{}, { sandbox: { id: V1_SANDBOX_ID } }],
          nextPageToken: "",
        },
      ],
    });
    const client = makeClient(stub, true);

    const ids: string[] = [];
    for await (const sb of client.sandboxes.list({ appId: "ap-1234" })) {
      ids.push(sb.sandboxId);
    }

    expect(ids).toEqual([V2_SANDBOX_ID, persistentId, V1_SANDBOX_ID]);
    expect(stub.listPageReqs.map((req) => req.pageToken)).toEqual([
      "",
      "page-2",
    ]);
  });

  test("lists an environment through the V2 backend by default", async () => {
    const stub = makeRoutingStub();
    const client = makeClient(stub);

    let yielded = 0;
    for await (const _ of client.sandboxes.list()) {
      yielded++;
    }

    expect(yielded).toBe(0);
    expect(stub.v2Lists).toBe(1);
    expect(stub.listPageReqs).toEqual([]);
    expect(stub.v1Lists).toBe(0);
  });

  test("stays on V1 when the flag is disabled", async () => {
    const stub = makeRoutingStub();
    const client = makeClient(stub, false);

    let yielded = 0;
    for await (const _ of client.sandboxes.list()) {
      yielded++;
    }

    expect(yielded).toBe(0);
    expect(stub.v1Lists).toBe(1);
    expect(stub.v2Lists).toBe(0);
    expect(stub.listPageReqs).toEqual([]);
  });

  test("translates invalid requests to InvalidError", async () => {
    const stub = makeRoutingStub({
      listPageError: new ClientError(
        "/modal.client.ModalClient/SandboxListPage",
        Status.INVALID_ARGUMENT,
        "invalid app ID",
      ),
    });
    const client = makeClient(stub, true);

    const listing = client.sandboxes.list({ appId: "not-an-app-id" });
    await expect(listing.next()).rejects.toThrow(InvalidError);
  });
});
