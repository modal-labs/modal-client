import { parseGpuConfig } from "../src/app";
import {
  buildOutboundNetworkAccess,
  buildSandboxCreateRequestProto,
  buildSandboxCreateV2RequestProto,
  buildTaskExecStartRequestProto,
  buildTaskMountDirectoryRequestProto,
  buildTaskSnapshotDirectoryRequestProto,
  ContainerProcess,
  getSandboxVersion,
  Probe,
  Sandbox,
  SandboxVersion,
  validateExecArgs,
  validateEncryptionKey,
} from "../src/sandbox";
import { newSandboxImpl } from "../src/sandbox_common";
import { expect, test, onTestFinished, vi } from "vitest";
import {
  FileDescriptor,
  GPUConfig,
  PTYInfo_PTYType,
  NetworkAccess_NetworkAccessType,
  OidcSubjectVersion,
  GenericResult_GenericStatus,
  ImageGetOrCreateResponse,
  AppGetOrCreateResponse,
  SandboxContainerCreateV2Response,
  SandboxCreateResponse,
  SandboxCreateV2Request,
  SandboxCreateV2Response,
  SandboxGetExitSnapshotResponse_ErrorCode,
  SandboxGetStatusResponse,
  SandboxRestoreV2Response,
  SandboxSetOutboundPolicyRequest,
  SandboxSnapshotGetResponse,
  SandboxHandleMetadata,
  SandboxGetFromNameResponse,
  SandboxListPageResponse,
  SandboxListResponse,
  SandboxRestoreResponse,
  SandboxWaitResponse,
  SandboxGetTaskIdResponse,
  AppFetchLogsResponse,
  SandboxStatus as SandboxStatusProto,
  SandboxStatus_State,
  SandboxStatus_TerminationReason,
} from "../proto/modal_proto/api";
import { createMockModalClients } from "../test-support/grpc_mock";
import { TaskCommandRouterClientImpl } from "../src/task_command_router_client";
import { SecretFromObjectHydrator } from "../src/secret";
import { SandboxSnapshot } from "../src/sandbox_snapshot";
import {
  SandboxStdioReadV2Response,
  TaskExecStdioReadResponse,
  TaskExecStdoutConfig,
  TaskSetNetworkAccessRequest,
  TaskSetExperimentalOutboundPolicyRequest,
  TaskSnapshotFilesystemRequest,
  TaskSnapshotMemoryRequest,
} from "../proto/modal_proto/task_command_router";
import {
  ClientClosedError,
  App,
  CloudBucketMount,
  AlreadyExistsError,
  ConflictError,
  ExecutionError,
  Image,
  InvalidError,
  ModalClient,
  NotFoundError,
  ExperimentalOutboundPolicy,
  OutboundPolicy,
  OutboundRoute,
  ResourceExhaustedError,
  type SandboxListParams,
  Secret,
  SnapshotCreationError,
  TimeoutError,
  Volume,
} from "modal";
import { ClientError, Status } from "nice-grpc";

const V1_SANDBOX_ID = "sb-nGEijt9WbBMlGrsPH9FOaC";
const V2_SANDBOX_ID = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAV";

function mockCommandRouter(methods: Record<string, unknown>): void {
  const connect = vi
    .spyOn(TaskCommandRouterClientImpl, "connect")
    .mockResolvedValue({
      close: vi.fn(),
      ...methods,
    } as unknown as TaskCommandRouterClientImpl);
  onTestFinished(() => connect.mockRestore());
}

const TASK_ID = "ta-v2-123";
const APP_ID = "ap-1234";
const IMAGE_ID = "im-123";
type SandboxMock = ReturnType<typeof createMockModalClients>["mockCpClient"];

function mockCreateClient(sandboxV2 = true) {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  mc.profile.sandboxV2 = sandboxV2;
  return { mc, mock, app: new App(APP_ID), image: new Image(mc, IMAGE_ID, "") };
}

function handleSandboxCreate(
  mock: SandboxMock,
  definition: Partial<NonNullable<SandboxCreateV2Request["definition"]>> = {},
) {
  mock.handleUnary("/SandboxCreateV2", (req) => {
    expect(req).toMatchObject({
      appId: APP_ID,
      definition: { imageId: IMAGE_ID, ...definition },
    });
    return SandboxCreateV2Response.create({
      sandboxId: V2_SANDBOX_ID,
      taskId: TASK_ID,
    });
  });
}

function handleSandboxTerminate(mock: SandboxMock, sandboxId = V2_SANDBOX_ID) {
  mock.handleUnary(
    sandboxId === V1_SANDBOX_ID ? "/SandboxTerminate" : "/SandboxTerminateV2",
    (req) => {
      expect(req).toEqual({ sandboxId });
      return {};
    },
  );
}

function handleSandboxWait(
  mock: SandboxMock,
  status: GenericResult_GenericStatus,
  exitcode = 0,
) {
  mock.handleUnary("/SandboxWaitV2", (req) => {
    expect(req).toEqual({ sandboxId: V2_SANDBOX_ID, timeout: 10 });
    return SandboxWaitResponse.create({ result: { status, exitcode } });
  });
}

async function* sandboxOutput(...chunks: string[]) {
  for (const chunk of chunks) {
    yield SandboxStdioReadV2Response.create({
      data: new TextEncoder().encode(chunk),
    });
  }
}

async function* execOutput(data: string | Uint8Array) {
  yield TaskExecStdioReadResponse.create({
    data: typeof data === "string" ? new TextEncoder().encode(data) : data,
  });
}

function mockExecRouter(methods: Record<string, unknown>) {
  const execStart = vi.fn().mockResolvedValue(undefined);
  mockCommandRouter({ execStart, ...methods });
  return execStart;
}

test("CreateOneSandbox", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  const readinessProbe = Probe.withExec(["true"]);
  handleSandboxCreate(mock, { readinessProbe: readinessProbe.toProto() });
  handleSandboxTerminate(mock);
  handleSandboxWait(
    mock,
    GenericResult_GenericStatus.GENERIC_STATUS_TERMINATED,
  );
  const sandboxWaitUntilReady = vi.fn().mockResolvedValue({});
  mockCommandRouter({ sandboxWaitUntilReady });
  const sb = await mc.sandboxes.create(app, image, { readinessProbe });
  expect(sb.sandboxId).toBeTruthy();
  await sb.waitUntilReady();
  expect(sandboxWaitUntilReady).toHaveBeenCalledWith(TASK_ID, 300_000);
  expect(await sb.terminate({ wait: true })).toBe(137);
  mock.assertExhausted();
});

test("CreateOneSandboxTerminateWaitWorks", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  const readinessProbe = Probe.withExec(["true"]);
  handleSandboxCreate(mock, { readinessProbe: readinessProbe.toProto() });
  handleSandboxTerminate(mock);
  handleSandboxWait(
    mock,
    GenericResult_GenericStatus.GENERIC_STATUS_TERMINATED,
  );
  const sandboxWaitUntilReady = vi.fn().mockResolvedValue({});
  mockCommandRouter({ sandboxWaitUntilReady });
  const sb = await mc.sandboxes.create(app, image, { readinessProbe });
  expect(sb.sandboxId).toBeTruthy();
  await sb.waitUntilReady();
  expect(sandboxWaitUntilReady).toHaveBeenCalledWith(TASK_ID, 300_000);
  await sb.terminate();
  expect(await sb.wait()).toBe(137);
  mock.assertExhausted();
});

test("PassCatToStdin", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock, { entrypointArgs: ["cat"] });
  const input = "this is input that should be mirrored by cat";
  const sandboxStdinWriteV2 = vi.fn().mockResolvedValue({});
  const sandboxStdioReadV2 = vi.fn(() => sandboxOutput(input));
  mockCommandRouter({ sandboxStdinWriteV2, sandboxStdioReadV2 });
  const sb = await mc.sandboxes.create(app, image, { command: ["cat"] });
  await sb.stdin.writeText(input);
  await sb.stdin.close();
  expect(await sb.stdout.readText()).toBe(input);
  expect(sandboxStdinWriteV2.mock.calls).toEqual([
    [TASK_ID, 0, new TextEncoder().encode(input), false],
    [TASK_ID, input.length, new Uint8Array(0), true],
  ]);
  expect(sandboxStdioReadV2).toHaveBeenCalledWith(
    TASK_ID,
    FileDescriptor.FILE_DESCRIPTOR_STDOUT,
    expect.any(AbortSignal),
  );
  mock.assertExhausted();
});

test("SandboxStdoutStaysReadableAfterTerminate", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  handleSandboxTerminate(mock);
  const sandboxStdioReadV2 = vi.fn(() =>
    sandboxOutput("line-one\n", "line-two\n"),
  );
  mockCommandRouter({ sandboxStdioReadV2 });
  const sb = await mc.sandboxes.create(app, image);
  const reader = sb.stdout.getReader();
  const first = await reader.read();
  expect(first.done).toBe(false);
  reader.releaseLock();
  await sb.terminate();
  const output = (first.value ?? "") + (await sb.stdout.readText());
  expect(output).toContain("line-one");
  expect(output).toContain("line-two");
  expect(sandboxStdioReadV2).toHaveBeenCalledTimes(1);
  mock.assertExhausted();
});

test("SandboxFirstStdoutReadAfterTerminate", async () => {
  const { mc, mock, app, image } = mockCreateClient(false);
  mock.handleUnary("/SandboxCreate", (req) => {
    expect(req).toMatchObject({
      appId: APP_ID,
      definition: { imageId: IMAGE_ID },
    });
    return SandboxCreateResponse.create({ sandboxId: V1_SANDBOX_ID });
  });
  mock.handleUnary("/SandboxGetTaskId", (req) => {
    expect(req).toMatchObject({ sandboxId: V1_SANDBOX_ID });
    return SandboxGetTaskIdResponse.create({ taskId: TASK_ID });
  });
  handleSandboxTerminate(mock, V1_SANDBOX_ID);
  const sandboxGetLogs = vi.fn(async function* () {
    yield { entryId: "1-0", items: [{ data: "only-line\n" }], eof: true };
  });
  Object.assign(mock, { sandboxGetLogs });
  const sb = await mc.sandboxes.create(app, image);
  await sb.terminate();
  expect(sandboxGetLogs).not.toHaveBeenCalled();
  expect(await sb.stdout.readText()).toContain("only-line");
  expect(sandboxGetLogs).toHaveBeenCalledWith(
    expect.objectContaining({
      sandboxId: V1_SANDBOX_ID,
      fileDescriptor: FileDescriptor.FILE_DESCRIPTOR_STDOUT,
    }),
    expect.anything(),
  );
  mock.assertExhausted();
});

test("SandboxFirstStdoutReadAfterTerminateV2", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  handleSandboxTerminate(mock);
  const sandboxStdioReadV2 = vi.fn(() => sandboxOutput("only-line\n"));
  mockCommandRouter({ sandboxStdioReadV2 });
  const sb = await mc.sandboxes.create(app, image);
  await sb.terminate();
  expect(sandboxStdioReadV2).not.toHaveBeenCalled();
  expect(await sb.stdout.readText()).toContain("only-line");
  expect(sandboxStdioReadV2).toHaveBeenCalledWith(
    TASK_ID,
    FileDescriptor.FILE_DESCRIPTOR_STDOUT,
    expect.any(AbortSignal),
  );
  mock.assertExhausted();
});

test("IgnoreLargeStdout", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const execStdioRead = vi.fn();
  const execStart = mockExecRouter({
    execWait: vi.fn().mockResolvedValue({ code: 0 }),
    execStdioRead,
  });
  const sb = await mc.sandboxes.create(app, image);
  const p = await sb.exec(["python", "-c", `print("a" * 1_000_000)`], {
    stdout: "ignore",
  });
  expect(await p.stdout.readText()).toBe("");
  expect(await p.wait()).toBe(0);
  expect(execStart).toHaveBeenCalledWith(
    expect.objectContaining({
      taskId: TASK_ID,
      stdoutConfig: TaskExecStdoutConfig.TASK_EXEC_STDOUT_CONFIG_DEVNULL,
    }),
  );
  expect(execStdioRead).not.toHaveBeenCalled();
  mock.assertExhausted();
});

test("SandboxCreateOptions", async () => {
  const { mc, mock, app, image } = mockCreateClient();

  handleSandboxCreate(mock, {
    entrypointArgs: ["echo", "hello, params"],
    cloudProviderStr: "aws",
    schedulerPlacement: expect.objectContaining({
      regions: ["us-east-1", "us-west-2"],
    }),
    verbose: true,
  });
  const sb = await mc.sandboxes.create(app, image, {
    command: ["echo", "hello, params"],
    cloud: "aws",
    regions: ["us-east-1", "us-west-2"],
    verbose: true,
  });

  expect(sb.sandboxId).toMatch(/^sb-/);

  mock.handleUnary("/SandboxCreateV2", (req) => {
    expect(req).toMatchObject({
      definition: { cloudProviderStr: "invalid-cloud" },
    });
    throw new ClientError(
      "/SandboxCreateV2",
      Status.INVALID_ARGUMENT,
      "invalid cloud",
    );
  });
  mock.handleUnary("/SandboxCreateV2", (req) => {
    expect(req).toMatchObject({
      definition: { schedulerPlacement: { regions: ["invalid-region"] } },
    });
    throw new ClientError(
      "/SandboxCreateV2",
      Status.INVALID_ARGUMENT,
      "invalid region",
    );
  });

  await expect(
    mc.sandboxes.create(app, image, {
      cloud: "invalid-cloud",
    }),
  ).rejects.toThrow("INVALID_ARGUMENT");

  await expect(
    mc.sandboxes.create(app, image, {
      regions: ["invalid-region"],
    }),
  ).rejects.toThrow("INVALID_ARGUMENT");
  mock.assertExhausted();
});

test("SandboxExecOptions", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const execStart = mockExecRouter({
    execStdioRead: () => execOutput("/tmp\n"),
    execWait: vi.fn().mockResolvedValue({ code: 0 }),
  });
  const sb = await mc.sandboxes.create(app, image);
  const p = await sb.exec(["pwd"], { workdir: "/tmp", timeoutMs: 5000 });
  expect(await p.stdout.readText()).toBe("/tmp\n");
  expect(await p.wait()).toBe(0);
  expect(execStart).toHaveBeenCalledWith(
    expect.objectContaining({
      taskId: TASK_ID,
      commandArgs: ["pwd"],
      workdir: "/tmp",
      timeoutSecs: 5,
    }),
  );
  mock.assertExhausted();
});

test("parseGpuConfig", () => {
  expect(parseGpuConfig(undefined)).toEqual(GPUConfig.create({}));
  expect(parseGpuConfig("T4")).toEqual({
    type: 0,
    count: 1,
    gpuType: "T4",
  });
  expect(parseGpuConfig("A10G")).toEqual({
    type: 0,
    count: 1,
    gpuType: "A10G",
  });
  expect(parseGpuConfig("A100-80GB")).toEqual({
    type: 0,
    count: 1,
    gpuType: "A100-80GB",
  });
  expect(parseGpuConfig("A100-80GB:3")).toEqual({
    type: 0,
    count: 3,
    gpuType: "A100-80GB",
  });
  expect(parseGpuConfig("T4:2")).toEqual({
    type: 0,
    count: 2,
    gpuType: "T4",
  });
  expect(parseGpuConfig("a100:4")).toEqual({
    type: 0,
    count: 4,
    gpuType: "A100",
  });

  expect(() => parseGpuConfig("T4:invalid")).toThrow(
    "Invalid GPU count: invalid. Value must be a positive integer.",
  );
  expect(() => parseGpuConfig("T4:")).toThrow(
    "Invalid GPU count: . Value must be a positive integer.",
  );
  expect(() => parseGpuConfig("T4:0")).toThrow(
    "Invalid GPU count: 0. Value must be a positive integer.",
  );
  expect(() => parseGpuConfig("T4:-1")).toThrow(
    "Invalid GPU count: -1. Value must be a positive integer.",
  );
});

test("SandboxWithVolume", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  const volume = new Volume("vo-123");
  handleSandboxCreate(mock, {
    volumeMounts: [
      expect.objectContaining({ volumeId: "vo-123", mountPath: "/mnt/test" }),
    ],
  });
  const sb = await mc.sandboxes.create(app, image, {
    volumes: { "/mnt/test": volume },
  });
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
  mock.assertExhausted();
});

test("SandboxWithReadOnlyVolume", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  const volume = new Volume("vo-123").withMountOptions({ readOnly: true });
  handleSandboxCreate(mock, {
    volumeMounts: [
      expect.objectContaining({
        volumeId: "vo-123",
        mountPath: "/mnt/test",
        readOnly: true,
      }),
    ],
  });
  const sb = await mc.sandboxes.create(app, image, {
    volumes: { "/mnt/test": volume },
  });
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
  mock.assertExhausted();
});

test("SandboxWithSubPathVolume", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  const volume = new Volume("vo-123").withMountOptions({ subPath: "/scoped" });
  handleSandboxCreate(mock, {
    volumeMounts: [
      expect.objectContaining({
        volumeId: "vo-123",
        mountPath: "/mnt/sub",
        subPath: "/scoped",
      }),
    ],
  });
  const sb = await mc.sandboxes.create(app, image, {
    volumes: { "/mnt/sub": volume },
  });
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
  mock.assertExhausted();
});

test("SandboxReloadVolumes", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock, {
    volumeMounts: [
      expect.objectContaining({ volumeId: "vo-123", mountPath: "/volume" }),
    ],
  });
  const reloadVolumes = vi.fn().mockResolvedValue({});
  mockCommandRouter({ reloadVolumes });
  const sb = await mc.sandboxes.create(app, image, {
    volumes: { "/volume": new Volume("vo-123") },
  });
  await sb.reloadVolumes();
  expect(reloadVolumes).toHaveBeenCalledWith(
    { taskId: TASK_ID, containerId: "" },
    { timeoutMs: 55_000 },
  );
  mock.assertExhausted();
});

test("SandboxWithTunnels", async () => {
  const { mc, mock, app, image } = mockCreateClient();

  handleSandboxCreate(mock, {
    openPorts: {
      ports: [
        expect.objectContaining({ port: 8443, unencrypted: false }),
        expect.objectContaining({ port: 8080, unencrypted: true }),
      ],
    },
  });
  mock.handleUnary("/SandboxGetTunnelsV2", (req) => {
    expect(req).toMatchObject({ sandboxId: V2_SANDBOX_ID });
    return {
      tunnels: [
        { containerPort: 8443, host: "encrypted.modal.host", port: 443 },
        {
          containerPort: 8080,
          host: "tunnel.modal.host",
          port: 443,
          unencryptedHost: "unencrypted.modal.host",
          unencryptedPort: 12345,
        },
      ],
    };
  });
  const sb = await mc.sandboxes.create(app, image, {
    command: ["cat"],
    encryptedPorts: [8443],
    unencryptedPorts: [8080],
  });

  expect(sb.sandboxId).toMatch(/^sb-/);

  const tunnels = await sb.tunnels();
  expect(Object.keys(tunnels)).toHaveLength(2);

  // Test encrypted tunnel (port 8443)
  const encryptedTunnel = tunnels[8443];
  expect(encryptedTunnel.host).toMatch(/\.modal\.host$/);
  expect(encryptedTunnel.port).toBe(443);
  expect(encryptedTunnel.url).toMatch(/^https:\/\//);
  expect(encryptedTunnel.tlsSocket).toEqual([
    encryptedTunnel.host,
    encryptedTunnel.port,
  ]);

  // Test unencrypted tunnel (port 8080)
  const unencryptedTunnel = tunnels[8080];
  expect(unencryptedTunnel.unencryptedHost).toMatch(/\.modal\.host$/);
  expect(typeof unencryptedTunnel.unencryptedPort).toBe("number");
  expect(unencryptedTunnel.tcpSocket).toEqual([
    unencryptedTunnel.unencryptedHost,
    unencryptedTunnel.unencryptedPort,
  ]);
  mock.assertExhausted();
});

test("CreateSandboxWithSecrets", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock, {
    secretIds: ["st-123"],
    entrypointArgs: ["printenv", "c"],
  });
  mock.handleUnary("/SecretGetOrCreate", (req) => {
    expect(req).toMatchObject({
      deploymentName: "libmodal-test-secret",
      requiredKeys: ["c"],
    });
    return { secretId: "st-123" };
  });
  const secret = await mc.secrets.fromName("libmodal-test-secret", {
    requiredKeys: ["c"],
  });
  const sb = await mc.sandboxes.create(app, image, {
    command: ["printenv", "c"],
    secrets: [secret],
  });
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
  mock.assertExhausted();
});

test("CreateSandboxWithNetworkAccessParams", async () => {
  const { mc, mock, app, image } = mockCreateClient();

  handleSandboxCreate(mock, {
    networkAccess: expect.objectContaining({
      networkAccessType: NetworkAccess_NetworkAccessType.ALLOWLIST,
      allowedCidrs: ["10.0.0.0/8", "192.168.0.0/16"],
    }),
  });
  const sb = await mc.sandboxes.create(app, image, {
    command: ["echo", "hello, network access"],
    blockNetwork: false,
    outboundCidrAllowlist: ["10.0.0.0/8", "192.168.0.0/16"],
  });

  expect(sb.sandboxId).toMatch(/^sb-/);

  mock.handleUnary("/SandboxCreateV2", (req) => {
    expect(req).toMatchObject({
      definition: { networkAccess: { allowedCidrs: ["not-an-ip/8"] } },
    });
    throw new ClientError(
      "/SandboxCreateV2",
      Status.INVALID_ARGUMENT,
      "Invalid CIDR (outbound IPv4): not-an-ip/8",
    );
  });
  await expect(
    mc.sandboxes.create(app, image, {
      blockNetwork: false,
      outboundCidrAllowlist: ["not-an-ip/8"],
    }),
  ).rejects.toThrow("Invalid CIDR (outbound IPv4): not-an-ip/8");

  await expect(
    mc.sandboxes.create(app, image, {
      blockNetwork: true,
      outboundCidrAllowlist: ["10.0.0.0/8"],
    }),
  ).rejects.toThrow(
    "outboundCidrAllowlist cannot be used when blockNetwork is enabled",
  );
  mock.assertExhausted();
});

test("buildSandboxCreateRequestProto rejects a null cloud bucket mount entry", async () => {
  const build = buildSandboxCreateRequestProto("app-123", "img-456", {
    cloudBucketMounts: { "/mnt/s3": null as unknown as CloudBucketMount },
  });
  await expect(build).rejects.toThrow(InvalidError);
  await expect(build).rejects.toThrow('"/mnt/s3"');
});

test("buildSandboxCreateRequestProto rejects an invalid name", async () => {
  const build = buildSandboxCreateRequestProto("app-123", "img-456", {
    name: "a".repeat(65),
  });
  await expect(build).rejects.toThrow(InvalidError);
});

test("buildSandboxCreateRequestProto sends ranked GPUs for a gpu list", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    gpu: ["H100:2", "A100-80GB:2"],
  });
  expect(req.definition?.resources?.gpuConfig).toMatchObject({
    gpuType: "H100",
    count: 2,
  });
  expect(req.definition?.rankedGpus).toMatchObject([
    { gpuType: "H100", count: 2 },
    { gpuType: "A100-80GB", count: 2 },
  ]);
});

test.each([
  ["T4", []],
  [["T4"], [{ gpuType: "T4", count: 1 }]],
])(
  "buildSandboxCreateRequestProto sends ranked GPUs only for a gpu list (%j)",
  async (gpu, ranked) => {
    const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
      gpu,
    });
    expect(req.definition?.resources?.gpuConfig).toMatchObject({
      gpuType: "T4",
      count: 1,
    });
    expect(req.definition?.rankedGpus).toMatchObject(ranked);
  },
);

test("buildSandboxCreateRequestProto rejects an empty gpu list", async () => {
  const build = buildSandboxCreateRequestProto("app-123", "img-456", {
    gpu: [],
  });
  await expect(build).rejects.toThrow("at least one GPU type");
});

test("buildSandboxCreateRequestProto rejects an invalid entry in a gpu list", async () => {
  const build = buildSandboxCreateRequestProto("app-123", "img-456", {
    gpu: ["T4", "A10G:x"],
  });
  await expect(build).rejects.toThrow("Invalid GPU count: x");
});

test("CreateSandboxWithInboundCidrAllowlist", async () => {
  const { mc, mock, app, image } = mockCreateClient();

  // Verify proto is correctly populated.
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    inboundCidrAllowlist: ["10.0.0.0/8", "192.168.0.0/16"],
  });
  expect(req.definition?.inboundCidrAllowlist).toEqual([
    "10.0.0.0/8",
    "192.168.0.0/16",
  ]);

  // Default: empty list (all IPs allowed).
  const req2 = await buildSandboxCreateRequestProto("app-123", "img-456", {});
  expect(req2.definition?.inboundCidrAllowlist).toEqual([]);

  // Cannot be combined with blockNetwork.
  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      blockNetwork: true,
      inboundCidrAllowlist: ["10.0.0.0/8"],
    }),
  ).rejects.toThrow(
    "inboundCidrAllowlist cannot be used when blockNetwork is enabled",
  );

  handleSandboxCreate(mock, { inboundCidrAllowlist: ["10.0.0.0/8"] });
  const sb = await mc.sandboxes.create(app, image, {
    command: ["echo", "hello, inbound cidrs"],
    inboundCidrAllowlist: ["10.0.0.0/8"],
  });
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
  mock.assertExhausted();
});

test("CreateSandboxWithDomainAllowlist", async () => {
  const { mc, mock, app, image } = mockCreateClient();

  // Domain-only allowlist: ALLOWLIST with allowedDomains populated.
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    outboundDomainAllowlist: ["example.com", "*.github.com"],
  });
  expect(req.definition?.networkAccess?.networkAccessType).toBe(
    NetworkAccess_NetworkAccessType.ALLOWLIST,
  );
  expect(req.definition?.networkAccess?.allowedDomains).toEqual([
    "example.com",
    "*.github.com",
  ]);
  expect(req.definition?.networkAccess?.allowedCidrs).toEqual([]);

  // Domain + CIDR combined: both lists are populated.
  const req2 = await buildSandboxCreateRequestProto("app-123", "img-456", {
    outboundDomainAllowlist: ["api.example.com"],
    outboundCidrAllowlist: ["10.0.0.0/8"],
  });
  expect(req2.definition?.networkAccess?.networkAccessType).toBe(
    NetworkAccess_NetworkAccessType.ALLOWLIST,
  );
  expect(req2.definition?.networkAccess?.allowedDomains).toEqual([
    "api.example.com",
  ]);
  expect(req2.definition?.networkAccess?.allowedCidrs).toEqual(["10.0.0.0/8"]);

  // Cannot be combined with blockNetwork.
  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      blockNetwork: true,
      outboundDomainAllowlist: ["example.com"],
    }),
  ).rejects.toThrow(
    "outboundDomainAllowlist cannot be used when blockNetwork is enabled",
  );

  mock.handleUnary("/SandboxCreateV2", (req) => {
    expect(req).toMatchObject({
      definition: {
        networkAccess: { allowedDomains: ["not a valid domain!"] },
      },
    });
    throw new ClientError(
      "/SandboxCreateV2",
      Status.INVALID_ARGUMENT,
      "invalid domain",
    );
  });
  await expect(
    mc.sandboxes.create(app, image, {
      outboundDomainAllowlist: ["not a valid domain!"],
    }),
  ).rejects.toThrow(/invalid domain/i);

  handleSandboxCreate(mock, {
    networkAccess: expect.objectContaining({
      allowedDomains: ["example.com", "*.github.com"],
    }),
  });
  const sb = await mc.sandboxes.create(app, image, {
    command: ["echo", "hello, domain allowlist"],
    outboundDomainAllowlist: ["example.com", "*.github.com"],
  });
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
  mock.assertExhausted();
});

test("buildSandboxCreateRequestProto rejects removed cidrAllowlist", async () => {
  // The deprecated `cidrAllowlist` must throw rather than be silently
  // ignored, which would downgrade ALLOWLIST to OPEN network access.
  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      cidrAllowlist: ["10.0.0.0/8"],
    } as any),
  ).rejects.toThrow(
    "Parameter 'cidrAllowlist' has been renamed to 'outboundCidrAllowlist'.",
  );
});

test("create on Sandboxes V1 requests the v2 OIDC subject", async () => {
  vi.stubEnv("MODAL_SANDBOX_V2", "0");
  onTestFinished(() => {
    vi.unstubAllEnvs();
  });
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  let request: any;
  mock.handleUnary("/SandboxCreate", (req: any) => {
    request = req;
    return SandboxCreateResponse.create({ sandboxId: V1_SANDBOX_ID });
  });
  mock.handleUnary("/SandboxGetTaskId", () =>
    SandboxGetTaskIdResponse.create({ taskId: "ta-scheduled" }),
  );

  // Leave includeOidcIdentityToken unset because a CloudBucketMount also gets an identity token.
  await mc.sandboxes.create(new App("ap-1234"), new Image(mc, "im-123", ""));

  expect(request.definition.oidcSubjectVersion).toBe(
    OidcSubjectVersion.OIDC_SUBJECT_VERSION_V2,
  );
  mock.assertExhausted();
});

test("create on Sandboxes V2 requests the v2 OIDC subject", async () => {
  vi.stubEnv("MODAL_SANDBOX_V2", "1");
  onTestFinished(() => {
    vi.unstubAllEnvs();
  });
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  let request: any;
  mock.handleUnary("/SandboxCreateV2", (req: any) => {
    request = req;
    return SandboxCreateV2Response.create({
      sandboxId: V2_SANDBOX_ID,
      taskId: "ta-123",
    });
  });

  // Leave includeOidcIdentityToken unset because a CloudBucketMount also gets an identity token.
  await mc.sandboxes.create(new App("ap-1234"), new Image(mc, "im-123", ""));

  expect(request.definition.oidcSubjectVersion).toBe(
    OidcSubjectVersion.OIDC_SUBJECT_VERSION_V2,
  );
  mock.assertExhausted();
});

test("buildSandboxCreateRequestProto sets i6pn", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    i6pn: true,
  });
  expect(req.definition?.i6pnEnabled).toBe(true);

  const req2 = await buildSandboxCreateRequestProto("app-123", "img-456", {});
  expect(req2.definition?.i6pnEnabled).toBe(false);

  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      blockNetwork: true,
      i6pn: true,
    }),
  ).rejects.toThrow("blockNetwork disables all networking, including i6pn");
});

test("buildSandboxCreateRequestProto sets runtime", async () => {
  const cases = [
    [undefined, ""],
    ["gvisor", "gvisor"],
    ["vm", "vm"],
  ] as const;
  for (const [runtime, expected] of cases) {
    const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
      runtime,
    });
    expect(req.definition?.runtime ?? "").toBe(expected);

    const v2Req = await buildSandboxCreateV2RequestProto("app-123", "img-456", {
      runtime,
    });
    expect(v2Req.definition?.runtime ?? "").toBe(expected);
  }

  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      // @ts-expect-error testing an invalid runtime
      runtime: "runc",
    }),
  ).rejects.toThrow('runtime must be "gvisor" or "vm", got "runc"');
});

test("buildOutboundNetworkAccess sidecar rules", () => {
  // No allowlist (the sidecar default) maps to open access, independent of the
  // main container. Sidecars never pass blockNetwork=true.
  const open = buildOutboundNetworkAccess(false, undefined, undefined);
  expect(open.networkAccessType).toBe(NetworkAccess_NetworkAccessType.OPEN);

  // CIDR allowlist.
  const cidr = buildOutboundNetworkAccess(false, ["10.0.0.0/8"], undefined);
  expect(cidr.networkAccessType).toBe(
    NetworkAccess_NetworkAccessType.ALLOWLIST,
  );
  expect(cidr.allowedCidrs).toEqual(["10.0.0.0/8"]);
  expect(cidr.allowedDomains).toEqual([]);

  // Domain allowlist.
  const domain = buildOutboundNetworkAccess(false, undefined, [
    "*.example.com",
  ]);
  expect(domain.networkAccessType).toBe(
    NetworkAccess_NetworkAccessType.ALLOWLIST,
  );
  expect(domain.allowedDomains).toEqual(["*.example.com"]);
  expect(domain.allowedCidrs).toEqual([]);

  // An empty allowlist blocks external egress while keeping main-container
  // connectivity; it must remain ALLOWLIST, not BLOCKED.
  const empty = buildOutboundNetworkAccess(false, [], undefined);
  expect(empty.networkAccessType).toBe(
    NetworkAccess_NetworkAccessType.ALLOWLIST,
  );
  expect(empty.allowedCidrs).toEqual([]);
  expect(empty.allowedDomains).toEqual([]);
});

test("SandboxPollAndReturnCode", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock, { entrypointArgs: ["cat"] });
  mock.handleUnary("/SandboxWaitV2", (req) => {
    expect(req).toEqual({ sandboxId: V2_SANDBOX_ID, timeout: 0 });
    return SandboxWaitResponse.create({});
  });
  handleSandboxWait(mock, GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS);
  const sandboxStdinWriteV2 = vi.fn().mockResolvedValue({});
  mockCommandRouter({ sandboxStdinWriteV2 });
  const sb = await mc.sandboxes.create(app, image, { command: ["cat"] });
  expect(await sb.poll()).toBeNull();
  await sb.stdin.writeText("hello, Sandbox");
  await sb.stdin.close();
  expect(await sb.wait()).toBe(0);
  expect(await sb.poll()).toBe(0);
  expect(sandboxStdinWriteV2).toHaveBeenLastCalledWith(
    TASK_ID,
    14,
    new Uint8Array(0),
    true,
  );
  mock.assertExhausted();
});

test("SandboxPollAfterFailure", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock, { entrypointArgs: ["sh", "-c", "exit 42"] });
  handleSandboxWait(
    mock,
    GenericResult_GenericStatus.GENERIC_STATUS_FAILURE,
    42,
  );
  const sb = await mc.sandboxes.create(app, image, {
    command: ["sh", "-c", "exit 42"],
  });
  expect(await sb.wait()).toBe(42);
  expect(await sb.poll()).toBe(42);
  mock.assertExhausted();
});

test("SandboxExecSecret", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const execStart = mockExecRouter({});
  const sb = await mc.sandboxes.create(app, image);
  const secret = new Secret("st-123");
  const secret2 = await mc.secrets.fromObject({ d: "3" });
  await sb.exec(["printenv", "c", "d"], {
    stdout: "pipe",
    secrets: [secret, secret2],
  });
  expect(execStart).toHaveBeenCalledWith(
    expect.objectContaining({
      taskId: TASK_ID,
      commandArgs: ["printenv", "c", "d"],
      secretSources: [
        expect.objectContaining({ secretId: "st-123" }),
        expect.objectContaining({ env: { contents: { d: "3" } } }),
      ],
    }),
  );
  mock.assertExhausted();
});

test("SandboxModalIdentityTokenUnsetByDefault", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock, { includeOidcIdentityToken: false });
  const sb = await mc.sandboxes.create(app, image);
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
  mock.assertExhausted();
});

test("SandboxIncludeOidcIdentityTokenSetsModalIdentityTokenEnv", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock, { includeOidcIdentityToken: true });
  const sb = await mc.sandboxes.create(app, image, {
    includeOidcIdentityToken: true,
  });
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
  mock.assertExhausted();
});

test("SandboxFromId", async () => {
  const { mc, mock, app, image } = mockCreateClient();

  handleSandboxCreate(mock);
  const sb = await mc.sandboxes.create(app, image);

  const sbFromId = await mc.sandboxes.fromId(sb.sandboxId);
  expect(sbFromId.sandboxId).toBe(sb.sandboxId);
  mock.assertExhausted();
});

test("SandboxWithWorkdir", async () => {
  const { mc, mock, app, image } = mockCreateClient();

  handleSandboxCreate(mock, { workdir: "/tmp" });
  const sb = await mc.sandboxes.create(app, image, {
    command: ["pwd"],
    workdir: "/tmp",
  });

  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
  mock.assertExhausted();
});

test("SandboxWithWorkdirValidation", async () => {
  const { mc, mock, app, image } = mockCreateClient();

  await expect(
    mc.sandboxes.create(app, image, {
      workdir: "relative/path",
    }),
  ).rejects.toThrow("workdir must be an absolute path, got: relative/path");
  mock.assertExhausted();
});

async function listSandboxIds(
  mc: ModalClient,
  params: SandboxListParams,
): Promise<string[]> {
  const ids: string[] = [];
  for await (const s of mc.sandboxes.list(params)) {
    ids.push(s.sandboxId);
  }
  return ids;
}

function handleSandboxListPage(
  mock: SandboxMock,
  sandboxIds: string[],
  tags: Record<string, string> = {},
) {
  mock.handleUnary("/SandboxListPage", (req) => {
    expect(req).toMatchObject({
      appId: APP_ID,
      tags: Object.entries(tags).map(([tagName, tagValue]) => ({
        tagName,
        tagValue,
      })),
    });
    return SandboxListPageResponse.create({
      sandboxes: sandboxIds.map((id) => ({ sandbox: { id } })),
    });
  });
}

test("SandboxSetTagsAndList", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const sb = await mc.sandboxes.create(app, image);
  const tags = { "test-key": "value" };
  handleSandboxListPage(mock, [], tags);
  handleSandboxListPage(mock, [V2_SANDBOX_ID], tags);
  mock.handleUnary("/SandboxTagsSetV2", (req) => {
    expect(req).toMatchObject({
      sandboxId: V2_SANDBOX_ID,
      tags: [{ tagName: "test-key", tagValue: "value" }],
    });
    return {};
  });

  expect(await listSandboxIds(mc, { appId: app.appId, tags })).toEqual([]);
  await sb.setTags(tags);
  expect(await listSandboxIds(mc, { appId: app.appId, tags })).toEqual([
    sb.sandboxId,
  ]);
  mock.assertExhausted();
});

test("SandboxSetMultipleTagsAndList", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const sb = await mc.sandboxes.create(app, image);
  const tags = { "key-a": "A", "key-b": "B", "key-c": "C" };
  const wireTags = [
    { tagName: "key-a", tagValue: "A" },
    { tagName: "key-b", tagValue: "B" },
    { tagName: "key-c", tagValue: "C" },
  ];
  mock.handleUnary("/SandboxTagsGetV2", () => ({ tags: [] }));
  mock.handleUnary("/SandboxTagsSetV2", (req) => {
    expect(req).toMatchObject({ sandboxId: V2_SANDBOX_ID, tags: wireTags });
    return {};
  });
  mock.handleUnary("/SandboxTagsGetV2", (req) => {
    expect(req).toEqual({ sandboxId: V2_SANDBOX_ID });
    return { tags: wireTags };
  });

  expect(await sb.getTags()).toEqual({});
  await sb.setTags(tags);
  expect(await sb.getTags()).toEqual(tags);

  const filters: Record<string, string>[] = [
    { "key-a": "A" },
    { "key-a": "A", "key-b": "B" },
  ];
  for (const filter of filters) {
    handleSandboxListPage(mock, [V2_SANDBOX_ID], filter);
    expect(
      await listSandboxIds(mc, { appId: app.appId, tags: filter }),
    ).toEqual([sb.sandboxId]);
  }
  const missing = { "key-a": "A", "key-b": "B", "key-d": "not-set" };
  handleSandboxListPage(mock, [], missing);
  expect(await listSandboxIds(mc, { appId: app.appId, tags: missing })).toEqual(
    [],
  );
  mock.assertExhausted();
});

test("SandboxListByAppId", async () => {
  const { mc, mock, app } = mockCreateClient();
  handleSandboxListPage(mock, [V2_SANDBOX_ID]);
  expect(await listSandboxIds(mc, { appId: app.appId })).toEqual([
    V2_SANDBOX_ID,
  ]);
  mock.assertExhausted();
});

test("NamedSandbox", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  const sandboxName = "test-sandbox";
  const params = { name: sandboxName, command: ["sleep", "60"] };
  handleSandboxCreate(mock, {
    name: sandboxName,
    entrypointArgs: params.command,
  });
  const sb = await mc.sandboxes.create(app, image, params);

  for (let i = 0; i < 2; i++) {
    mock.handleUnary("/SandboxGetByName", (req) => {
      expect(req).toMatchObject({
        appName: "libmodal-test",
        name: sandboxName,
      });
      return { sandbox: { sandbox: { id: V2_SANDBOX_ID } } };
    });
    const found = await mc.sandboxes.fromName("libmodal-test", sandboxName);
    expect(found.sandboxId).toBe(sb.sandboxId);
  }

  mock.handleUnary("/SandboxCreateV2", (req) => {
    expect(req).toMatchObject({ definition: { name: sandboxName } });
    throw new ClientError(
      "/SandboxCreateV2",
      Status.ALREADY_EXISTS,
      "already exists",
    );
  });
  await expect(mc.sandboxes.create(app, image, params)).rejects.toThrow(
    AlreadyExistsError,
  );
  mock.assertExhausted();
});

test("NamedSandboxNotFound", async () => {
  const { mc, mock } = mockCreateClient(false);
  mock.handleUnary("/SandboxGetFromName", (req) => {
    expect(req).toMatchObject({
      appName: "libmodal-test",
      sandboxName: "non-existent-sandbox",
    });
    throw new ClientError("/SandboxGetFromName", Status.NOT_FOUND, "not found");
  });
  await expect(
    mc.sandboxes.fromName("libmodal-test", "non-existent-sandbox"),
  ).rejects.toThrow(NotFoundError);
  mock.assertExhausted();
});

test("buildSandboxCreateRequestProto without PTY", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456");

  const definition = req.definition!;
  expect(definition.ptyInfo).toBeUndefined();
});

test("buildSandboxCreateRequestProto with PTY", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    pty: true,
  });

  const definition = req.definition!;
  const ptyInfo = definition.ptyInfo!;
  expect(ptyInfo.enabled).toBe(true);
  expect(ptyInfo.winszRows).toBe(24);
  expect(ptyInfo.winszCols).toBe(80);
  expect(ptyInfo.envTerm).toBe("xterm-256color");
  expect(ptyInfo.envColorterm).toBe("truecolor");
  expect(ptyInfo.ptyType).toBe(PTYInfo_PTYType.PTY_TYPE_SHELL);
});

test("Probe.withTcp invalid values", () => {
  expect(() => Probe.withTcp("8080" as any)).toThrow("expects an integer");
  expect(() => Probe.withTcp(0)).toThrow("expects `port` in [1, 65535]");
  expect(() => Probe.withTcp(65536)).toThrow("expects `port` in [1, 65535]");
  expect(() => Probe.withTcp(8080, { intervalMs: "100" as any })).toThrow(
    "expects an integer `intervalMs`",
  );
  expect(() => Probe.withTcp(8080, { intervalMs: 0 })).toThrow(
    "expects `intervalMs` > 0",
  );
});

test("Probe.withExec invalid values", () => {
  expect(() => Probe.withExec([])).toThrow("requires at least one argument");
  expect(() => Probe.withExec(["echo", 1 as any])).toThrow(
    "expects all arguments to be strings",
  );
  expect(() => Probe.withExec(["echo"], { intervalMs: "100" as any })).toThrow(
    "expects an integer `intervalMs`",
  );
  expect(() => Probe.withExec(["echo"], { intervalMs: 0 })).toThrow(
    "expects `intervalMs` > 0",
  );
});

test("buildSandboxCreateRequestProto with TCP readiness probe", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    readinessProbe: Probe.withTcp(8080, { intervalMs: 250 }),
  });
  expect(req.definition?.readinessProbe?.tcpPort).toBe(8080);
  expect(req.definition?.readinessProbe?.intervalMs).toBe(250);
});

test("buildSandboxCreateRequestProto with exec readiness probe", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    readinessProbe: Probe.withExec(["sh", "-c", "echo ok"], {
      intervalMs: 300,
    }),
  });
  expect(req.definition?.readinessProbe?.execCommand?.argv).toEqual([
    "sh",
    "-c",
    "echo ok",
  ]);
  expect(req.definition?.readinessProbe?.intervalMs).toBe(300);
});

test("buildSandboxCreateRequestProto with CPU and CPULimit", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    cpu: 2.0,
    cpuLimit: 4.5,
  });

  const resources = req.definition!.resources!;
  expect(resources.milliCpu).toBe(2000);
  expect(resources.milliCpuMax).toBe(4500);
});

test("buildSandboxCreateRequestProto CPULimit lower than CPU", async () => {
  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      cpu: 4.0,
      cpuLimit: 2.0,
    }),
  ).rejects.toThrow("cpu (4) cannot be higher than cpuLimit (2)");
});

test("buildSandboxCreateRequestProto CPULimit without CPU", async () => {
  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      cpuLimit: 4.0,
    }),
  ).rejects.toThrow("must also specify cpu when cpuLimit is specified");
});

test("buildSandboxCreateRequestProto with Memory and MemoryLimit", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    memoryMiB: 1024,
    memoryLimitMiB: 2048,
  });

  const resources = req.definition!.resources!;
  expect(resources.memoryMb).toBe(1024);
  expect(resources.memoryMbMax).toBe(2048);
});

test("buildSandboxCreateRequestProto MemoryLimit lower than Memory", async () => {
  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      memoryMiB: 2048,
      memoryLimitMiB: 1024,
    }),
  ).rejects.toThrow(
    "the memoryMiB request (2048) cannot be higher than memoryLimitMiB (1024)",
  );
});

test("buildSandboxCreateRequestProto MemoryLimit without Memory", async () => {
  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      memoryLimitMiB: 2048,
    }),
  ).rejects.toThrow(
    "must also specify memoryMiB when memoryLimitMiB is specified",
  );
});

test("buildSandboxCreateRequestProto negative CPU", async () => {
  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      cpu: -1.0,
    }),
  ).rejects.toThrow("must be a positive number");
});

test("buildSandboxCreateRequestProto negative Memory", async () => {
  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      memoryMiB: -100,
    }),
  ).rejects.toThrow("must be a positive number");
});

test("buildSandboxCreateRequestProto includeOidcIdentityToken", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    includeOidcIdentityToken: true,
  });
  expect(req.definition!.includeOidcIdentityToken).toBe(true);
});

test("buildSandboxCreateRequestProto with tags", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    tags: { env: "prod", team: "infra" },
  });
  const got: Record<string, string> = {};
  for (const tag of req.tags) {
    got[tag.tagName] = tag.tagValue;
  }
  expect(got).toEqual({ env: "prod", team: "infra" });
});

test("ConnectToken", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  mock.handleUnary("/SandboxCreateConnectTokenV2", (req) => {
    expect(req).toMatchObject({
      sandboxId: V2_SANDBOX_ID,
      userMetadata: "abc",
    });
    return { token: "token", url: "https://sandbox.modal.host/connect" };
  });
  const sb = await mc.sandboxes.create(app, image);
  const creds = await sb.createConnectToken({ userMetadata: "abc" });
  expect(creds.token).toBe("token");
  expect(creds.url).toBe("https://sandbox.modal.host/connect");
  mock.assertExhausted();
});

test("createConnectToken sends port", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxCreateConnectToken", (req: any) => {
    expect(req.sandboxId).toBe(V1_SANDBOX_ID);
    expect(req.port).toBe(9000);
    return { token: "token-9000" };
  });

  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  const creds = await sb.createConnectToken({ port: 9000 });
  expect(creds.token).toBe("token-9000");

  mock.assertExhausted();
});

test("createConnectToken defaults to port 8080", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxCreateConnectToken", (req: any) => {
    expect(req.port).toBe(8080);
    return { token: "token" };
  });

  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  const creds = await sb.createConnectToken();
  expect(creds.token).toBe("token");

  mock.assertExhausted();
});

test.each([0, -1, 65536, 8080.5, NaN])(
  "createConnectToken rejects invalid port %s",
  async (port) => {
    const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

    const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
    await expect(sb.createConnectToken({ port })).rejects.toThrow(
      "expects `port` in [1, 65535]",
    );

    mock.assertExhausted();
  },
);

test("createConnectToken routes V2 sandboxes to the V2 RPC", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxCreateConnectTokenV2", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    expect(req.userMetadata).toBe("abc");
    expect(req.port).toBe(9000);
    return {
      url: "https://sandbox.modal.host/connect/v2",
      token: "v2token-9000",
    };
  });

  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, {
      taskId: "ta-v2-123",
    }),
  );
  const creds = await sb.createConnectToken({
    userMetadata: "abc",
    port: 9000,
  });
  expect(creds.url).toBe("https://sandbox.modal.host/connect/v2");
  expect(creds.token).toBe("v2token-9000");

  mock.assertExhausted();
});

test("buildSandboxCreateRequestProto_defaults", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456");
  const def = req.definition!;

  expect(def.timeoutSecs).toBe(300);
  expect(def.entrypointArgs).toEqual([]);
  expect(def.networkAccess?.networkAccessType).toBe(
    NetworkAccess_NetworkAccessType.OPEN,
  );
  expect(def.networkAccess?.allowedCidrs).toEqual([]);
  expect(def.verbose).toBe(false);
  expect(def.cloudProviderStr).toBe("");
  expect(def.resources?.milliCpu).toBe(0);
  expect(def.resources?.memoryMb).toBe(0);
  expect(def.ptyInfo).toBeUndefined();
  expect(def.idleTimeoutSecs).toBeUndefined();
  expect(def.workdir).toBeUndefined();
  expect(def.schedulerPlacement).toBeUndefined();
  expect(def.proxyId).toBeUndefined();
  expect(def.volumeMounts).toEqual([]);
  expect(def.cloudBucketMounts).toEqual([]);
  expect(def.secretIds).toEqual([]);
  expect(def.openPorts?.ports).toEqual([]);
  expect(def.name).toBeUndefined();
  expect(def.includeOidcIdentityToken).toBe(false);
  expect(req.tags).toEqual([]);
});

test("sandboxInvalidTimeouts", async () => {
  const { mc, mock, app, image } = mockCreateClient();

  await expect(
    mc.sandboxes.create(app, image, { timeoutMs: 0 }),
  ).rejects.toThrow(/timeoutMs must be positive/);

  await expect(
    mc.sandboxes.create(app, image, { timeoutMs: -1000 }),
  ).rejects.toThrow(/timeoutMs must be positive/);

  await expect(
    mc.sandboxes.create(app, image, { timeoutMs: 1500 }),
  ).rejects.toThrow(/timeoutMs must be a multiple of 1000ms/);

  await expect(
    mc.sandboxes.create(app, image, { idleTimeoutMs: 0 }),
  ).rejects.toThrow(/idleTimeoutMs must be positive/);

  await expect(
    mc.sandboxes.create(app, image, { idleTimeoutMs: -2000 }),
  ).rejects.toThrow(/idleTimeoutMs must be positive/);

  await expect(
    mc.sandboxes.create(app, image, { idleTimeoutMs: 2500 }),
  ).rejects.toThrow(/idleTimeoutMs must be a multiple of 1000ms/);

  handleSandboxCreate(mock);
  const sandbox = await mc.sandboxes.create(app, image);

  await expect(
    sandbox.exec(["echo", "test"], { timeoutMs: 0 }),
  ).rejects.toThrow(/timeoutMs must be positive/);

  await expect(
    sandbox.exec(["echo", "test"], { timeoutMs: -5000 }),
  ).rejects.toThrow(/timeoutMs must be positive/);

  await expect(
    sandbox.exec(["echo", "test"], { timeoutMs: 1500 }),
  ).rejects.toThrow(/timeoutMs must be a multiple of 1000ms/);
  mock.assertExhausted();
});

test("testSandboxExperimentalDocker", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock, {
    experimentalOptionsV2: { enable_docker: "true" },
  });
  handleSandboxCreate(mock, { experimentalOptionsV2: {} });
  await mc.sandboxes.create(app, image, {
    experimentalOptions: { enable_docker: true },
  });
  await mc.sandboxes.create(app, image);
  mock.assertExhausted();
});

test("testSandboxExperimentalDockerNotBool", async () => {
  const { mc, mock, app, image } = mockCreateClient();

  await expect(
    mc.sandboxes.create(app, image, {
      experimentalOptions: { enable_docker: 42 },
    }),
  ).rejects.toThrow("must be a boolean or string");
  mock.assertExhausted();
});

test("testSandboxExperimentalDockerMock", async () => {
  const origImageBuilderVersion = process.env["MODAL_IMAGE_BUILDER_VERSION"];
  delete process.env["MODAL_IMAGE_BUILDER_VERSION"];
  onTestFinished(() => {
    if (origImageBuilderVersion !== undefined) {
      process.env["MODAL_IMAGE_BUILDER_VERSION"] = origImageBuilderVersion;
    } else {
      delete process.env["MODAL_IMAGE_BUILDER_VERSION"];
    }
  });
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  const options = { enable_docker: true };
  mock.handleUnary("/SandboxCreateV2", (req: any) => {
    expect(req.definition?.experimentalOptionsV2).toMatchObject({
      enable_docker: "true",
    });
    return {
      sandboxId: "sb-1234",
      taskId: "ta-1234",
      tunnels: [],
      metadata: { result: undefined, appId: "app-123" },
    };
  });

  mock.handleUnary("/AppGetOrCreate", (_: any): AppGetOrCreateResponse => {
    return AppGetOrCreateResponse.create({ appId: "ap-1234" });
  });

  const app = await mc.apps.fromName("libmodal-test", {
    createIfMissing: true,
  });

  mock.handleUnary("ImageGetOrCreate", (_: any): ImageGetOrCreateResponse => {
    return {
      imageId: "im-123",
      result: {
        status: GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS,
        exception: "",
        exitcode: 0,
        traceback: "",
        serializedTb: new Uint8Array(0),
        tbLineCache: new Uint8Array(0),
        propagationReason: "",
      },
      metadata: undefined,
    };
  });

  mock.handleUnary("/EnvironmentGetOrCreate", () => {
    return {
      environmentId: "en-main-123",
      metadata: {
        name: "main",
        settings: {
          imageBuilderVersion: "2025.06",
          webhookSuffix: "modal.run",
        },
      },
    };
  });

  const image = mc.images.fromRegistry("alpine:3.21");

  const sb = await mc.sandboxes.create(app, image, {
    experimentalOptions: options,
  });
  expect(sb.sandboxId).toEqual("sb-1234");

  mock.assertExhausted();
});

test("create deduces V2 from the returned Sandbox ID shape", async () => {
  vi.stubEnv("MODAL_SANDBOX_V2", "0");
  onTestFinished(() => {
    vi.unstubAllEnvs();
  });
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/AppGetOrCreate", (): AppGetOrCreateResponse => {
    return AppGetOrCreateResponse.create({ appId: "ap-1234" });
  });
  mock.handleUnary("/EnvironmentGetOrCreate", () => {
    return {
      environmentId: "en-main-123",
      metadata: {
        name: "main",
        settings: {
          imageBuilderVersion: "2025.06",
          webhookSuffix: "modal.run",
        },
      },
    };
  });
  mock.handleUnary("/ImageGetOrCreate", (): ImageGetOrCreateResponse => {
    return {
      imageId: "im-123",
      result: {
        status: GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS,
        exception: "",
        exitcode: 0,
        traceback: "",
        serializedTb: new Uint8Array(0),
        tbLineCache: new Uint8Array(0),
        propagationReason: "",
      },
      metadata: undefined,
    };
  });
  mock.handleUnary("/SandboxCreate", (): SandboxCreateResponse => {
    return {
      sandboxId: V2_SANDBOX_ID,
      metadata: { result: undefined, appId: "ap-1234" },
    };
  });
  mock.handleUnary("/SandboxGetTaskIdV2", () => ({ taskId: "ta-123" }));
  mock.handleUnary("/SandboxTerminateV2", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    return {};
  });

  const app = await mc.apps.fromName("libmodal-test", {
    createIfMissing: true,
  });
  const image = mc.images.fromRegistry("alpine:3.21");
  const sb = await mc.sandboxes.create(app, image);
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
  await sb.terminate();

  mock.assertExhausted();
});

test("fromName deduces V2 from the returned Sandbox ID shape", async () => {
  vi.stubEnv("MODAL_SANDBOX_V2", "0");
  onTestFinished(() => {
    vi.unstubAllEnvs();
  });
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetFromName", (req: any) => {
    expect(req.sandboxName).toBe("my-sandbox");
    return { sandboxId: V2_SANDBOX_ID };
  });
  mock.handleUnary("/SandboxTerminateV2", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    return {};
  });

  const sb = await mc.sandboxes.fromName("libmodal-test", "my-sandbox");
  await sb.terminate();

  mock.assertExhausted();
});

test("fromName routes includeTerminated to V2 without V1 fallback", async () => {
  vi.stubEnv("MODAL_SANDBOX_V2", "0");
  onTestFinished(() => {
    vi.unstubAllEnvs();
  });
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetFromName", (req: any) => {
    expect(req.includeTerminated).toBeFalsy();
    return { sandboxId: V1_SANDBOX_ID };
  });
  mock.handleUnary("/SandboxGetByName", (req: any) => {
    expect(req.includeTerminated).toBe(true);
    return { sandbox: { sandbox: { id: V2_SANDBOX_ID } } };
  });
  mock.handleUnary("/SandboxGetByName", () => {
    throw new ClientError("/SandboxGetByName", Status.NOT_FOUND, "not found");
  });

  await mc.sandboxes.fromName("libmodal-test", "my-sandbox");
  const sb = await mc.sandboxes.fromName("libmodal-test", "my-sandbox", {
    includeTerminated: true,
  });
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
  await expect(
    mc.sandboxes.fromName("libmodal-test", "gone", { includeTerminated: true }),
  ).rejects.toThrow(NotFoundError);

  mock.assertExhausted();
});

test("fromName forwards includeTerminated to SandboxGetByName", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetByName", (req: any) => {
    expect(req.includeTerminated).toBe(true);
    return { sandbox: { sandbox: { id: V2_SANDBOX_ID } } };
  });

  await mc.sandboxes.fromName("libmodal-test", "my-sandbox", {
    includeTerminated: true,
  });

  mock.assertExhausted();
});

test("V2 List routes mirrored V1 sandboxes to the V1 backend", async () => {
  // V1 Sandboxes are mirrored into the V2 store during the V1->V2 migration,
  // so an App's list can return V1 Sandboxes.
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  mc.profile.sandboxV2 = true;

  mock.handleUnary("/SandboxListPage", () => {
    return {
      sandboxes: [{ sandbox: { id: V1_SANDBOX_ID } }],
      nextPageToken: "",
    };
  });
  mock.handleUnary("/SandboxTerminate", (req: any) => {
    expect(req.sandboxId).toBe(V1_SANDBOX_ID);
    return {};
  });

  const sandboxes = [];
  for await (const sb of mc.sandboxes.list({ appId: "ap-123" })) {
    sandboxes.push(sb);
  }
  expect(sandboxes).toHaveLength(1);
  await sandboxes[0].terminate();

  mock.assertExhausted();
});

test("V2 FromName routes a mirrored V1 sandbox to the V1 backend", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  mc.profile.sandboxV2 = true;

  mock.handleUnary("/SandboxGetByName", () => {
    return { sandbox: { sandbox: { id: V1_SANDBOX_ID } } };
  });
  mock.handleUnary("/SandboxTerminate", (req: any) => {
    expect(req.sandboxId).toBe(V1_SANDBOX_ID);
    return {};
  });

  const sb = await mc.sandboxes.fromName("libmodal-test", "mirrored-v1");
  await sb.terminate();

  mock.assertExhausted();
});

test("list deduces V2 from returned Sandbox ID shapes", async () => {
  vi.stubEnv("MODAL_SANDBOX_V2", "0");
  onTestFinished(() => {
    vi.unstubAllEnvs();
  });
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxList", () => {
    return { sandboxes: [{ id: V2_SANDBOX_ID, createdAt: 1 }] };
  });
  mock.handleUnary("/SandboxList", () => {
    return { sandboxes: [] };
  });
  mock.handleUnary("/SandboxTerminateV2", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    return {};
  });

  const sandboxes = [];
  for await (const sb of mc.sandboxes.list()) {
    sandboxes.push(sb);
  }
  expect(sandboxes).toHaveLength(1);
  await sandboxes[0].terminate();

  mock.assertExhausted();
});

test("testSandboxExperimentalOptionsAcceptsStringValues", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    experimentalOptions: { proxy_traffic_via_sidecar: "mitm" },
  });

  expect(req.definition?.experimentalOptionsV2).toEqual({
    proxy_traffic_via_sidecar: "mitm",
  });
});

test("testSandboxExperimentalOptionsAcceptsBoolValues", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    experimentalOptions: { enable_docker: true },
  });

  expect(req.definition?.experimentalOptionsV2).toEqual({
    enable_docker: "true",
  });
});

test("testSandboxExperimentalOptionsAcceptsMixedStringAndBoolValues", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    experimentalOptions: {
      enable_docker: true,
      proxy_traffic_via_sidecar: "mitm",
    },
  });

  expect(req.definition?.experimentalOptionsV2).toEqual({
    enable_docker: "true",
    proxy_traffic_via_sidecar: "mitm",
  });
});

test("buildSandboxCreateV2RequestProto", async () => {
  const req = await buildSandboxCreateV2RequestProto("app-123", "img-456", {
    command: ["sleep", "60"],
    timeoutMs: 600_000,
  });

  expect(req.appId).toBe("app-123");
  expect(req.definition?.imageId).toBe("img-456");
  expect(req.definition?.entrypointArgs).toEqual(["sleep", "60"]);
  expect(req.definition?.timeoutSecs).toBe(600);
});

test("buildSandboxCreateV2RequestProto supports a proxy", async () => {
  const req = await buildSandboxCreateV2RequestProto("app-123", "img-456", {
    proxy: { proxyId: "pr-123" } as any,
  });

  expect(req.definition?.proxyId).toBe("pr-123");
});

test("buildSandboxCreateV2RequestProto supports tags", async () => {
  const req = await buildSandboxCreateV2RequestProto("app-123", "img-456", {
    tags: { env: "prod", team: "infra" },
  });

  const got: Record<string, string> = {};
  for (const tag of req.tags) {
    got[tag.tagName] = tag.tagValue;
  }
  expect(got).toEqual({ env: "prod", team: "infra" });
});

test("buildSandboxCreateV2RequestProto supports experimental options", async () => {
  const req = await buildSandboxCreateV2RequestProto("app-123", "img-456", {
    experimentalOptions: { enable_docker: true },
  });

  expect(req.definition?.experimentalOptionsV2).toMatchObject({
    enable_docker: "true",
  });
});

test("buildSandboxCreateV2RequestProto rejects non-boolean experimental options", async () => {
  await expect(
    buildSandboxCreateV2RequestProto("app-123", "img-456", {
      experimentalOptions: { enable_docker: 42 as any },
    }),
  ).rejects.toThrow("must be a boolean or string");
});

test.each([
  ["gpu", { gpu: "A10G" }, "GPUs are not supported"],
  ["gpu list", { gpu: ["T4", "A10G"] }, "GPUs are not supported"],
])(
  "buildSandboxCreateV2RequestProto rejects unsupported option %s",
  async (_name, params, expectedError) => {
    await expect(
      buildSandboxCreateV2RequestProto("app-123", "img-456", params),
    ).rejects.toThrow(expectedError);
  },
);

test("buildSandboxCreateV2RequestProto supports custom domains", async () => {
  const req = await buildSandboxCreateV2RequestProto("app-123", "img-456", {
    customDomain: "sandboxes.example.com",
  });
  expect(req.definition?.customDomain).toBe("sandboxes.example.com");
});

test("buildSandboxCreateV2RequestProto supports volumes and cloud bucket mounts", async () => {
  const { mockClient: mc } = createMockModalClients();
  const cbm = mc.cloudBucketMounts.create("my-bucket");
  const req = await buildSandboxCreateV2RequestProto("app-123", "img-456", {
    volumes: { "/mnt/vol": { volumeId: "vo-123" } as any },
    cloudBucketMounts: { "/mnt/s3": cbm },
  });

  expect(req.definition?.volumeMounts).toHaveLength(1);
  expect(req.definition?.volumeMounts?.[0].mountPath).toBe("/mnt/vol");
  expect(req.definition?.volumeMounts?.[0].volumeId).toBe("vo-123");

  expect(req.definition?.cloudBucketMounts).toHaveLength(1);
  expect(req.definition?.cloudBucketMounts?.[0].mountPath).toBe("/mnt/s3");
  expect(req.definition?.cloudBucketMounts?.[0].bucketName).toBe("my-bucket");
});

test("buildSandboxCreateV2RequestProto supports OIDC identity tokens", async () => {
  const { mockClient: mc } = createMockModalClients();
  const cbm = mc.cloudBucketMounts.create("my-bucket", {
    oidcAuthRoleArn: "arn:aws:iam::123:role/r",
  });
  const req = await buildSandboxCreateV2RequestProto("app-123", "img-456", {
    includeOidcIdentityToken: true,
    cloudBucketMounts: { "/mnt/s3": cbm },
  });

  expect(req.definition?.includeOidcIdentityToken).toBe(true);
  expect(req.definition?.cloudBucketMounts?.[0].oidcAuthRoleArn).toBe(
    "arn:aws:iam::123:role/r",
  );
});

test("V2 Create routes lifecycle calls to V2 RPCs", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  mc.profile.sandboxV2 = true;

  mock.handleUnary("/AppGetOrCreate", (_: any): AppGetOrCreateResponse => {
    return AppGetOrCreateResponse.create({ appId: "ap-1234" });
  });
  mock.handleUnary("ImageGetOrCreate", (_: any): ImageGetOrCreateResponse => {
    return {
      imageId: "im-123",
      result: {
        status: GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS,
        exception: "",
        exitcode: 0,
        traceback: "",
        serializedTb: new Uint8Array(0),
        tbLineCache: new Uint8Array(0),
        propagationReason: "",
      },
      metadata: undefined,
    };
  });
  mock.handleUnary("/SandboxCreateV2", (req: any): SandboxCreateV2Response => {
    expect(req.appId).toBe("ap-1234");
    return {
      sandboxId: V2_SANDBOX_ID,
      taskId: "ta-v2-123",
      tunnels: [],
      metadata: { result: undefined, appId: "ap-1234" },
      commandRouterAccess: undefined,
      sandboxToken: "",
    };
  });
  mock.handleUnary("/SandboxWaitV2", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    return {
      result: {
        status: GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS,
        exitcode: 0,
      },
    };
  });
  mock.handleUnary("/SandboxGetTunnelsV2", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    return { tunnels: [] };
  });
  mock.handleUnary("/SandboxTerminateV2", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    return {};
  });
  mock.handleUnary("/EnvironmentGetOrCreate", () => {
    return {
      environmentId: "en-main-123",
      metadata: {
        name: "main",
        settings: {
          imageBuilderVersion: "2025.06",
          webhookSuffix: "modal.run",
        },
      },
    };
  });

  const app = await mc.apps.fromName("libmodal-test", {
    createIfMissing: true,
  });
  const image = mc.images.fromRegistry("alpine:3.21");

  const sb = await mc.sandboxes.create(app, image);
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
  expect(await sb.wait()).toBe(0);
  expect(await sb.poll()).toBe(0);
  expect(await sb.tunnels()).toEqual({});
  await sb.terminate();

  mock.assertExhausted();
});

test("V2 Create caches encrypted-only tunnels from the create response", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  mc.profile.sandboxV2 = true;

  mock.handleUnary("/AppGetOrCreate", (_: any): AppGetOrCreateResponse => {
    return AppGetOrCreateResponse.create({ appId: "ap-1234" });
  });
  mock.handleUnary("ImageGetOrCreate", (_: any): ImageGetOrCreateResponse => {
    return {
      imageId: "im-123",
      result: {
        status: GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS,
        exception: "",
        exitcode: 0,
        traceback: "",
        serializedTb: new Uint8Array(0),
        tbLineCache: new Uint8Array(0),
        propagationReason: "",
      },
      metadata: undefined,
    };
  });
  mock.handleUnary("/SandboxCreateV2", (req: any): SandboxCreateV2Response => {
    expect(req.definition?.openPorts?.ports).toHaveLength(1);
    return {
      sandboxId: V2_SANDBOX_ID,
      taskId: "ta-v2-123",
      tunnels: [
        { host: "sb-v2-123-8080.modal.host", port: 443, containerPort: 8080 },
      ],
      metadata: { result: undefined, appId: "ap-1234" },
    } as any;
  });
  mock.handleUnary("/EnvironmentGetOrCreate", () => {
    return {
      environmentId: "en-main-123",
      metadata: {
        name: "main",
        settings: {
          imageBuilderVersion: "2025.06",
          webhookSuffix: "modal.run",
        },
      },
    };
  });

  const app = await mc.apps.fromName("libmodal-test", {
    createIfMissing: true,
  });
  const image = mc.images.fromRegistry("alpine:3.21");

  const sb = await mc.sandboxes.create(app, image, {
    encryptedPorts: [8080],
  });

  const tunnels = await sb.tunnels();
  expect(Object.keys(tunnels)).toHaveLength(1);
  expect(tunnels[8080].host).toBe("sb-v2-123-8080.modal.host");
  expect(tunnels[8080].port).toBe(443);

  mock.assertExhausted();
});

test("V2 Create uses command router access from the create response", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  mc.profile.sandboxV2 = true;

  mock.handleUnary("/AppGetOrCreate", (_: any): AppGetOrCreateResponse => {
    return AppGetOrCreateResponse.create({ appId: "ap-1234" });
  });
  mock.handleUnary("ImageGetOrCreate", (_: any): ImageGetOrCreateResponse => {
    return {
      imageId: "im-123",
      result: {
        status: GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS,
        exception: "",
        exitcode: 0,
        traceback: "",
        serializedTb: new Uint8Array(0),
        tbLineCache: new Uint8Array(0),
        propagationReason: "",
      },
      metadata: undefined,
    };
  });
  mock.handleUnary("/SandboxCreateV2", (_: any): SandboxCreateV2Response => {
    return SandboxCreateV2Response.create({
      sandboxId: V2_SANDBOX_ID,
      taskId: "ta-v2-123",
      metadata: { appId: "ap-1234" },
      commandRouterAccess: {
        url: "https://task-abc123.modal.test",
        jwt: "seeded-jwt",
      },
    });
  });
  mock.handleUnary("/EnvironmentGetOrCreate", () => {
    return {
      environmentId: "en-main-123",
      metadata: {
        name: "main",
        settings: {
          imageBuilderVersion: "2025.06",
          webhookSuffix: "modal.run",
        },
      },
    };
  });

  const setNetworkAccess = vi.fn().mockResolvedValue(undefined);
  // Mock out the task command router so the test doesn't touch real infra.
  const connect = vi
    .spyOn(TaskCommandRouterClientImpl, "connect")
    .mockResolvedValue({
      setNetworkAccess,
      close: vi.fn(),
    } as unknown as TaskCommandRouterClientImpl);
  onTestFinished(() => connect.mockRestore());

  const app = await mc.apps.fromName("libmodal-test", {
    createIfMissing: true,
  });
  const image = mc.images.fromRegistry("alpine:3.21");
  const sb = await mc.sandboxes.create(app, image);

  // eslint-disable-next-line @typescript-eslint/no-deprecated -- tests the deprecated method
  await sb.updateNetworkPolicy({
    outboundCidrAllowlist: ["10.0.0.0/8"],
    outboundDomainAllowlist: [],
  });

  // connect is mocked out here, so this covers the plumbing only: the access from
  // the create response is threaded through to it. The Python tests cover that a
  // seeded access actually suppresses the SandboxGetCommandRouterAccess call.
  expect(connect).toHaveBeenCalledTimes(1);
  expect(connect).toHaveBeenCalledWith(
    expect.anything(),
    "ta-v2-123",
    V2_SANDBOX_ID,
    true,
    { url: "https://task-abc123.modal.test", jwt: "seeded-jwt" },
    expect.anything(),
    expect.anything(),
    undefined,
  );

  mock.assertExhausted();
});

test("experimentalFromSnapshot uses command router access from the restore response", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxRestoreV2", (): SandboxRestoreV2Response => {
    return SandboxRestoreV2Response.create({
      sandboxId: V2_SANDBOX_ID,
      taskId: "ta-restored-v2-123",
      commandRouterAccess: {
        url: "https://task-abc123.modal.test",
        jwt: "seeded-jwt",
      },
    });
  });

  const setNetworkAccess = vi.fn().mockResolvedValue(undefined);
  const connect = vi
    .spyOn(TaskCommandRouterClientImpl, "connect")
    .mockResolvedValue({
      setNetworkAccess,
      close: vi.fn(),
    } as unknown as TaskCommandRouterClientImpl);
  onTestFinished(() => connect.mockRestore());

  const snapshot = new SandboxSnapshot(mc, "sn-01BX5ZZKBKACTAV9WEVGEMMVRY", {
    isV2: true,
  });
  const sb = await mc.sandboxes.experimentalFromSnapshot(snapshot);

  // eslint-disable-next-line @typescript-eslint/no-deprecated -- tests the deprecated method
  await sb.updateNetworkPolicy({
    outboundCidrAllowlist: ["10.0.0.0/8"],
    outboundDomainAllowlist: [],
  });

  expect(connect).toHaveBeenCalledTimes(1);
  expect(connect).toHaveBeenCalledWith(
    expect.anything(),
    "ta-restored-v2-123",
    V2_SANDBOX_ID,
    true,
    { url: "https://task-abc123.modal.test", jwt: "seeded-jwt" },
    expect.anything(),
    expect.anything(),
    undefined,
  );

  mock.assertExhausted();
});

test("V2 Create fetches unencrypted tunnels missing from the create response", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  mc.profile.sandboxV2 = true;

  mock.handleUnary("/AppGetOrCreate", (_: any): AppGetOrCreateResponse => {
    return AppGetOrCreateResponse.create({ appId: "ap-1234" });
  });
  mock.handleUnary("ImageGetOrCreate", (_: any): ImageGetOrCreateResponse => {
    return {
      imageId: "im-123",
      result: {
        status: GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS,
        exception: "",
        exitcode: 0,
        traceback: "",
        serializedTb: new Uint8Array(0),
        tbLineCache: new Uint8Array(0),
        propagationReason: "",
      },
      metadata: undefined,
    };
  });
  mock.handleUnary("/SandboxCreateV2", (req: any): SandboxCreateV2Response => {
    expect(req.definition?.openPorts?.ports).toHaveLength(2);
    return {
      sandboxId: V2_SANDBOX_ID,
      taskId: "ta-v2-123",
      tunnels: [
        { host: "sb-v2-123-8080.modal.host", port: 443, containerPort: 8080 },
      ],
      metadata: { result: undefined, appId: "ap-1234" },
    } as any;
  });
  mock.handleUnary("/SandboxGetTunnelsV2", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    return {
      tunnels: [
        { host: "sb-v2-123-8080.modal.host", port: 443, containerPort: 8080 },
        {
          host: "r1.modal.host",
          port: 443,
          unencryptedHost: "r1.modal.host",
          unencryptedPort: 39000,
          containerPort: 9000,
        },
      ],
    };
  });
  mock.handleUnary("/EnvironmentGetOrCreate", () => {
    return {
      environmentId: "en-main-123",
      metadata: {
        name: "main",
        settings: {
          imageBuilderVersion: "2025.06",
          webhookSuffix: "modal.run",
        },
      },
    };
  });

  const app = await mc.apps.fromName("libmodal-test", {
    createIfMissing: true,
  });
  const image = mc.images.fromRegistry("alpine:3.21");

  const sb = await mc.sandboxes.create(app, image, {
    encryptedPorts: [8080],
    unencryptedPorts: [9000],
  });

  // Unencrypted tunnels are missing from the create response. tunnels()
  // fetches all of them.
  const tunnels = await sb.tunnels();
  expect(Object.keys(tunnels)).toHaveLength(2);
  expect(tunnels[8080].host).toBe("sb-v2-123-8080.modal.host");
  expect(tunnels[9000].unencryptedHost).toBe("r1.modal.host");
  expect(tunnels[9000].unencryptedPort).toBe(39000);

  mock.assertExhausted();
});

test("V2 List of an App yields persistent Sandboxes and paginates", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  mc.profile.sandboxV2 = true;
  const persistentId = "sx-" + "1".repeat(25);

  // The second page has no next page token, which ends the list.
  mock.handleUnary("/SandboxListPage", (req: any) => {
    expect(req.appId).toBe("ap-1234");
    expect(req.pageToken).toBe("");
    return {
      sandboxes: [{ sandbox: { id: V2_SANDBOX_ID } }],
      nextPageToken: "page-2",
    };
  });
  mock.handleUnary("/SandboxListPage", (req: any) => {
    expect(req.appId).toBe("ap-1234");
    expect(req.pageToken).toBe("page-2");
    return {
      sandboxes: [{ sxSandbox: { sxId: persistentId } }],
      nextPageToken: "",
    };
  });

  const ids: string[] = [];
  for await (const sb of mc.sandboxes.list({ appId: "ap-1234" })) {
    ids.push(sb.sandboxId);
  }

  expect(ids).toEqual([V2_SANDBOX_ID, persistentId]);
  mock.assertExhausted();
});

test("V2 List lists environment-scoped without an appId", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  mc.profile.sandboxV2 = true;

  // Without an appId the query is environment-scoped. The empty second batch
  // terminates the loop.
  mock.handleUnary("/SandboxListV2", (req: any) => {
    expect(req.appId).toBeFalsy();
    expect(req.environmentName).toBe("my-env");
    return { sandboxes: [{ id: V2_SANDBOX_ID, createdAt: 100 }] };
  });
  mock.handleUnary("/SandboxListV2", () => {
    return { sandboxes: [] };
  });

  const ids: string[] = [];
  for await (const sb of mc.sandboxes.list({
    environment: "my-env",
  })) {
    ids.push(sb.sandboxId);
  }
  expect(ids).toEqual([V2_SANDBOX_ID]);
  mock.assertExhausted();
});

test("V2 List forwards tag filters", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  mc.profile.sandboxV2 = true;

  mock.handleUnary("/SandboxListPage", (req: any) => {
    expect(req.tags).toEqual([
      { tagName: "env", tagValue: "prod" },
      { tagName: "team", tagValue: "infra" },
    ]);
    return { sandboxes: [], nextPageToken: "" };
  });

  const ids: string[] = [];
  for await (const sb of mc.sandboxes.list({
    appId: "ap-1234",
    tags: { env: "prod", team: "infra" },
  })) {
    ids.push(sb.sandboxId);
  }
  expect(ids).toEqual([]);
  mock.assertExhausted();
});

test("V2 FromName routes to V2 RPCs", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  mc.profile.sandboxV2 = true;

  mock.handleUnary("/SandboxGetByName", (req: any) => {
    expect(req.name).toBe("my-sandbox");
    expect(req.appName).toBe("libmodal-test");
    return { sandbox: { sandbox: { id: V2_SANDBOX_ID } } };
  });
  // A subsequent lifecycle call routes through the V2 RPC, confirming the
  // returned Sandbox is marked V2.
  mock.handleUnary("/SandboxTerminateV2", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    return {};
  });

  const sb = await mc.sandboxes.fromName("libmodal-test", "my-sandbox");
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);

  await sb.terminate();

  mock.assertExhausted();
});

test("experimentalSetName routes to V2 RPC", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, {
      taskId: "ta-v2-123",
    }),
  );

  mock.handleUnary("/SandboxSetName", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    expect(req.name).toBe("my-sandbox");
    return {};
  });

  await sb.experimentalSetName("my-sandbox");

  mock.assertExhausted();
});

test("experimentalSetName rejects V1 sandboxes", async () => {
  const { mockClient: mc } = createMockModalClients();
  const sb = new Sandbox(newSandboxImpl(mc, V1_SANDBOX_ID, {}));

  await expect(sb.experimentalSetName("my-sandbox")).rejects.toThrow(
    "only supported for V2 sandboxes",
  );
});

test("experimentalSetName rejects invalid names", async () => {
  const { mockClient: mc } = createMockModalClients();
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, {
      taskId: "ta-v2-123",
    }),
  );

  // Validation happens client-side, so no RPC is sent (no handler registered).
  await expect(sb.experimentalSetName("bad name")).rejects.toThrow(
    "Invalid Sandbox name",
  );
});

test.each([
  [Status.ALREADY_EXISTS, AlreadyExistsError],
  [Status.INVALID_ARGUMENT, InvalidError],
  [Status.FAILED_PRECONDITION, ConflictError],
])(
  "experimentalSetName maps gRPC status %s to a typed error",
  async (status, errorClass) => {
    const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
    const sb = new Sandbox(
      newSandboxImpl(mc, V2_SANDBOX_ID, {
        taskId: "ta-v2-123",
      }),
    );

    mock.handleUnary("/SandboxSetName", () => {
      throw new ClientError(
        "/modal.client.ModalClient/SandboxSetName",
        status,
        "server rejected the name",
      );
    });

    await expect(sb.experimentalSetName("my-sandbox")).rejects.toBeInstanceOf(
      errorClass,
    );

    mock.assertExhausted();
  },
);

test("V2 Sandbox reads stdio of a Sandbox that has already finished", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  // No cached task ID, so the read has to resolve one for a Sandbox that ran
  // and then exited. The response carries both a task ID and a result, and the
  // task ID is what makes the buffered output reachable.
  const sb = new Sandbox(newSandboxImpl(mc, V2_SANDBOX_ID, {}));
  mock.handleUnary("/SandboxGetTaskIdV2", () => ({
    taskId: "ta-finished",
    taskResult: {
      status: GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS,
      exitcode: 0,
    },
  }));

  const sandboxStdioReadV2 = vi.fn(() =>
    (async function* () {
      yield SandboxStdioReadV2Response.create({
        data: new TextEncoder().encode("after exit\n"),
      });
    })(),
  );
  mockCommandRouter({ sandboxStdioReadV2 });

  expect(await sb.stdout.readText()).toBe("after exit\n");
  expect(sandboxStdioReadV2).toHaveBeenCalledWith(
    "ta-finished",
    FileDescriptor.FILE_DESCRIPTOR_STDOUT,
    expect.any(AbortSignal),
  );
  mock.assertExhausted();
});

test("V2 Sandbox cancelling stdout ends a pending read", async () => {
  const { mockClient: mc } = createMockModalClients();
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, { taskId: "ta-v2-123" }),
  );

  const sandboxStdioReadV2 = vi.fn((_taskId, _fd, signal?: AbortSignal) =>
    (async function* () {
      await new Promise((_resolve, reject) => {
        signal?.addEventListener(
          "abort",
          () => reject(new ClientError("/test", Status.CANCELLED, "cancelled")),
          { once: true },
        );
      });
      yield SandboxStdioReadV2Response.create({});
    })(),
  );
  mockCommandRouter({ sandboxStdioReadV2 });

  const reader = sb.stdout.getReader();
  const read = reader.read().catch(() => undefined);
  await new Promise((resolve) => globalThis.setTimeout(resolve, 50));
  expect(sandboxStdioReadV2).toHaveBeenCalled();

  const outcome = await Promise.race([
    reader.cancel().then(() => "cancelled"),
    new Promise((resolve) =>
      globalThis.setTimeout(() => resolve("still waiting"), 2000),
    ),
  ]);
  expect(outcome).toBe("cancelled");
  await read;
});

test("V2 Sandbox cancelling stdout aborts a pending task lookup", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  const sb = new Sandbox(newSandboxImpl(mc, V2_SANDBOX_ID, {}));

  for (let i = 0; i < 40; i++) {
    mock.handleUnary("/SandboxGetTaskIdV2", () => ({}));
  }
  mockCommandRouter({});

  const reader = sb.stdout.getReader();
  const read = reader.read().catch(() => undefined);
  // Let the first lookup land before giving up on it.
  await new Promise((resolve) => globalThis.setTimeout(resolve, 50));

  const outcome = await Promise.race([
    reader.cancel().then(() => "cancelled"),
    new Promise((resolve) =>
      globalThis.setTimeout(() => resolve("still waiting"), 2000),
    ),
  ]);
  expect(outcome).toBe("cancelled");
  await read;
});

test("V2 Sandbox streams stdout and stderr through the command router", async () => {
  const { mockClient: mc } = createMockModalClients();
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, { taskId: "ta-v2-123" }),
  );

  const sandboxStdioReadV2 = vi.fn((_taskId: string, fd: FileDescriptor) =>
    (async function* () {
      const text =
        fd === FileDescriptor.FILE_DESCRIPTOR_STDOUT
          ? "hello stdout\n"
          : "oops stderr\n";
      yield SandboxStdioReadV2Response.create({
        data: new TextEncoder().encode(text),
      });
    })(),
  );
  mockCommandRouter({ sandboxStdioReadV2 });

  expect(await sb.stdout.readText()).toBe("hello stdout\n");
  expect(await sb.stderr.readText()).toBe("oops stderr\n");
  expect(sandboxStdioReadV2.mock.calls).toEqual([
    [
      "ta-v2-123",
      FileDescriptor.FILE_DESCRIPTOR_STDOUT,
      expect.any(AbortSignal),
    ],
    [
      "ta-v2-123",
      FileDescriptor.FILE_DESCRIPTOR_STDERR,
      expect.any(AbortSignal),
    ],
  ]);
});

test("V2 Sandbox warns when the worker dropped buffered output", async () => {
  const { mockClient: mc } = createMockModalClients();
  const warn = vi.spyOn(mc.logger, "warn").mockImplementation(() => {});
  onTestFinished(() => warn.mockRestore());

  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, { taskId: "ta-v2-123" }),
  );
  mockCommandRouter({
    sandboxStdioReadV2: () =>
      (async function* () {
        yield SandboxStdioReadV2Response.create({
          data: new TextEncoder().encode("tail\n"),
          startingOffset: 1500,
        });
      })(),
  });

  expect(await sb.stdout.readText()).toBe("tail\n");
  expect(warn).toHaveBeenCalledWith(
    expect.stringContaining("dropped bytes"),
    "sandbox_id",
    V2_SANDBOX_ID,
    "dropped_bytes",
    1500,
  );
});

test("V2 Sandbox stdin writes at increasing offsets and closes with EOF", async () => {
  const { mockClient: mc } = createMockModalClients();
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, { taskId: "ta-v2-123" }),
  );

  const sandboxStdinWriteV2 = vi.fn().mockResolvedValue({});
  mockCommandRouter({ sandboxStdinWriteV2 });

  await sb.stdin.writeText("hello ");
  await sb.stdin.writeText("world");
  await sb.stdin.close();

  expect(sandboxStdinWriteV2.mock.calls).toEqual([
    ["ta-v2-123", 0, new TextEncoder().encode("hello "), false],
    ["ta-v2-123", 6, new TextEncoder().encode("world"), false],
    ["ta-v2-123", 11, new Uint8Array(0), true],
  ]);
});

test("V2 Sandbox setTags/getTags route to V2 RPCs", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, {
      taskId: "ta-v2-123",
    }),
  );

  let setReq: any;
  mock.handleUnary("/SandboxTagsSetV2", (req: any) => {
    setReq = req;
    return {};
  });
  mock.handleUnary("/SandboxTagsGetV2", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    return { tags: [{ tagName: "env", tagValue: "prod" }] };
  });

  await sb.setTags({ env: "prod" });
  expect(setReq.sandboxId).toBe(V2_SANDBOX_ID);
  expect(setReq.tags).toEqual([{ tagName: "env", tagValue: "prod" }]);
  expect(await sb.getTags()).toEqual({ env: "prod" });
  mock.assertExhausted();
});

test.each([
  [V1_SANDBOX_ID, "/SandboxTagsSet"],
  [V2_SANDBOX_ID, "/SandboxTagsSetV2"],
])("setTags on %s rejects when %s fails", async (sandboxId, rpc) => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  const sb = new Sandbox(newSandboxImpl(mc, sandboxId, {}));
  const reject = (status: Status) =>
    mock.handleUnary(rpc, () => {
      throw new ClientError(
        `/modal.client.ModalClient${rpc}`,
        status,
        "server rejected the tags",
      );
    });

  reject(Status.INVALID_ARGUMENT);
  await expect(sb.setTags({ env: "prod" })).rejects.toBeInstanceOf(
    InvalidError,
  );

  // Setting tags on a terminated Sandbox fails with FAILED_PRECONDITION.
  reject(Status.FAILED_PRECONDITION);
  const err = await sb.setTags({ env: "prod" }).catch((e: unknown) => e);
  expect(err).toBeInstanceOf(ClientError);
  expect((err as ClientError).code).toBe(Status.FAILED_PRECONDITION);

  mock.assertExhausted();
});

test("V2 Sandbox supports filesystem", () => {
  const { mockClient: mc } = createMockModalClients();
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, {
      taskId: "ta-v2-123",
    }),
  );
  expect(() => sb.filesystem).not.toThrow();
  expect(sb.filesystem).toBeDefined();
});

test.each([
  [V1_SANDBOX_ID, SandboxVersion.V1],
  [V2_SANDBOX_ID, SandboxVersion.V2],
  // IDs that match neither known shape are assumed to be V2, so that future
  // ID formats route to the newer backend instead of erroring.
  ["sb-123", SandboxVersion.V2],
  ["sb-nGEijt9WbBMlGrsPH9FOa_", SandboxVersion.V2],
  ["sb-81ARZ3NDEKTSV4RRFFQ69G5FAV", SandboxVersion.V2],
  ["sb-01arz3ndektsv4rrffq69g5fav", SandboxVersion.V2],
  ["sb-01ARZ3NDEKTSV4RRFFQ69G5FAVXY", SandboxVersion.V2],
  ["fu-01ARZ3NDEKTSV4RRFFQ69G5FAV", SandboxVersion.V2],
  ["sb-foo-bar", SandboxVersion.V2],
  ["not-a-sandbox-id", SandboxVersion.V2],
])("getSandboxVersion classifies %s", (sandboxId, expectedVersion) => {
  expect(getSandboxVersion(sandboxId)).toBe(expectedVersion);
});

test("client.sandboxes.fromId routes V1 IDs to SandboxWait", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  const sandboxId = V1_SANDBOX_ID;

  mock.handleUnary("/SandboxWait", (req: any) => {
    expect(req.sandboxId).toBe(sandboxId);
    expect(req.timeout).toBe(0);
    return {
      result: {
        status: GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS,
        exitcode: 0,
      },
    };
  });

  const sb = await mc.sandboxes.fromId(sandboxId);
  expect(await sb.poll()).toBe(0);

  mock.assertExhausted();
});

test("client.sandboxes.fromId routes V2 IDs to SandboxWaitV2", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  const sandboxId = V2_SANDBOX_ID;

  mock.handleUnary("/SandboxTerminateV2", (req: any) => {
    expect(req.sandboxId).toBe(sandboxId);
    return {};
  });
  mock.handleUnary("/SandboxWaitV2", (req: any) => {
    expect(req.sandboxId).toBe(sandboxId);
    expect(req.timeout).toBe(10);
    return {
      result: {
        status: GenericResult_GenericStatus.GENERIC_STATUS_TERMINATED,
      },
    };
  });

  const sb = await mc.sandboxes.fromId(sandboxId);
  expect(await sb.terminate({ wait: true })).toBe(137);

  mock.assertExhausted();
});

test("client.sandboxes.fromId routes unrecognized IDs to the V2 backend", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  // An ID that matches neither known shape (e.g. a format introduced after
  // this client version) routes to the V2 backend instead of erroring.
  const sandboxId = "sb-01ARZ3NDEKTSV4RRFFQ69G5FAVXY";

  mock.handleUnary("/SandboxWaitV2", (req: any) => {
    expect(req.sandboxId).toBe(sandboxId);
    return {
      result: {
        status: GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS,
        exitcode: 0,
      },
    };
  });

  const sb = await mc.sandboxes.fromId(sandboxId);
  expect(await sb.poll()).toBe(0);

  mock.assertExhausted();
});

test("SandboxGetTaskIdPolling", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetTaskId", () => ({}));
  mock.handleUnary("/SandboxGetTaskId", () => ({ taskId: "ta-123" }));

  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  await expect(sb.filesystem.stat("/test")).rejects.toThrow();

  mock.assertExhausted();
});

test("SandboxGetTaskIdTerminated", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetTaskId", () => ({
    taskResult: { status: 3 },
  }));

  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  const err = await sb.exec(["echo", "hello"]).catch((e) => e);
  expect(err).toBeInstanceOf(ConflictError);
  expect(err.message).toMatch(/already finished/);

  mock.assertExhausted();
});

test("SandboxCreate V1 waits for a task ID", async () => {
  vi.stubEnv("MODAL_SANDBOX_V2", "0");
  onTestFinished(() => {
    vi.unstubAllEnvs();
  });
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxCreate", () => ({ sandboxId: V1_SANDBOX_ID }));
  mock.handleUnary("/SandboxGetTaskId", (req: any) => {
    expect(req.sandboxId).toBe(V1_SANDBOX_ID);
    return {};
  });
  mock.handleUnary("/SandboxGetTaskId", () => ({ taskId: "ta-scheduled" }));
  // The cached task ID is reused rather than looked up again.
  mock.handleUnary("/SandboxTerminate", () => ({}));

  const app = new App("ap-1234");
  const image = new Image(mc, "im-123", "");
  const sb = await mc.sandboxes.create(app, image);
  expect(sb.sandboxId).toBe(V1_SANDBOX_ID);
  await sb.terminate();

  mock.assertExhausted();
});

test("SandboxCreate V1 scheduling timeout", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetTaskId", () => ({}));
  mock.handleUnary("/SandboxTerminate", (req: any) => {
    expect(req.sandboxId).toBe(V1_SANDBOX_ID);
    return {};
  });

  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  const err = await sb._waitForScheduling(0).catch((e) => e);
  expect(err).toBeInstanceOf(ResourceExhaustedError);
  expect(err.message).toContain("Insufficient capacity");

  mock.assertExhausted();
});

test("SandboxCreate V1 scheduling timeout cuts a long poll short", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  // The client-side call timeout fires mid-poll, after the deadline passes.
  mock.handleUnary("/SandboxGetTaskId", async () => {
    await new Promise((resolve) => globalThis.setTimeout(resolve, 30));
    throw new ClientError(
      "/modal.client.ModalClient/SandboxGetTaskId",
      Status.DEADLINE_EXCEEDED,
      "Timed out after 20ms",
    );
  });
  mock.handleUnary("/SandboxTerminate", (req: any) => {
    expect(req.sandboxId).toBe(V1_SANDBOX_ID);
    return {};
  });

  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  const err = await sb._waitForScheduling(20).catch((e) => e);
  expect(err).toBeInstanceOf(ResourceExhaustedError);

  mock.assertExhausted();
});

test("SandboxCreate V1 keeps polling through transient errors", async () => {
  vi.stubEnv("MODAL_SANDBOX_V2", "0");
  onTestFinished(() => {
    vi.unstubAllEnvs();
  });
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxCreate", () => ({ sandboxId: V1_SANDBOX_ID }));
  // Any code the retry middleware treats as transient keeps the wait going.
  mock.handleUnary("/SandboxGetTaskId", () => {
    throw new ClientError(
      "/modal.client.ModalClient/SandboxGetTaskId",
      Status.INTERNAL,
      "server hiccup",
    );
  });
  mock.handleUnary("/SandboxGetTaskId", () => ({ taskId: "ta-123" }));

  const app = new App("ap-1234");
  const image = new Image(mc, "im-123", "");
  const sb = await mc.sandboxes.create(app, image);
  expect(sb.sandboxId).toBe(V1_SANDBOX_ID);

  mock.assertExhausted();
});

test("SandboxCreate V1 transient error at the deadline is a timeout", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetTaskId", async () => {
    await new Promise((resolve) => globalThis.setTimeout(resolve, 30));
    throw new ClientError(
      "/modal.client.ModalClient/SandboxGetTaskId",
      Status.UNAVAILABLE,
      "server hiccup",
    );
  });
  mock.handleUnary("/SandboxTerminate", (req: any) => {
    expect(req.sandboxId).toBe(V1_SANDBOX_ID);
    return {};
  });

  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  const err = await sb._waitForScheduling(20).catch((e) => e);
  expect(err).toBeInstanceOf(ResourceExhaustedError);

  mock.assertExhausted();
});

test("SandboxCreate V1 internal error at the deadline propagates", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetTaskId", async () => {
    await new Promise((resolve) => globalThis.setTimeout(resolve, 30));
    throw new ClientError(
      "/modal.client.ModalClient/SandboxGetTaskId",
      Status.INTERNAL,
      "server bug",
    );
  });
  mock.handleUnary("/SandboxTerminate", (req: any) => {
    expect(req.sandboxId).toBe(V1_SANDBOX_ID);
    return {};
  });

  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  const err = await sb._waitForScheduling(20).catch((e) => e);
  expect(err).toBeInstanceOf(ClientError);
  expect(err.code).toBe(Status.INTERNAL);

  mock.assertExhausted();
});

test("SandboxCreate V1 internal error just before the deadline propagates", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  // The deadline passes during the backoff, so no further lookup is made.
  mock.handleUnary("/SandboxGetTaskId", () => {
    throw new ClientError(
      "/modal.client.ModalClient/SandboxGetTaskId",
      Status.INTERNAL,
      "server bug",
    );
  });
  mock.handleUnary("/SandboxTerminate", (req: any) => {
    expect(req.sandboxId).toBe(V1_SANDBOX_ID);
    return {};
  });

  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  const err = await sb._waitForScheduling(20).catch((e) => e);
  expect(err).toBeInstanceOf(ClientError);
  expect(err.code).toBe(Status.INTERNAL);

  mock.assertExhausted();
});

test("SandboxCreate V1 non-retryable error at the deadline propagates", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetTaskId", async () => {
    await new Promise((resolve) => globalThis.setTimeout(resolve, 30));
    throw new ClientError(
      "/modal.client.ModalClient/SandboxGetTaskId",
      Status.INVALID_ARGUMENT,
      "lookup failed",
    );
  });
  mock.handleUnary("/SandboxTerminate", (req: any) => {
    expect(req.sandboxId).toBe(V1_SANDBOX_ID);
    return {};
  });

  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  const err = await sb._waitForScheduling(20).catch((e) => e);
  expect(err).toBeInstanceOf(ClientError);
  expect(err.code).toBe(Status.INVALID_ARGUMENT);

  mock.assertExhausted();
});

test("SandboxGetTaskId does not retry transient errors outside create", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetTaskId", () => {
    throw new ClientError(
      "/modal.client.ModalClient/SandboxGetTaskId",
      Status.UNAVAILABLE,
      "server hiccup",
    );
  });

  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  const err = await sb.exec(["echo", "hello"]).catch((e) => e);
  expect(err).toBeInstanceOf(ClientError);
  expect(err.code).toBe(Status.UNAVAILABLE);

  mock.assertExhausted();
});

test("SandboxCreate V1 task ID lookup error", async () => {
  vi.stubEnv("MODAL_SANDBOX_V2", "0");
  onTestFinished(() => {
    vi.unstubAllEnvs();
  });
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxCreate", () => ({ sandboxId: V1_SANDBOX_ID }));
  mock.handleUnary("/SandboxGetTaskId", () => {
    throw new ClientError(
      "/modal.client.ModalClient/SandboxGetTaskId",
      Status.INVALID_ARGUMENT,
      "lookup failed",
    );
  });
  mock.handleUnary("/SandboxTerminate", (req: any) => {
    expect(req.sandboxId).toBe(V1_SANDBOX_ID);
    return {};
  });

  const app = new App("ap-1234");
  const image = new Image(mc, "im-123", "");
  const err = await mc.sandboxes.create(app, image).catch((e) => e);
  expect(err).toBeInstanceOf(ClientError);
  expect(err.message).toContain("lookup failed");

  mock.assertExhausted();
});

test("SandboxCreate V1 terminated before scheduled", async () => {
  vi.stubEnv("MODAL_SANDBOX_V2", "0");
  onTestFinished(() => {
    vi.unstubAllEnvs();
  });
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxCreate", () => ({ sandboxId: V1_SANDBOX_ID }));
  mock.handleUnary("/SandboxGetTaskId", () => ({
    taskResult: {
      status: GenericResult_GenericStatus.GENERIC_STATUS_TERMINATED,
      exception: "Sandbox was cancelled by user",
    },
  }));

  const app = new App("ap-1234");
  const image = new Image(mc, "im-123", "");
  const err = await mc.sandboxes.create(app, image).catch((e) => e);
  expect(err).toBeInstanceOf(ConflictError);
  expect(err.message).toBe("Sandbox was cancelled by user");

  mock.assertExhausted();
});

test("SandboxWaitUntilReady", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  const readinessProbe = Probe.withTcp(8080);
  handleSandboxCreate(mock, { readinessProbe: readinessProbe.toProto() });
  const sandboxWaitUntilReady = vi.fn().mockResolvedValue({});
  mockCommandRouter({ sandboxWaitUntilReady });
  const sb = await mc.sandboxes.create(app, image, { readinessProbe });
  await sb.waitUntilReady(60_000);
  expect(sandboxWaitUntilReady).toHaveBeenCalledWith(TASK_ID, 60_000);
  mock.assertExhausted();
});

test("SandboxWaitUntilReady times out", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  const readinessProbe = Probe.withExec(["sh", "-c", "exit 1"]);
  handleSandboxCreate(mock, { readinessProbe: readinessProbe.toProto() });
  const sandboxWaitUntilReady = vi
    .fn()
    .mockRejectedValue(new TimeoutError("Timeout expired"));
  mockCommandRouter({ sandboxWaitUntilReady });
  const sb = await mc.sandboxes.create(app, image, { readinessProbe });
  await expect(sb.waitUntilReady(5_000)).rejects.toThrow(TimeoutError);
  expect(sandboxWaitUntilReady).toHaveBeenCalledWith(TASK_ID, 5_000);
  mock.assertExhausted();
});

test("validateExecArgs with args within limit", () => {
  expect(() => validateExecArgs(["echo", "hello"])).not.toThrow();

  expect(() => validateExecArgs(["a".repeat(2 ** 16 - 10)])).not.toThrow();
});

test("validateExecArgs with args exceeding ARG_MAX", () => {
  const longArg = "a".repeat(2 ** 16 + 1);
  const args = [longArg];
  expect(() => validateExecArgs(args)).toThrow(
    "Total length of CMD arguments must be less than",
  );
});

test("validateEncryptionKey", () => {
  const key = new Uint8Array(16).fill(7);
  expect(validateEncryptionKey(undefined)).toBeUndefined();
  expect(validateEncryptionKey(key)).toBe(key);

  expect(() => validateEncryptionKey("not bytes" as any)).toThrow(TypeError);
  expect(() => validateEncryptionKey(new Uint8Array(0))).toThrow(
    "between 16 and 512 bytes",
  );
  expect(() => validateEncryptionKey(new Uint8Array(15))).toThrow(
    "between 16 and 512 bytes",
  );
  expect(() => validateEncryptionKey(new Uint8Array(513))).toThrow(
    "between 16 and 512 bytes",
  );
});

test("Sandbox.mountImage supports the deprecated encryption key alias", async () => {
  const { mockClient: mc } = createMockModalClients();
  const warn = vi.spyOn(mc.logger, "warn").mockImplementation(() => {});
  onTestFinished(() => warn.mockRestore());
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, { taskId: "ta-v2-123" }),
  );
  const mountDirectory = vi.fn().mockResolvedValue(undefined);
  mockCommandRouter({ mountDirectory });

  const key = new Uint8Array(16).fill(3);
  const legacyParams = { experimentalEncryptionKey: key };
  const image = new Image(mc, "im-built", "");
  await sb.mountImage("/mnt/data", image, legacyParams);
  expect(mountDirectory).toHaveBeenCalledWith(
    expect.objectContaining({ customerSuppliedEncryptionKey: key }),
  );
  expect(warn).toHaveBeenCalledWith(
    "experimentalEncryptionKey is deprecated; use encryptionKey instead.",
  );
  await expect(
    sb.mountImage("/mnt/data", image, { ...legacyParams, encryptionKey: key }),
  ).rejects.toThrow(
    "Cannot specify both encryptionKey and experimentalEncryptionKey",
  );
});

test("TaskMountDirectoryRequest carries the encryption key", () => {
  const key = new Uint8Array(16).fill(1);

  const req = buildTaskMountDirectoryRequestProto(
    "ta-123",
    "/mnt/data",
    "im-123",
    {
      encryptionKey: key,
    },
    "sb-test-ctr-SIDECAR123",
  );
  expect(req.taskId).toBe("ta-123");
  expect(req.path).toEqual(new TextEncoder().encode("/mnt/data"));
  expect(req.imageId).toBe("im-123");
  expect(req.customerSuppliedEncryptionKey).toEqual(key);
  expect(req.containerId).toBe("sb-test-ctr-SIDECAR123");

  const reqWithoutKey = buildTaskMountDirectoryRequestProto(
    "ta-123",
    "/mnt/data",
    "im-123",
  );
  expect(reqWithoutKey.customerSuppliedEncryptionKey).toBeUndefined();
  expect(reqWithoutKey.containerId).toBe("");
});

test("TaskSnapshotDirectoryRequest carries the encryption key", () => {
  const key = new Uint8Array(32).fill(2);

  const req = buildTaskSnapshotDirectoryRequestProto(
    "ta-123",
    "/mnt/data",
    "snapshot-123",
    3600,
    { encryptionKey: key },
    "sb-test-ctr-SIDECAR123",
  );
  expect(req.taskId).toBe("ta-123");
  expect(req.path).toEqual(new TextEncoder().encode("/mnt/data"));
  expect(req.snapshotId).toBe("snapshot-123");
  expect(req.ttlSeconds).toBe(3600);
  expect(req.customerSuppliedEncryptionKey).toEqual(key);
  expect(req.containerId).toBe("sb-test-ctr-SIDECAR123");

  const reqWithoutKey = buildTaskSnapshotDirectoryRequestProto(
    "ta-123",
    "/mnt/data",
    "snapshot-123",
    3600,
  );
  expect(reqWithoutKey.customerSuppliedEncryptionKey).toBeUndefined();
  expect(reqWithoutKey.containerId).toBe("");
});

test("buildTaskExecStartRequestProto defaults", () => {
  const req = buildTaskExecStartRequestProto("task-123", "exec-456", ["bash"]);

  expect(req.taskId).toBe("task-123");
  expect(req.execId).toBe("exec-456");
  expect(req.commandArgs).toEqual(["bash"]);
  expect(req.stdoutConfig).toBe(1); // TASK_EXEC_STDOUT_CONFIG_PIPE
  expect(req.stderrConfig).toBe(1); // TASK_EXEC_STDERR_CONFIG_PIPE
  expect(req.timeoutSecs).toBeUndefined();
  expect(req.workdir).toBeUndefined();
  expect(req.secretIds).toEqual([]);
  expect(req.env).toEqual({});
  expect(req.secretSources).toEqual([]);
  expect(req.ptyInfo).toBeUndefined();
  expect(req.runtimeDebug).toBe(false);
});

test("buildTaskExecStartRequestProto with awaitReadiness", () => {
  const defaultReq = buildTaskExecStartRequestProto("task-123", "exec-456", [
    "bash",
  ]);
  expect(defaultReq.awaitReadiness).toBeUndefined();

  for (const awaitReadiness of [false, true]) {
    const req = buildTaskExecStartRequestProto(
      "task-123",
      "exec-456",
      ["bash"],
      { awaitReadiness },
    );
    expect(req.awaitReadiness).toBe(awaitReadiness);
  }
});

test("buildTaskExecStartRequestProto with stdout ignore", () => {
  const req = buildTaskExecStartRequestProto("task-123", "exec-456", ["bash"], {
    stdout: "ignore",
    stderr: "ignore",
  });

  expect(req.stdoutConfig).toBe(0); // TASK_EXEC_STDOUT_CONFIG_DEVNULL
  expect(req.stderrConfig).toBe(0); // TASK_EXEC_STDERR_CONFIG_DEVNULL
});

test("buildTaskExecStartRequestProto with PTY", () => {
  const req = buildTaskExecStartRequestProto("task-123", "exec-456", ["bash"], {
    pty: true,
  });

  const ptyInfo = req.ptyInfo!;
  expect(ptyInfo.enabled).toBe(true);
  expect(ptyInfo.winszRows).toBe(24);
  expect(ptyInfo.winszCols).toBe(80);
  expect(ptyInfo.envTerm).toBe("xterm-256color");
  expect(ptyInfo.envColorterm).toBe("truecolor");
  expect(ptyInfo.ptyType).toBe(PTYInfo_PTYType.PTY_TYPE_SHELL);
});

test("buildTaskExecStartRequestProto with workdir", () => {
  const req = buildTaskExecStartRequestProto("task-123", "exec-456", ["pwd"], {
    workdir: "/tmp",
  });

  expect(req.workdir).toBe("/tmp");
});

test("create and exec preserve drive-letter workdirs", async () => {
  const workdir = "C:\\work";
  const create = await buildSandboxCreateRequestProto("app-123", "img-456", {
    workdir,
  });
  const exec = buildTaskExecStartRequestProto("task-123", "exec-456", ["cd"], {
    workdir,
  });
  expect(create.definition?.workdir).toBe(workdir);
  expect(exec.workdir).toBe(workdir);
});

test("buildTaskExecStartRequestProto rejects relative workdir", () => {
  expect(() =>
    buildTaskExecStartRequestProto("task-123", "exec-456", ["pwd"], {
      workdir: "tmp",
    }),
  ).toThrow("workdir must be an absolute path");
});

test("buildTaskExecStartRequestProto rejects empty workdir", () => {
  expect(() =>
    buildTaskExecStartRequestProto("task-123", "exec-456", ["pwd"], {
      workdir: "",
    }),
  ).toThrow("workdir must be an absolute path");
});

test("buildTaskExecStartRequestProto with containerId", () => {
  const req = buildTaskExecStartRequestProto(
    "task-123",
    "exec-456",
    ["pwd"],
    undefined,
    "ctr-123",
  );

  expect(req.containerId).toBe("ctr-123");
});

test("buildTaskExecStartRequestProto with timeoutMs", () => {
  const req = buildTaskExecStartRequestProto(
    "task-123",
    "exec-456",
    ["sleep", "10"],
    { timeoutMs: 5000 },
  );

  expect(req.timeoutSecs).toBe(5);
});

test("buildTaskExecStartRequestProto with env", () => {
  const req = buildTaskExecStartRequestProto("task-123", "exec-456", ["env"], {
    env: { FOO: "bar" },
  });

  // Env travels as the last secret source rather than in the legacy env field.
  expect(req.env).toEqual({});
  expect(req.secretSources.map((s) => s.env?.contents)).toEqual([
    { FOO: "bar" },
  ]);
});

test("buildTaskExecStartRequestProto keeps secret source order", () => {
  const local = new Secret(
    "",
    undefined,
    new SecretFromObjectHydrator({ K: "local", LOCAL_ONLY: "yes" }),
  );
  const req = buildTaskExecStartRequestProto("task-123", "exec-456", ["env"], {
    secrets: [local, new Secret("st-named")],
    env: { K: "env" },
  });

  expect(req.secretIds).toEqual([]);
  expect(req.env).toEqual({});
  expect(req.secretSources.map((s) => s.secretId ?? s.env?.contents)).toEqual([
    { K: "local", LOCAL_ONLY: "yes" },
    "st-named",
    { K: "env" },
  ]);
});

test.each([
  [0, "timeoutMs must be positive"],
  [-1000, "timeoutMs must be positive"],
  [1500, "timeoutMs must be a multiple of 1000ms"],
])(
  "buildTaskExecStartRequestProto invalid timeoutMs %d",
  (timeoutMs, expectedError) => {
    expect(() =>
      buildTaskExecStartRequestProto("task-123", "exec-456", ["bash"], {
        timeoutMs,
      }),
    ).toThrow(expectedError);
  },
);

test("SandboxExecStdinStdout", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const execStdinWrite = vi.fn().mockResolvedValue({});
  const execStart = mockExecRouter({
    execStdinWrite,
    execStdioRead: () => execOutput("foo\nbar\n"),
  });
  const sb = await mc.sandboxes.create(app, image);
  const command = ["sh", "-c", "while read line; do echo $line; done"];
  const p = await sb.exec(command);
  await p.stdin.writeText("foo\n");
  await p.stdin.writeText("bar\n");
  await p.stdin.close();
  expect(await p.stdout.readText()).toBe("foo\nbar\n");
  expect(execStart).toHaveBeenCalledWith(
    expect.objectContaining({ taskId: TASK_ID, commandArgs: command }),
  );
  const execId = p.processId.slice(3);
  expect(execStdinWrite.mock.calls).toEqual([
    [TASK_ID, execId, 0, new TextEncoder().encode("foo\n"), false],
    [TASK_ID, execId, 4, new TextEncoder().encode("bar\n"), false],
    [TASK_ID, execId, 8, new Uint8Array(0), true],
  ]);
  mock.assertExhausted();
});

test("SandboxExecWaitExitCode", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const execWait = vi.fn().mockResolvedValue({ code: 42 });
  const execStart = mockExecRouter({ execWait });
  const sb = await mc.sandboxes.create(app, image);
  const command = ["sh", "-c", "exit 42"];
  const p = await sb.exec(command);
  expect(await p.wait()).toBe(42);
  expect(execStart).toHaveBeenCalledWith(
    expect.objectContaining({ taskId: TASK_ID, commandArgs: command }),
  );
  expect(execWait).toHaveBeenCalledWith(
    TASK_ID,
    p.processId.slice(3),
    null,
    undefined,
  );
  mock.assertExhausted();
});

test("SandboxExecWaitSignal", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const execWait = vi.fn().mockResolvedValue({ signal: 9 });
  const execStart = mockExecRouter({ execWait });
  const sb = await mc.sandboxes.create(app, image);
  const command = ["sh", "-c", "kill -9 $$"];
  const p = await sb.exec(command);
  expect(await p.wait()).toBe(128 + 9);
  expect(execStart).toHaveBeenCalledWith(
    expect.objectContaining({ taskId: TASK_ID, commandArgs: command }),
  );
  expect(execWait).toHaveBeenCalledWith(
    TASK_ID,
    p.processId.slice(3),
    null,
    undefined,
  );
  mock.assertExhausted();
});

test("ContainerProcess cancelling stdout ends a pending read", async () => {
  const execStdioRead = vi.fn(
    (_taskId, _execId, _fd, _deadline, signal?: AbortSignal) =>
      (async function* () {
        await new Promise((_resolve, reject) => {
          signal?.addEventListener(
            "abort",
            () =>
              reject(new ClientError("/test", Status.CANCELLED, "cancelled")),
            { once: true },
          );
        });
        yield TaskExecStdioReadResponse.create({});
      })(),
  );
  const p = new ContainerProcess("ta-1", "ex-1", {
    execStdioRead,
    execStdinWrite: vi.fn(),
  } as unknown as TaskCommandRouterClientImpl);

  const reader = p.stdout.getReader();
  const read = reader.read().catch(() => undefined);
  await new Promise((resolve) => globalThis.setTimeout(resolve, 50));
  expect(execStdioRead).toHaveBeenCalled();

  const outcome = await Promise.race([
    reader.cancel().then(() => "cancelled"),
    new Promise((resolve) =>
      globalThis.setTimeout(() => resolve("still waiting"), 2000),
    ),
  ]);
  expect(outcome).toBe("cancelled");
  await read;
});

test("SandboxExecDoubleRead", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const execWait = vi.fn().mockResolvedValue({ code: 0 });
  const execStart = mockExecRouter({
    execStdioRead: () => execOutput("hello\n"),
    execWait,
  });
  const sb = await mc.sandboxes.create(app, image);
  const command = ["echo", "hello"];
  const p = await sb.exec(command);
  expect(await p.stdout.readText()).toBe("hello\n");
  expect(await p.stdout.readText()).toBe("");
  expect(await p.wait()).toBe(0);
  expect(execStart).toHaveBeenCalledWith(
    expect.objectContaining({ taskId: TASK_ID, commandArgs: command }),
  );
  expect(execWait).toHaveBeenCalledWith(
    TASK_ID,
    p.processId.slice(3),
    null,
    undefined,
  );
  mock.assertExhausted();
});

test("SandboxExecBinaryMode", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const execWait = vi.fn().mockResolvedValue({ code: 0 });
  const execStart = mockExecRouter({
    execStdioRead: () => execOutput(new Uint8Array([0x01, 0x02, 0x03])),
    execWait,
  });
  const sb = await mc.sandboxes.create(app, image);
  const command = ["printf", "\\x01\\x02\\x03"];
  const p = await sb.exec(command, { mode: "binary" });
  const bytes = await p.stdout.readBytes();
  expect(bytes).toEqual(new Uint8Array([0x01, 0x02, 0x03]));
  expect(await p.wait()).toBe(0);
  expect(execStart).toHaveBeenCalledWith(
    expect.objectContaining({ taskId: TASK_ID, commandArgs: command }),
  );
  expect(execWait).toHaveBeenCalledWith(
    TASK_ID,
    p.processId.slice(3),
    null,
    undefined,
  );
  mock.assertExhausted();
});

test("SandboxExecWithPty", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const execWait = vi.fn().mockResolvedValue({ code: 0 });
  const execStart = mockExecRouter({ execWait });
  const sb = await mc.sandboxes.create(app, image);
  const command = ["echo", "hello"];
  const p = await sb.exec(command, { pty: true });
  expect(await p.wait()).toBe(0);
  expect(execStart).toHaveBeenCalledWith(
    expect.objectContaining({
      taskId: TASK_ID,
      commandArgs: command,
      ptyInfo: expect.objectContaining({
        ptyType: PTYInfo_PTYType.PTY_TYPE_SHELL,
      }),
    }),
  );
  expect(execWait).toHaveBeenCalledWith(
    TASK_ID,
    p.processId.slice(3),
    null,
    undefined,
  );
  mock.assertExhausted();
});

test("SandboxExecWaitTimeout", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const execWait = vi.fn().mockResolvedValue({ signal: 9 });
  const execStart = mockExecRouter({ execWait });
  const sb = await mc.sandboxes.create(app, image);
  const command = ["sleep", "999"];
  const p = await sb.exec(command, { timeoutMs: 1000 });
  const exitCode = await p.wait();
  expect(exitCode).toBe(128 + 9);
  expect(execStart).toHaveBeenCalledWith(
    expect.objectContaining({
      taskId: TASK_ID,
      commandArgs: command,
      timeoutSecs: 1,
    }),
  );
  expect(execWait).toHaveBeenCalledWith(
    TASK_ID,
    p.processId.slice(3),
    expect.any(Number),
    undefined,
  );
  mock.assertExhausted();
});

test("SandboxExecOutputTimeout", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const execStdioRead = vi.fn(
    (
      _taskId: string,
      _execId: string,
      _fd: FileDescriptor,
      _deadline: number,
    ) => execOutput("hi\n"),
  );
  const execWait = vi.fn().mockResolvedValue({ signal: 9 });
  const execStart = mockExecRouter({ execStdioRead, execWait });
  const sb = await mc.sandboxes.create(app, image);
  const p = await sb.exec(["sh", "-c", "echo hi; sleep 999"], {
    timeoutMs: 1000,
  });
  expect(await p.stdout.readText()).toBe("hi\n");
  expect(await p.wait()).toBe(137);
  expect(execStart).toHaveBeenCalledWith(
    expect.objectContaining({ timeoutSecs: 1 }),
  );
  const execId = p.processId.slice(3);
  expect(execStdioRead).toHaveBeenCalledWith(
    TASK_ID,
    execId,
    FileDescriptor.FILE_DESCRIPTOR_STDOUT,
    expect.any(Number),
    expect.any(AbortSignal),
    0,
  );
  expect(execWait).toHaveBeenCalledWith(
    TASK_ID,
    execId,
    execStdioRead.mock.calls[0][3],
    undefined,
  );
  mock.assertExhausted();
});

test("SandboxDetachIsNonDestructive", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  mock.handleUnary("/SandboxGetTaskIdV2", (req) => {
    expect(req).toMatchObject({ sandboxId: V2_SANDBOX_ID });
    return SandboxGetTaskIdResponse.create({ taskId: TASK_ID });
  });
  const execStart = mockExecRouter({
    execWait: vi.fn().mockResolvedValue({ code: 0 }),
  });
  const sb = await mc.sandboxes.create(app, image);
  const sandboxId = sb.sandboxId;
  sb.detach();
  const sbFromId = await mc.sandboxes.fromId(sandboxId);
  expect(sbFromId.sandboxId).toBe(sandboxId);
  const p = await sbFromId.exec(["echo", "still running"]);
  expect(await p.wait()).toBe(0);
  expect(execStart).toHaveBeenCalledWith(
    expect.objectContaining({
      taskId: TASK_ID,
      commandArgs: ["echo", "still running"],
    }),
  );
  mock.assertExhausted();
});

test("SandboxDetachIsIdempotent", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const sb = await mc.sandboxes.create(app, image);
  sb.detach();
  sb.detach();
  sb.detach();
  mock.assertExhausted();
});

test("SandboxTerminateThenDetach", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  handleSandboxTerminate(mock);
  const sb = await mc.sandboxes.create(app, image);
  await sb.terminate();
  sb.detach(); // Should not throw
  mock.assertExhausted();
});

test("SandboxDetachForbidsAllOperations", async () => {
  const { mc, mock, app, image } = mockCreateClient();
  handleSandboxCreate(mock);
  const sb = await mc.sandboxes.create(app, image);
  sb.detach();

  const errorMsg = "Unable to perform operation on a detached sandbox";

  await expect(sb.exec(["echo", "hello"])).rejects.toThrow(errorMsg);
  await expect(sb.createConnectToken()).rejects.toThrow(errorMsg);
  await expect(sb.terminate()).rejects.toThrow(errorMsg);
  await expect(sb.tunnels()).rejects.toThrow(errorMsg);
  await expect(sb.snapshotFilesystem()).rejects.toThrow(errorMsg);
  await expect(sb.mountImage("/abc")).rejects.toThrow(errorMsg);
  await expect(
    // eslint-disable-next-line @typescript-eslint/no-deprecated -- tests the deprecated method
    sb.updateNetworkPolicy({
      outboundCidrAllowlist: [],
      outboundDomainAllowlist: [],
    }),
  ).rejects.toThrow(errorMsg);
  await expect(
    sb.setOutboundPolicy(new OutboundPolicy({ routes: [OutboundRoute.any()] })),
  ).rejects.toThrow(errorMsg);
  await expect(sb.snapshotDirectory("/abc")).rejects.toThrow(errorMsg);
  await expect(sb.poll()).rejects.toThrow(errorMsg);
  await expect(sb.setTags({})).rejects.toThrow(errorMsg);
  await expect(sb.getTags()).rejects.toThrow(errorMsg);
  await expect(sb.waitUntilReady()).rejects.toThrow(errorMsg);
  mock.assertExhausted();
});

test("updateNetworkPolicy sends correct request via mocked command router", async () => {
  const { mockClient: mc } = createMockModalClients();
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, {
      taskId: "ta-v2-123",
    }),
  );

  const setNetworkAccess = vi.fn().mockResolvedValue(undefined);
  // Mock out the task command router so the test doesn't touch real infra.
  const connect = vi
    .spyOn(TaskCommandRouterClientImpl, "connect")
    .mockResolvedValue({
      setNetworkAccess,
      close: vi.fn(),
    } as unknown as TaskCommandRouterClientImpl);
  onTestFinished(() => connect.mockRestore());

  // eslint-disable-next-line @typescript-eslint/no-deprecated -- tests the deprecated method
  await sb.updateNetworkPolicy({
    outboundCidrAllowlist: ["10.0.0.0/8"],
    outboundDomainAllowlist: ["example.com"],
  });

  expect(setNetworkAccess).toHaveBeenCalledTimes(1);
  const request = setNetworkAccess.mock
    .calls[0][0] as TaskSetNetworkAccessRequest;
  expect(request.taskId).toBe("ta-v2-123");
  expect(request.networkAccess?.networkAccessType).toBe(
    NetworkAccess_NetworkAccessType.ALLOWLIST,
  );
  expect(request.networkAccess?.allowedCidrs).toEqual(["10.0.0.0/8"]);
  expect(request.networkAccess?.allowedDomains).toEqual(["example.com"]);
});

test("sidecar snapshotFilesystem targets its container", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, { taskId: "ta-v2-123" }),
  );

  mock.handleUnary("/SandboxContainerCreateV2", () =>
    SandboxContainerCreateV2Response.create({
      containerId: "sb-test-ctr-SIDECAR123",
      containerName: "worker",
    }),
  );
  const snapshotFilesystem = vi
    .fn()
    .mockResolvedValue({ imageId: "im-sidecar-snapshot" });
  mockCommandRouter({ snapshotFilesystem });

  const sidecar = await sb.experimentalSidecars.create(
    "worker",
    new Image(mc, "im-built", ""),
    { command: ["sleep", "infinity"] },
  );
  await expect(
    sidecar.mountImage("/unbuilt", new Image(mc, "", "")),
  ).rejects.toThrow("Image must be built before mounting");
  const image = await sidecar.snapshotFilesystem({ ttlMs: null });

  expect(image.imageId).toBe("im-sidecar-snapshot");
  expect(snapshotFilesystem).toHaveBeenCalledTimes(1);
  const request = snapshotFilesystem.mock
    .calls[0][0] as TaskSnapshotFilesystemRequest;
  expect(request.taskId).toBe("ta-v2-123");
  expect(request.containerId).toBe(sidecar.containerId);
  expect(request.ttlSeconds).toBe(-1);
  expect(request.snapshotId).toBeTruthy();
});

test("updateNetworkPolicy rejects when a dimension is missing", async () => {
  const { mockClient: mc } = createMockModalClients();
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, {
      taskId: "ta-v2-123",
    }),
  );

  await expect(
    // eslint-disable-next-line @typescript-eslint/no-deprecated -- tests the deprecated method
    sb.updateNetworkPolicy({ outboundDomainAllowlist: ["example.com"] }),
  ).rejects.toThrow("both outboundCidrAllowlist and outboundDomainAllowlist");

  await expect(
    // eslint-disable-next-line @typescript-eslint/no-deprecated -- tests the deprecated method
    sb.updateNetworkPolicy({ outboundCidrAllowlist: ["10.0.0.0/8"] }),
  ).rejects.toThrow("both outboundCidrAllowlist and outboundDomainAllowlist");

  // eslint-disable-next-line @typescript-eslint/no-deprecated -- tests the deprecated method
  await expect(sb.updateNetworkPolicy({})).rejects.toThrow(
    "both outboundCidrAllowlist and outboundDomainAllowlist",
  );
});

test("experimentalSnapshot takes a memory snapshot via the command router for V2 sandboxes", async () => {
  const { mockClient: mc } = createMockModalClients();
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, {
      taskId: "ta-v2-123",
    }),
  );

  const snapshotMemory = vi
    .fn()
    .mockResolvedValue({ snapshotId: "sn-01BX5ZZKBKACTAV9WEVGEMMVRY" });
  const connect = vi
    .spyOn(TaskCommandRouterClientImpl, "connect")
    .mockResolvedValue({
      snapshotMemory,
      close: vi.fn(),
    } as unknown as TaskCommandRouterClientImpl);
  onTestFinished(() => connect.mockRestore());

  const snapshot = await sb.experimentalSnapshot();

  expect(snapshot.snapshotId).toBe("sn-01BX5ZZKBKACTAV9WEVGEMMVRY");
  expect(snapshotMemory).toHaveBeenCalledTimes(1);
  const request = snapshotMemory.mock.calls[0][0] as TaskSnapshotMemoryRequest;
  expect(request.taskId).toBe("ta-v2-123");
  expect(request.idempotencyKey).toBeTruthy();
});

test.each([
  GenericResult_GenericStatus.GENERIC_STATUS_UNSPECIFIED,
  GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS,
  GenericResult_GenericStatus.GENERIC_STATUS_FAILURE,
])(
  "experimentalFromSnapshot defaults to V1 with task status %s",
  async (status) => {
    const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
    const snapshotId = "sn-01BX5ZZKBKACTAV9WEVGEMMVRY";
    mock.handleUnary("/SandboxSnapshotGet", () =>
      SandboxSnapshotGetResponse.create({ snapshotId }),
    );
    mock.handleUnary("/SandboxRestore", (req: any) => {
      expect(req.snapshotId).toBe(snapshotId);
      return SandboxRestoreResponse.create({ sandboxId: V1_SANDBOX_ID });
    });
    mock.handleUnary("/SandboxGetTaskId", (req: any) => {
      expect(req.sandboxId).toBe(V1_SANDBOX_ID);
      expect(req.waitUntilReady).toBe(true);
      return SandboxGetTaskIdResponse.create({
        taskResult: { status, exception: "restore failed" },
      });
    });
    const snapshot = await mc.sandboxSnapshots.fromId(snapshotId);
    const restored = mc.sandboxes.experimentalFromSnapshot(snapshot);
    if (status === GenericResult_GenericStatus.GENERIC_STATUS_FAILURE) {
      await expect(restored).rejects.toThrow("restore failed");
    } else {
      expect((await restored).sandboxId).toBe(V1_SANDBOX_ID);
    }
    mock.assertExhausted();
  },
);

test("experimentalFromSnapshot restores a V2 snapshot via SandboxRestoreV2", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary(
    "/SandboxRestoreV2",
    (req: any): SandboxRestoreV2Response => {
      expect(req.snapshotId).toBe("sn-01BX5ZZKBKACTAV9WEVGEMMVRY");
      return SandboxRestoreV2Response.create({
        sandboxId: V2_SANDBOX_ID,
        taskId: "ta-restored-v2-123",
      });
    },
  );

  const snapshot = new SandboxSnapshot(mc, "sn-01BX5ZZKBKACTAV9WEVGEMMVRY", {
    isV2: true,
  });
  const sb = await mc.sandboxes.experimentalFromSnapshot(snapshot);
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
});

test("experimentalFromSnapshot fetches the snapshot version when unknown", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary(
    "/SandboxSnapshotGet",
    (req: any): SandboxSnapshotGetResponse => {
      expect(req.snapshotId).toBe("sn-01BX5ZZKBKACTAV9WEVGEMMVRY");
      return {
        snapshotId: "sn-01BX5ZZKBKACTAV9WEVGEMMVRY",
        handleMetadata: { isV2: true },
      };
    },
  );
  mock.handleUnary("/SandboxRestoreV2", (): SandboxRestoreV2Response => {
    return SandboxRestoreV2Response.create({
      sandboxId: V2_SANDBOX_ID,
      taskId: "ta-restored-v2-123",
    });
  });

  const snapshot = await mc.sandboxSnapshots.fromId(
    "sn-01BX5ZZKBKACTAV9WEVGEMMVRY",
  );
  const sb = await mc.sandboxes.experimentalFromSnapshot(snapshot);
  expect(sb.sandboxId).toBe(V2_SANDBOX_ID);
});

test("experimentalGetExitSnapshot routes V1 Sandboxes to SandboxGetExitSnapshot", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetExitSnapshot", (req: any) => {
    expect(req.sandboxId).toBe(V1_SANDBOX_ID);
    expect(req.timeout).toBe(0);
    return { success: { imageId: "im-exit-snapshot-123" } };
  });

  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  const image = await sb.experimentalGetExitSnapshot({ timeoutMs: 0 });
  expect(image.imageId).toBe("im-exit-snapshot-123");
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot routes V2 Sandboxes to SandboxGetExitSnapshotV2", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetExitSnapshotV2", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    expect(req.timeout).toBe(0);
    return { success: { imageId: "im-exit-snapshot-123" } };
  });

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  const image = await sb.experimentalGetExitSnapshot({ timeoutMs: 0 });
  expect(image.imageId).toBe("im-exit-snapshot-123");
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot polls until the snapshot is ready", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetExitSnapshotV2", (req: any) => {
    expect(req.timeout).toBe(10);
    return { pending: {} };
  });
  mock.handleUnary("/SandboxGetExitSnapshotV2", (req: any) => {
    expect(req.timeout).toBe(10);
    return { success: { imageId: "im-exit-snapshot-123" } };
  });

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  const image = await sb.experimentalGetExitSnapshot();
  expect(image.imageId).toBe("im-exit-snapshot-123");
  mock.assertExhausted();
});

// A detach must fail the stdin write before it waits for the Sandbox's task,
// or a write to a Sandbox that is not yet scheduled would poll for the task
// until that wait times out.
test("stdin write after detach fails without an RPC", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  const writer = sb.stdin.getWriter();
  sb.detach();

  await expect(writer.write("hello")).rejects.toThrow(ClientClosedError);
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot works after detach", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetExitSnapshotV2", (req: any) => {
    expect(req.sandboxId).toBe(V2_SANDBOX_ID);
    return { success: { imageId: "im-exit-snapshot-123" } };
  });

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  sb.detach();

  const image = await sb.experimentalGetExitSnapshot({ timeoutMs: 0 });
  expect(image.imageId).toBe("im-exit-snapshot-123");
  mock.assertExhausted();
});

function handleSandboxGetStatus(
  mock: ReturnType<typeof createMockModalClients>["mockCpClient"],
  sandboxId: string,
  status: Partial<SandboxStatusProto>,
) {
  mock.handleUnary("/SandboxGetStatus", (req: any) => {
    expect(req.sandboxId).toBe(sandboxId);
    return SandboxGetStatusResponse.create({
      status: SandboxStatusProto.create(status),
    });
  });
}

test.each([V1_SANDBOX_ID, V2_SANDBOX_ID])(
  "status reports the Sandbox's lifecycle (%s)",
  async (sandboxId) => {
    const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

    handleSandboxGetStatus(mock, sandboxId, {
      state: SandboxStatus_State.STATE_READY,
      stateStr: "ready",
      since: new Date(1_700_000_000_000),
      isRunning: true,
    });
    handleSandboxGetStatus(mock, sandboxId, {
      state: SandboxStatus_State.STATE_TERMINATED,
      stateStr: "terminated",
      terminationReason:
        SandboxStatus_TerminationReason.TERMINATION_REASON_FAILED,
      terminationReasonStr: "failed",
      exitCode: 3,
      message: "boom",
      since: new Date(1_700_000_100_000),
      terminatedWithError: true,
    });

    const sb = await mc.sandboxes.fromId(sandboxId);

    let status = await sb.status();
    expect(status.state).toBe("ready");
    expect(status.stateName).toBe("ready");
    expect(status.isRunning).toBe(true);
    expect(status.terminationReason).toBeUndefined();
    expect(status.terminationReasonName).toBeUndefined();
    expect(status.exitCode).toBeUndefined();
    expect(status.deadline).toBeUndefined();
    expect(status.terminatedWithError).toBeUndefined();
    expect(status.since).toEqual(new Date(1_700_000_000_000));

    status = await sb.status();
    expect(status.state).toBe("terminated");
    expect(status.stateName).toBe("terminated");
    expect(status.terminationReason).toBe("failed");
    expect(status.terminationReasonName).toBe("failed");
    expect(status.exitCode).toBe(3);
    expect(status.message).toBe("boom");
    expect(status.terminatedWithError).toBe(true);

    // A terminal status never changes, so it isn't requested again.
    expect(await sb.status()).toEqual(status);
    mock.assertExhausted();
  },
);

test("status of a terminating Sandbox", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  handleSandboxGetStatus(mock, V2_SANDBOX_ID, {
    state: SandboxStatus_State.STATE_TERMINATING,
    stateStr: "terminating",
    since: new Date(1_700_000_000_000),
    deadline: new Date(1_700_000_030_000),
    isRunning: true,
  });

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  const status = await sb.status();
  expect(status.state).toBe("terminating");
  // The reason a Sandbox is terminating may not be reported yet.
  expect(status.terminationReason).toBe("unknown");
  expect(status.terminationReasonName).toBe("unknown");
  expect(status.deadline).toEqual(new Date(1_700_000_030_000));
  expect(status.terminatedWithError).toBeUndefined();
  mock.assertExhausted();
});

test("status of a Sandbox terminated for an unknown reason", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  handleSandboxGetStatus(mock, V2_SANDBOX_ID, {
    state: SandboxStatus_State.STATE_TERMINATED,
    stateStr: "terminated",
    terminationReason:
      SandboxStatus_TerminationReason.TERMINATION_REASON_UNSPECIFIED,
    since: new Date(1_700_000_000_000),
    terminatedWithError: true,
  });

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  const status = await sb.status();
  expect(status.terminationReason).toBe("unknown");
  expect(status.terminationReasonName).toBe("unknown");
  mock.assertExhausted();
});

// Enum values a later version of the API may add, which this SDK doesn't know.
const NEWER_STATE = 1000 as SandboxStatus_State;
const NEWER_REASON = 1000 as SandboxStatus_TerminationReason;

test.each([
  {
    name: "known fallbacks",
    stateFallbacks: [
      (NEWER_STATE + 1) as SandboxStatus_State,
      SandboxStatus_State.STATE_TERMINATED,
    ],
    reasonFallbacks: [
      SandboxStatus_TerminationReason.TERMINATION_REASON_PREEMPTED,
    ],
    wantState: "terminated",
    wantReason: "preempted",
    wantReasonName: "evicted",
  },
  {
    name: "no known reason fallback",
    stateFallbacks: [SandboxStatus_State.STATE_TERMINATED],
    reasonFallbacks: [],
    wantState: "terminated",
    wantReason: "unknown",
    wantReasonName: "evicted",
  },
  {
    // A termination reason is only reported for a state known to be terminating or terminated.
    name: "no known state fallback",
    stateFallbacks: [],
    reasonFallbacks: [],
    wantState: "unknown",
    wantReason: undefined,
    wantReasonName: undefined,
  },
])(
  "status reports values newer than the SDK ($name)",
  async ({
    stateFallbacks,
    reasonFallbacks,
    wantState,
    wantReason,
    wantReasonName,
  }) => {
    const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

    handleSandboxGetStatus(mock, V2_SANDBOX_ID, {
      state: NEWER_STATE,
      stateStr: "hibernated",
      stateFallbacks,
      terminationReason: NEWER_REASON,
      terminationReasonStr: "evicted",
      terminationReasonFallbacks: reasonFallbacks,
      since: new Date(1_700_000_000_000),
      terminatedWithError: true,
    });

    const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
    const status = await sb.status();
    expect(status.state).toBe(wantState);
    expect(status.terminationReason).toBe(wantReason);
    // The names hold the values as reported, so they can be displayed even if they're unknown.
    expect(status.stateName).toBe("hibernated");
    expect(status.terminationReasonName).toBe(wantReasonName);
    mock.assertExhausted();
  },
);

test("status works after detach", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  handleSandboxGetStatus(mock, V2_SANDBOX_ID, {
    state: SandboxStatus_State.STATE_READY,
    stateStr: "ready",
    isRunning: true,
  });

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  sb.detach();

  const status = await sb.status();
  expect(status.state).toBe("ready");
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot repeats long polls", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  for (let i = 0; i < 3; i++) {
    mock.handleUnary("/SandboxGetExitSnapshotV2", (req: any) => {
      expect(req.timeout).toBeGreaterThan(9);
      expect(req.timeout).toBeLessThanOrEqual(10);
      return { pending: {} };
    });
  }
  mock.handleUnary("/SandboxGetExitSnapshotV2", () => ({
    success: { imageId: "im-exit-snapshot-123" },
  }));

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  const image = await sb.experimentalGetExitSnapshot({ timeoutMs: 30_000 });
  expect(image.imageId).toBe("im-exit-snapshot-123");
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot enforces the aggregate deadline", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  for (let i = 0; i < 3; i++) {
    mock.handleUnary("/SandboxGetExitSnapshotV2", async (req: any) => {
      expect(req.timeout).toBeGreaterThanOrEqual(0);
      expect(req.timeout).toBeLessThanOrEqual(0.05);
      await new Promise((resolve) => setTimeout(resolve, req.timeout * 1000));
      return { pending: {} };
    });
  }

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  await expect(
    sb.experimentalGetExitSnapshot({ timeoutMs: 50 }),
  ).rejects.toThrow(TimeoutError);
});

test("experimentalGetExitSnapshot maps not-enabled to InvalidError", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetExitSnapshotV2", () => {
    throw new ClientError(
      "/modal.client.ModalClient/SandboxGetExitSnapshotV2",
      Status.INVALID_ARGUMENT,
      "Exit snapshot is not enabled for this sandbox",
    );
  });

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  await expect(
    sb.experimentalGetExitSnapshot({ timeoutMs: 0 }),
  ).rejects.toThrow(InvalidError);
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot maps a missing Sandbox to NotFoundError", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetExitSnapshotV2", () => {
    throw new ClientError(
      "/modal.client.ModalClient/SandboxGetExitSnapshotV2",
      Status.NOT_FOUND,
      "Sandbox not found",
    );
  });

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  await expect(
    sb.experimentalGetExitSnapshot({ timeoutMs: 0 }),
  ).rejects.toThrow(NotFoundError);
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot surfaces an internal error outcome", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetExitSnapshotV2", () => ({
    error: {
      errorCode: SandboxGetExitSnapshotResponse_ErrorCode.ERROR_CODE_INTERNAL,
      message: "malformed snapshot result",
    },
  }));

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  const err = await sb
    .experimentalGetExitSnapshot({ timeoutMs: 0 })
    .catch((e: unknown) => e);
  expect(err).toBeInstanceOf(ExecutionError);
  expect((err as Error).message).toBe("malformed snapshot result");
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot times out on an immediate check while pending", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetExitSnapshotV2", (req: any) => {
    expect(req.timeout).toBe(0);
    return { pending: {} };
  });

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  await expect(
    sb.experimentalGetExitSnapshot({ timeoutMs: 0 }),
  ).rejects.toThrow(TimeoutError);
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot maps a failed snapshot to SnapshotCreationError", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetExitSnapshotV2", () => ({
    error: {
      errorCode: SandboxGetExitSnapshotResponse_ErrorCode.ERROR_CODE_TIMEOUT,
      message: "no exit snapshot",
    },
  }));

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  await expect(
    sb.experimentalGetExitSnapshot({ timeoutMs: 0 }),
  ).rejects.toThrow(SnapshotCreationError);
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot rejects a negative timeout", async () => {
  const { mockClient: mc } = createMockModalClients();

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  await expect(
    sb.experimentalGetExitSnapshot({ timeoutMs: -1 }),
  ).rejects.toThrow(InvalidError);
});

test("experimentalGetExitSnapshot absorbs transient poll failures", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  for (const code of [Status.UNAVAILABLE, Status.INTERNAL]) {
    mock.handleUnary("/SandboxGetExitSnapshotV2", () => {
      throw new ClientError(
        "/modal.client.ModalClient/SandboxGetExitSnapshotV2",
        code,
        "server hiccup",
      );
    });
  }
  mock.handleUnary("/SandboxGetExitSnapshotV2", () => ({
    success: { imageId: "im-exit-snapshot-123" },
  }));

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  const image = await sb.experimentalGetExitSnapshot();
  expect(image.imageId).toBe("im-exit-snapshot-123");
  // Transient failures below the consecutive limit are absorbed by re-polling.
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot surfaces repeated poll failures", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  for (let i = 0; i < 3; i++) {
    mock.handleUnary("/SandboxGetExitSnapshotV2", () => {
      throw new ClientError(
        "/modal.client.ModalClient/SandboxGetExitSnapshotV2",
        Status.UNAVAILABLE,
        "server restarting",
      );
    });
  }

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  const err = await sb.experimentalGetExitSnapshot().catch((e: unknown) => e);
  expect(err).toBeInstanceOf(ClientError);
  expect((err as ClientError).code).toBe(Status.UNAVAILABLE);
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot maps a poll failure after the deadline to TimeoutError", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  for (let i = 0; i < 2; i++) {
    mock.handleUnary("/SandboxGetExitSnapshotV2", () => {
      throw new ClientError(
        "/modal.client.ModalClient/SandboxGetExitSnapshotV2",
        Status.UNAVAILABLE,
        "server restarting",
      );
    });
  }

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  // Once the caller's own budget is gone, a failed poll is a caller timeout.
  await expect(
    sb.experimentalGetExitSnapshot({ timeoutMs: 50 }),
  ).rejects.toThrow(TimeoutError);
  mock.assertExhausted();
});

test("experimentalGetExitSnapshot surfaces a rate limit without a retry policy", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/SandboxGetExitSnapshotV2", () => {
    throw new ClientError(
      "/modal.client.ModalClient/SandboxGetExitSnapshotV2",
      Status.RESOURCE_EXHAUSTED,
      "rate limit exceeded",
    );
  });

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  const err = await sb.experimentalGetExitSnapshot().catch((e: unknown) => e);
  expect(err).toBeInstanceOf(ClientError);
  expect((err as ClientError).code).toBe(Status.RESOURCE_EXHAUSTED);
  mock.assertExhausted();
});

test("buildSandboxCreateRequestProto supports an outbound policy", async () => {
  const secret = new Secret("st-1", "my-secret");
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    experimentalOutboundPolicy: new ExperimentalOutboundPolicy()
      .withHeaderReplacement({
        domain: "api.example.com",
        secret,
        headers: { Authorization: "Bearer $API_KEY" },
      })
      .withHeaderReplacement({
        domain: "*.example.com",
        headers: { "X-Static": "plain" },
      }),
  });

  const replacements =
    req.definition?.experimentalOutboundPolicy?.headerReplacements ?? [];
  expect(replacements).toHaveLength(2);
  expect(replacements[0].domain).toBe("api.example.com");
  expect(replacements[0].secretId).toBe("st-1");
  expect(replacements[0].headers).toEqual({ Authorization: "Bearer $API_KEY" });
  expect(replacements[1].domain).toBe("*.example.com");
  expect(replacements[1].secretId).toBe("");
  expect(replacements[1].headers).toEqual({ "X-Static": "plain" });
});

test("buildSandboxCreateRequestProto rejects outboundPolicy with blockNetwork", async () => {
  const outboundPolicy = new ExperimentalOutboundPolicy().withHeaderReplacement(
    {
      domain: "example.com",
      headers: { a: "b" },
    },
  );
  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      blockNetwork: true,
      experimentalOutboundPolicy: outboundPolicy,
    }),
  ).rejects.toThrow(
    "experimentalOutboundPolicy cannot be used when blockNetwork is enabled",
  );
});

test("buildSandboxCreateRequestProto rejects outboundPolicy with outboundDomainAllowlist", async () => {
  const outboundPolicy = new ExperimentalOutboundPolicy().withHeaderReplacement(
    {
      domain: "example.com",
      headers: { a: "b" },
    },
  );
  await expect(
    buildSandboxCreateRequestProto("app-123", "img-456", {
      outboundDomainAllowlist: ["example.com"],
      experimentalOutboundPolicy: outboundPolicy,
    }),
  ).rejects.toThrow(
    "experimentalOutboundPolicy cannot be used with outboundDomainAllowlist",
  );
});

test("buildSandboxCreateRequestProto allows outboundPolicy with CIDR-only allowlist", async () => {
  const outboundPolicy = new ExperimentalOutboundPolicy().withHeaderReplacement(
    {
      domain: "example.com",
      headers: { a: "b" },
    },
  );
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {
    outboundCidrAllowlist: ["10.0.0.0/8"],
    experimentalOutboundPolicy: outboundPolicy,
  });
  expect(req.definition?.experimentalOutboundPolicy).toBeDefined();
});

test("buildSandboxCreateRequestProto leaves outboundPolicy unset when absent", async () => {
  const req = await buildSandboxCreateRequestProto("app-123", "img-456", {});
  expect(req.definition?.experimentalOutboundPolicy).toBeUndefined();
});

test("create sends the outbound policy in the definition", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/AppGetOrCreate", (): AppGetOrCreateResponse => {
    return AppGetOrCreateResponse.create({ appId: "ap-1234" });
  });
  mock.handleUnary("/EnvironmentGetOrCreate", () => {
    return {
      environmentId: "en-main-123",
      metadata: {
        name: "main",
        settings: {
          imageBuilderVersion: "2025.06",
          webhookSuffix: "modal.run",
        },
      },
    };
  });
  mock.handleUnary("/ImageGetOrCreate", (): ImageGetOrCreateResponse => {
    return {
      imageId: "im-123",
      result: {
        status: GenericResult_GenericStatus.GENERIC_STATUS_SUCCESS,
        exception: "",
        exitcode: 0,
        traceback: "",
        serializedTb: new Uint8Array(0),
        tbLineCache: new Uint8Array(0),
        propagationReason: "",
      },
      metadata: undefined,
    };
  });
  mock.handleUnary("/SandboxCreateV2", (req: any) => {
    const replacements =
      req.definition?.experimentalOutboundPolicy?.headerReplacements ?? [];
    expect(replacements).toHaveLength(1);
    expect(replacements[0].domain).toBe("api.example.com");
    expect(replacements[0].secretId).toBe("st-1");
    expect(replacements[0].headers).toEqual({
      Authorization: "Bearer $API_KEY",
    });
    return {
      sandboxId: "sb-1234",
      taskId: "ta-1234",
      tunnels: [],
      metadata: { result: undefined, appId: "app-123" },
    };
  });

  const app = await mc.apps.fromName("libmodal-test", {
    createIfMissing: true,
  });
  const image = mc.images.fromRegistry("alpine:3.21");

  const sb = await mc.sandboxes.create(app, image, {
    experimentalOutboundPolicy:
      new ExperimentalOutboundPolicy().withHeaderReplacement({
        domain: "api.example.com",
        secret: new Secret("st-1", "my-secret"),
        headers: { Authorization: "Bearer $API_KEY" },
      }),
  });
  expect(sb.sandboxId).toEqual("sb-1234");

  mock.assertExhausted();
});

test.each([
  [V1_SANDBOX_ID, "/SandboxSetOutboundPolicy"],
  [V2_SANDBOX_ID, "/SandboxSetOutboundPolicyV2"],
])(
  "setOutboundPolicy on %s sends %s",
  async (sandboxId: string, rpc: string) => {
    const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
    let request: SandboxSetOutboundPolicyRequest | undefined;
    mock.handleUnary(rpc, (req: any) => {
      request = req;
      return {};
    });

    const sb = await mc.sandboxes.fromId(sandboxId);
    await sb.setOutboundPolicy(
      new OutboundPolicy({
        allowTlsDecryption: true,
        routes: [
          OutboundRoute.https({
            domains: ["api.example.com"],
            headerReplacements: [
              {
                secret: new Secret("st-1", "my-secret"),
                headers: { Authorization: "Bearer $API_KEY" },
              },
            ],
          }),
          OutboundRoute.ip({ cidrs: ["203.0.113.0/24"] }),
          OutboundRoute.any().block(),
        ],
      }),
    );

    mock.assertExhausted();
    expect(request?.sandboxId).toBe(sandboxId);
    expect(request?.outboundPolicy?.tlsDecryption?.allowed).toBe(true);
    const [https, ip, any] = request?.outboundPolicy?.routes ?? [];
    expect(https.https?.domains).toEqual(["api.example.com"]);
    const replacements = https.https?.headerReplacements ?? [];
    expect(replacements).toHaveLength(1);
    expect(replacements[0].secretId).toBe("st-1");
    expect(replacements[0].headers).toEqual({
      Authorization: "Bearer $API_KEY",
    });
    expect(ip.ip?.cidrs).toEqual(["203.0.113.0/24"]);
    expect(any.any?.redirect?.block).toBeDefined();
  },
);

test("setOutboundPolicy sends fromObject secret values on V2", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  let request: SandboxSetOutboundPolicyRequest | undefined;
  mock.handleUnary("/SandboxSetOutboundPolicyV2", (req: any) => {
    request = req;
    return {};
  });

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  const local = await mc.secrets.fromObject({ API_KEY: "local-key" });
  await sb.setOutboundPolicy(
    new OutboundPolicy({
      allowTlsDecryption: true,
      routes: [
        OutboundRoute.https({
          domains: ["api.example.com"],
          headerReplacements: [
            { secret: local, headers: { Authorization: "Bearer $API_KEY" } },
          ],
        }),
        OutboundRoute.any().block(),
      ],
    }),
  );

  mock.assertExhausted();
  const replacement =
    request?.outboundPolicy?.routes[0].https?.headerReplacements[0];
  expect(replacement?.ephemeralSecretRef).toBe("0");
  expect(request?.outboundPolicyEphemeralSecrets).toEqual({
    "0": { contents: { API_KEY: "local-key" } },
  });
});

test("setOutboundPolicy rejects fromObject secrets on V1", async () => {
  const { mockClient: mc } = createMockModalClients();
  const sb = await mc.sandboxes.fromId(V1_SANDBOX_ID);
  const local = await mc.secrets.fromObject({ API_KEY: "local-key" });
  await expect(
    sb.setOutboundPolicy(
      new OutboundPolicy({
        allowTlsDecryption: true,
        routes: [
          OutboundRoute.https({
            domains: ["api.example.com"],
            headerReplacements: [
              { secret: local, headers: { Authorization: "Bearer $API_KEY" } },
            ],
          }),
          OutboundRoute.any().block(),
        ],
      }),
    ),
  ).rejects.toThrow("or when the `sandbox_v2` setting is turned off");
});

test("setOutboundPolicy waits for a Sandbox that is still starting", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  mock.handleUnary("/SandboxSetOutboundPolicyV2", () => {
    throw new ClientError(
      "/modal.client.ModalClient/SandboxSetOutboundPolicyV2",
      Status.UNAVAILABLE,
      "the Sandbox is still starting",
    );
  });
  mock.handleUnary("/SandboxSetOutboundPolicyV2", () => ({}));

  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
  await sb.setOutboundPolicy(
    new OutboundPolicy({ routes: [OutboundRoute.any().block()] }),
  );
  mock.assertExhausted();
});

test.each([Status.INTERNAL, Status.UNKNOWN, Status.DEADLINE_EXCEEDED])(
  "setOutboundPolicy surfaces %s on a running Sandbox without waiting",
  async (code: Status) => {
    const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
    mock.handleUnary("/SandboxSetOutboundPolicyV2", () => {
      throw new ClientError(
        "/modal.client.ModalClient/SandboxSetOutboundPolicyV2",
        code,
        "failed",
      );
    });

    const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);
    const err = await sb
      .setOutboundPolicy(new OutboundPolicy({ routes: [OutboundRoute.any()] }))
      .catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ClientError);
    expect((err as ClientError).code).toBe(code);
    mock.assertExhausted();
  },
);

test("setOutboundPolicy rejects an invalid policy without calling Modal", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  const sb = await mc.sandboxes.fromId(V2_SANDBOX_ID);

  await expect(
    sb.setOutboundPolicy(
      new OutboundPolicy({
        routes: [
          OutboundRoute.https({ domains: ["example.com"] }),
          OutboundRoute.any(),
        ],
      }),
    ),
  ).rejects.toThrow(InvalidError);
  mock.assertExhausted();
});

test("experimentalUpdateOutboundPolicy sends correct request via mocked command router", async () => {
  const { mockClient: mc } = createMockModalClients();
  const sb = new Sandbox(
    newSandboxImpl(mc, V2_SANDBOX_ID, {
      taskId: "ta-v2-123",
    }),
  );

  const setExperimentalOutboundPolicy = vi.fn().mockResolvedValue(undefined);
  const connect = vi
    .spyOn(TaskCommandRouterClientImpl, "connect")
    .mockResolvedValue({
      setExperimentalOutboundPolicy,
      close: vi.fn(),
    } as unknown as TaskCommandRouterClientImpl);
  onTestFinished(() => connect.mockRestore());

  // eslint-disable-next-line @typescript-eslint/no-deprecated -- tests the deprecated method
  await sb.experimentalUpdateOutboundPolicy(
    new ExperimentalOutboundPolicy().withHeaderReplacement({
      domain: "api.example.com",
      secret: new Secret("st-1", "my-secret"),
      headers: { Authorization: "Bearer $API_KEY" },
    }),
  );

  expect(setExperimentalOutboundPolicy).toHaveBeenCalledTimes(1);
  const request = setExperimentalOutboundPolicy.mock
    .calls[0][0] as TaskSetExperimentalOutboundPolicyRequest;
  expect(request.taskId).toBe("ta-v2-123");
  const replacements =
    request.experimentalOutboundPolicy?.headerReplacements ?? [];
  expect(replacements).toHaveLength(1);
  expect(replacements[0].domain).toBe("api.example.com");
  expect(replacements[0].secretId).toBe("st-1");
  expect(replacements[0].headers).toEqual({ Authorization: "Bearer $API_KEY" });
});

test.each(
  [V1_SANDBOX_ID, V2_SANDBOX_ID].flatMap((id) =>
    [
      "create",
      "create-fallback",
      "name",
      "list",
      "restore",
      "lazy",
      "lazy-error",
    ].map((path) => ({ id, path })),
  ),
)("logs reuse impl metadata for $id via $path", async ({ id, path }) => {
  vi.stubEnv("MODAL_SANDBOX_V2", "0");
  onTestFinished(() => {
    vi.unstubAllEnvs();
  });
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
  const v2 = id === V2_SANDBOX_ID;
  mc.profile.sandboxV2 = v2;
  const suffix = v2 ? "V2" : "";
  const metadata = SandboxHandleMetadata.create({
    appId: "ap-known",
    result: { status: GenericResult_GenericStatus.GENERIC_STATUS_TERMINATED },
  });
  const fallback = path.startsWith("lazy") || (path === "restore" && !v2);
  let sb: Sandbox | undefined;
  if (path.startsWith("create")) {
    const response = {
      sandboxId: id,
      metadata: path === "create-fallback" ? undefined : metadata,
    };
    mock.handleUnary("/SandboxCreate" + suffix, () =>
      v2
        ? SandboxCreateV2Response.create(response)
        : SandboxCreateResponse.create(response),
    );
    if (!v2) {
      mock.handleUnary("/SandboxGetTaskId", () =>
        SandboxGetTaskIdResponse.create({ taskId: "ta-known" }),
      );
    }
    const app = new App("ap-create");
    const image = new Image(mc, "im-known", "");
    sb = await mc.sandboxes.create(app, image);
  } else if (path === "list") {
    if (v2) {
      mock.handleUnary("/SandboxListPage", () =>
        SandboxListPageResponse.create({
          sandboxes: [{ sandbox: { id, metadata } }],
        }),
      );
    } else {
      mock.handleUnary("/SandboxList", () =>
        SandboxListResponse.create({ sandboxes: [{ id, metadata }] }),
      );
    }
    const sandboxes = mc.sandboxes.list({ appId: "ap-known" });
    for await (const sandbox of sandboxes) {
      sb = sandbox;
      break;
    }
  } else if (path === "restore") {
    mock.handleUnary("/SandboxRestore" + suffix, () =>
      v2
        ? SandboxRestoreV2Response.create({ sandboxId: id, metadata })
        : SandboxRestoreResponse.create({ sandboxId: id }),
    );
    if (!v2) {
      mock.handleUnary("/SandboxGetTaskId", () =>
        SandboxGetTaskIdResponse.create({ taskId: "ta-known" }),
      );
    }
    sb = await mc.sandboxes.experimentalFromSnapshot(
      new SandboxSnapshot(mc, "sn-01BX5ZZKBKACTAV9WEVGEMMVRY", { isV2: v2 }),
    );
  } else {
    const nameMetadata = fallback ? undefined : metadata;
    if (v2) {
      mock.handleUnary("/SandboxGetByName", () => ({
        sandbox: { sandbox: { id, metadata: nameMetadata } },
      }));
    } else {
      mock.handleUnary("/SandboxGetFromName", () =>
        SandboxGetFromNameResponse.create({
          sandboxId: id,
          metadata: nameMetadata,
        }),
      );
    }
    sb = await mc.sandboxes.fromName("libmodal-test", "sandbox");
  }
  if (!sb) throw new Error("No Sandbox returned");
  if (fallback) {
    mock.handleUnary("/SandboxWait" + suffix, (req: any) => {
      expect(req.timeout).toBe(0);
      if (path === "lazy-error") {
        throw new ClientError(
          "/SandboxWait" + suffix,
          Status.NOT_FOUND,
          "missing",
        );
      }
      return SandboxWaitResponse.create({ metadata });
    });
  } else if (path !== "create-fallback") {
    expect(await sb.poll()).toBe(137);
    expect(await sb.wait()).toBe(137);
  }
  if (path === "lazy-error") {
    await expect(
      sb.logs.tail({ entries: 1 })[Symbol.asyncIterator]().next(),
    ).rejects.toMatchObject({
      code: Status.NOT_FOUND,
    });
  } else {
    if (v2 || (!path.startsWith("create") && path !== "restore")) {
      mock.handleUnary("/SandboxGetTaskId" + suffix, () =>
        SandboxGetTaskIdResponse.create({ taskId: "ta-known" }),
      );
    }
    mock.handleUnary("/AppFetchLogs", (req: any) => {
      expect(req.appId).toBe(
        path === "create-fallback" ? "ap-create" : "ap-known",
      );
      return AppFetchLogsResponse.create({
        batches: [
          {
            taskId: "ta-known",
            items: [{ data: "known log\n", timestamp: Date.now() / 1000 }],
          },
        ],
      });
    });
    const entries = [];
    for await (const entry of sb.logs.tail({ entries: 1 }))
      entries.push(entry.message);
    expect(entries).toEqual(["known log\n"]);
    if (fallback) expect(await sb.poll()).toBe(137);
  }
  mock.assertExhausted();
});

test.each([V1_SANDBOX_ID, V2_SANDBOX_ID])(
  "fromId defers NOT_FOUND until poll for %s",
  async (sandboxId) => {
    const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
    const rpc = sandboxId === V1_SANDBOX_ID ? "/SandboxWait" : "/SandboxWaitV2";
    mock.handleUnary(rpc, (req: any) => {
      expect(req.sandboxId).toBe(sandboxId);
      expect(req.timeout).toBe(0);
      throw new ClientError(rpc, Status.NOT_FOUND, "unknown sandbox");
    });
    const sb = await mc.sandboxes.fromId(sandboxId);
    await expect(sb.poll()).rejects.toMatchObject({
      code: Status.NOT_FOUND,
    });
    mock.assertExhausted();
  },
);

test.each([V1_SANDBOX_ID, V2_SANDBOX_ID])(
  "fromId then poll makes one RPC and caches terminal metadata for %s",
  async (sandboxId) => {
    const { mockClient: mc, mockCpClient: mock } = createMockModalClients();
    const rpc = sandboxId === V1_SANDBOX_ID ? "/SandboxWait" : "/SandboxWaitV2";
    let calls = 0;
    mock.handleUnary(rpc, () => {
      calls++;
      return {
        metadata: {
          appId: "ap-lookup",
          result: {
            status: GenericResult_GenericStatus.GENERIC_STATUS_TERMINATED,
          },
        },
      };
    });
    const sb = await mc.sandboxes.fromId(sandboxId);
    expect(calls).toBe(0);
    expect(await sb.poll()).toBe(137);
    expect(calls).toBe(1);
    expect(await sb.wait()).toBe(137);
    mock.assertExhausted();
  },
);
