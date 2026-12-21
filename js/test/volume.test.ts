import { tc } from "../test-support/test-client";
import { expect, onTestFinished, test } from "vitest";
import { createMockModalClients } from "../test-support/grpc_mock";
import { InvalidError, NotFoundError } from "../src/errors";
import { volumeToMountProto } from "../src/volume";
import { ClientError, Status } from "nice-grpc";
import {
  FileEntry_FileType,
  ObjectCreationType,
  VolumeFsVersion,
} from "../proto/modal_proto/api";
import { ModalClient, Volume } from "modal";

test("client.volumes.fromName", async () => {
  const volume = await tc.volumes.fromName("libmodal-test-volume", {
    createIfMissing: true,
  });
  expect(volume.volumeId).toMatch(/^vo-/);
  expect(volume.name).toBe("libmodal-test-volume");

  const promise = tc.volumes.fromName("missing-volume");
  await expect(promise).rejects.toThrow(/Volume 'missing-volume' not found/);
});

test("client.volumes.fromName version: v2 with create if missing", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/VolumeGetOrCreate", (req: any) => {
    expect(req).toMatchObject({
      version: VolumeFsVersion.VOLUME_FS_VERSION_V2,
      objectCreationType:
        ObjectCreationType.OBJECT_CREATION_TYPE_CREATE_IF_MISSING,
    });
    return {
      volumeId: "vo-v2",
      metadata: { version: VolumeFsVersion.VOLUME_FS_VERSION_V2 },
    };
  });

  const volume = await mc.volumes.fromName("test-volume", {
    version: 2,
    createIfMissing: true,
  });
  expect(volume.volumeId).toBe("vo-v2");
  mock.assertExhausted();
});

test("client.volumes.fromName version: mismatched response", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/VolumeGetOrCreate", (req: any) => {
    expect(req.version).toBe(VolumeFsVersion.VOLUME_FS_VERSION_V2);
    return {
      volumeId: "vo-v1",
      metadata: { version: VolumeFsVersion.VOLUME_FS_VERSION_V1 },
    };
  });

  const error = await mc.volumes.fromName("test-volume", { version: 2 }).then(
    () => undefined,
    (err: unknown) => err,
  );
  expect(error).toBeInstanceOf(InvalidError);
  expect(error).toHaveProperty(
    "message",
    "Volume 'test-volume' exists but has version v1, not v2 as requested. " +
      "To access this Volume, either omit the version parameter or use the correct version.",
  );
  mock.assertExhausted();
});

test("client.volumes.fromName version: v1 accepts unspecified response", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/VolumeGetOrCreate", (req: any) => {
    expect(req.version).toBe(VolumeFsVersion.VOLUME_FS_VERSION_V1);
    return {
      volumeId: "vo-v1",
      metadata: { version: VolumeFsVersion.VOLUME_FS_VERSION_UNSPECIFIED },
    };
  });

  const volume = await mc.volumes.fromName("test-volume", { version: 1 });
  expect(volume.volumeId).toBe("vo-v1");
  mock.assertExhausted();
});

test("client.volumes.fromName version: v2 accepts matching response", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/VolumeGetOrCreate", (req: any) => {
    expect(req.version).toBe(VolumeFsVersion.VOLUME_FS_VERSION_V2);
    return {
      volumeId: "vo-v2",
      metadata: { version: VolumeFsVersion.VOLUME_FS_VERSION_V2 },
    };
  });

  const volume = await mc.volumes.fromName("test-volume", { version: 2 });
  expect(volume.volumeId).toBe("vo-v2");
  mock.assertExhausted();
});

test("client.volumes.fromName version: invalid version makes no RPC", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  const error = await mc.volumes
    .fromName("test-volume", { version: 3 as any })
    .then(
      () => undefined,
      (err: unknown) => err,
    );
  expect(error).toBeInstanceOf(InvalidError);
  expect(error).toHaveProperty(
    "message",
    "VolumeFS version must be either 1 or 2",
  );
  mock.assertExhausted();
});

test("client.volumes.fromName version: omitted accepts any response", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/VolumeGetOrCreate", (req: any) => {
    expect(req.version).toBe(VolumeFsVersion.VOLUME_FS_VERSION_UNSPECIFIED);
    return {
      volumeId: "vo-v2",
      metadata: { version: VolumeFsVersion.VOLUME_FS_VERSION_V2 },
    };
  });

  const volume = await mc.volumes.fromName("test-volume");
  expect(volume.volumeId).toBe("vo-v2");
  mock.assertExhausted();
});

test("Volume.withMountOptions", async () => {
  const volume = await tc.volumes.fromName("libmodal-test-volume", {
    createIfMissing: true,
  });

  const mount = volume.withMountOptions({
    readOnly: true,
    subPath: "/items",
  });
  expect(mount.volumeId).toBe(volume.volumeId);

  const mountProto = volumeToMountProto("/mnt", mount);
  expect(mountProto.readOnly).toBe(true);
  expect(mountProto.subPath).toBe("/items");

  const unconfiguredProto = volumeToMountProto("/mnt", volume);
  expect(unconfiguredProto.readOnly).toBe(false);
  expect(unconfiguredProto.subPath).toBeUndefined();
});

test("Volume.withMountOptions stacks", async () => {
  const volume = await tc.volumes.fromName("libmodal-test-volume", {
    createIfMissing: true,
  });

  const configured = volume.withMountOptions({
    readOnly: true,
    subPath: "/nested",
  });

  // Setting only subPath preserves readOnly from the previous call.
  const withNewSubPath = configured.withMountOptions({ subPath: "/other" });
  const newSubPathProto = volumeToMountProto("/mnt", withNewSubPath);
  expect(newSubPathProto.readOnly).toBe(true);
  expect(newSubPathProto.subPath).toBe("/other");

  // Setting only readOnly preserves subPath from the previous call.
  const withReadOnlyDisabled = configured.withMountOptions({ readOnly: false });
  const readOnlyDisabledProto = volumeToMountProto(
    "/mnt",
    withReadOnlyDisabled,
  );
  expect(readOnlyDisabledProto.readOnly).toBe(false);
  expect(readOnlyDisabledProto.subPath).toBe("/nested");

  // subPath "/" is normalized to undefined (mount the whole volume).
  const withClearedSubPath = configured.withMountOptions({ subPath: "/" });
  const clearedSubPathProto = volumeToMountProto("/mnt", withClearedSubPath);
  expect(clearedSubPathProto.readOnly).toBe(true);
  expect(clearedSubPathProto.subPath).toBeUndefined();
});

test("VolumeEphemeral", async () => {
  const volume = await tc.volumes.ephemeral();
  onTestFinished(() => volume.closeEphemeral());

  expect(volume.name).toBeUndefined();
  expect(volume.volumeId).toMatch(/^vo-/);
  const readOnlyVolume = volume.withMountOptions({ readOnly: true });
  expect(volumeToMountProto("/mnt", readOnlyVolume).readOnly).toBe(true);
});

test("VolumeDelete success", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/VolumeGetOrCreate", () => ({
    volumeId: "vo-test-123",
    metadata: { name: "test-volume" },
  }));

  mock.handleUnary("/VolumeDelete", (req: any) => {
    expect(req.volumeId).toBe("vo-test-123");
    return {};
  });

  await mc.volumes.delete("test-volume");
  mock.assertExhausted();
});

test("VolumeDelete with allowMissing=true", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/VolumeGetOrCreate", () => {
    throw new NotFoundError("Volume 'missing' not found");
  });

  await mc.volumes.delete("missing", { allowMissing: true });
  mock.assertExhausted();
});

test("VolumeDelete with allowMissing=true when delete RPC returns NOT_FOUND", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  // fromName succeeds — volume exists at lookup time
  mock.handleUnary("/VolumeGetOrCreate", () => ({
    volumeId: "vo-test-123",
    metadata: { name: "test-volume" },
  }));

  // volumeDelete fails — volume was deleted between lookup and delete
  mock.handleUnary("/VolumeDelete", () => {
    throw new ClientError(
      "/modal.client.ModalClient/VolumeDelete",
      Status.NOT_FOUND,
      "No Volume with ID 'vo-test-123' found",
    );
  });

  // With allowMissing=true, this should succeed silently
  await mc.volumes.delete("test-volume", { allowMissing: true });
  mock.assertExhausted();
});

test("VolumeDelete with allowMissing=false throws", async () => {
  const { mockClient: mc, mockCpClient: mock } = createMockModalClients();

  mock.handleUnary("/VolumeGetOrCreate", () => {
    throw new NotFoundError("Volume 'missing' not found");
  });

  await expect(
    mc.volumes.delete("missing", { allowMissing: false }),
  ).rejects.toThrow(NotFoundError);
});

type ListCall = { rpc: string; req: any; signal?: AbortSignal };

function listingClient(
  version: VolumeFsVersion,
  batches: any[],
  error?: unknown,
): { client: ModalClient; calls: ListCall[] } {
  const calls: ListCall[] = [];
  const list = (rpc: string) =>
    async function* (req: any, options?: { signal?: AbortSignal }) {
      calls.push({ rpc, req, signal: options?.signal });
      for (const entries of batches) yield { entries };
      if (error) throw error;
    };
  const client = new ModalClient({
    cpClient: {
      volumeGetOrCreate: () =>
        Promise.resolve({ volumeId: "vo-123", metadata: { version } }),
      volumeListFiles: list("VolumeListFiles"),
      volumeListFiles2: list("VolumeListFiles2"),
    } as any,
    tokenId: "test-token-id",
    tokenSecret: "test-token-secret",
  });
  return { client, calls };
}

const notFound = new ClientError(
  "/modal.client.ModalClient/VolumeListFiles2",
  Status.NOT_FOUND,
  "path not found",
);

test.each([
  [VolumeFsVersion.VOLUME_FS_VERSION_V1, "VolumeListFiles"],
  [VolumeFsVersion.VOLUME_FS_VERSION_UNSPECIFIED, "VolumeListFiles"],
  [VolumeFsVersion.VOLUME_FS_VERSION_V2, "VolumeListFiles2"],
])("Volume.listDir version %s calls %s", async (version, rpc) => {
  const { client, calls } = listingClient(version, [
    [
      { path: "a/b", type: FileEntry_FileType.DIRECTORY, mtime: 10, size: 0 },
      { path: "a/c.json", type: FileEntry_FileType.FILE, mtime: 20, size: 7 },
    ],
    [
      { path: "a/l", type: FileEntry_FileType.SYMLINK, mtime: 0, size: 0 },
      { path: "a/f", type: FileEntry_FileType.FIFO, mtime: 0, size: 0 },
      { path: "a/s", type: FileEntry_FileType.SOCKET, mtime: 0, size: 0 },
      { path: "a/u", type: FileEntry_FileType.UNSPECIFIED, mtime: 0, size: 0 },
      { path: "a/x", type: 99, mtime: 0, size: 0 },
    ],
  ]);
  const volume = await client.volumes.fromName("v");

  const entries = await volume
    .withMountOptions({ readOnly: true })
    .listDir("a", { recursive: true });

  expect(calls.map((c) => [c.rpc, c.req])).toEqual([
    [rpc, { volumeId: "vo-123", path: "a", recursive: true }],
  ]);
  expect(entries.slice(0, 2)).toEqual([
    { path: "a/b", type: "directory", mtime: new Date(10_000), size: 0 },
    { path: "a/c.json", type: "file", mtime: new Date(20_000), size: 7 },
  ]);
  expect(entries.slice(2).map((e) => e.type)).toEqual([
    "symlink",
    "fifo",
    "socket",
    "unspecified",
    "unspecified",
  ]);

  await volume.listDir("a");
  expect(calls[1].req.recursive).toBe(false);
});

test("Volume.iterDir aborts the call when the caller stops early", async () => {
  const { client, calls } = listingClient(
    VolumeFsVersion.VOLUME_FS_VERSION_V2,
    [
      [{ path: "a", type: FileEntry_FileType.FILE, mtime: 0, size: 0 }],
      [{ path: "b", type: FileEntry_FileType.FILE, mtime: 0, size: 0 }],
    ],
  );
  const volume = await client.volumes.fromName("v");

  const seen: string[] = [];
  for await (const entry of volume.iterDir("")) {
    seen.push(entry.path);
    break;
  }

  expect(seen).toEqual(["a"]);
  expect(calls[0].signal?.aborted).toBe(true);
});

test("Volume.listDir errors", async () => {
  const entry = { path: "a", type: FileEntry_FileType.FILE, mtime: 0, size: 0 };
  const v2 = VolumeFsVersion.VOLUME_FS_VERSION_V2;

  const missing = listingClient(v2, [], notFound);
  const volume = await missing.client.volumes.fromName("v");
  await expect(volume.listDir("nope")).rejects.toThrow(NotFoundError);

  const partial = listingClient(v2, [[entry]], new Error("stream broke"));
  await expect(
    (await partial.client.volumes.fromName("v")).listDir("a"),
  ).rejects.toThrow("stream broke");

  await expect(volume.listDir("a/*")).rejects.toThrow(InvalidError);
  await expect(new Volume("vo-123").listDir("a")).rejects.toThrow(InvalidError);
  expect(missing.calls).toHaveLength(1);
});

function removingClient(
  version: VolumeFsVersion,
  error?: unknown,
): { client: ModalClient; calls: { rpc: string; req: any }[] } {
  const calls: { rpc: string; req: any }[] = [];
  const remove = (rpc: string) => (req: any) => {
    calls.push({ rpc, req });
    return error ? Promise.reject(error) : Promise.resolve({});
  };
  const client = new ModalClient({
    cpClient: {
      volumeGetOrCreate: () =>
        Promise.resolve({ volumeId: "vo-123", metadata: { version } }),
      volumeRemoveFile: remove("VolumeRemoveFile"),
      volumeRemoveFile2: remove("VolumeRemoveFile2"),
    } as any,
    tokenId: "test-token-id",
    tokenSecret: "test-token-secret",
  });
  return { client, calls };
}

test.each([
  [VolumeFsVersion.VOLUME_FS_VERSION_V1, "VolumeRemoveFile"],
  [VolumeFsVersion.VOLUME_FS_VERSION_UNSPECIFIED, "VolumeRemoveFile"],
  [VolumeFsVersion.VOLUME_FS_VERSION_V2, "VolumeRemoveFile2"],
])("Volume.removeFile version %s calls %s", async (version, rpc) => {
  const { client, calls } = removingClient(version);
  const volume = await client.volumes.fromName("v");

  await volume.removeFile("a/b.json");
  await volume.withMountOptions({ subPath: "/s" }).removeFile("a", {
    recursive: true,
  });

  expect(calls).toEqual([
    { rpc, req: { volumeId: "vo-123", path: "a/b.json", recursive: false } },
    { rpc, req: { volumeId: "vo-123", path: "a", recursive: true } },
  ]);
});

test("Volume.removeFile errors", async () => {
  const v2 = VolumeFsVersion.VOLUME_FS_VERSION_V2;

  const missing = removingClient(v2, notFound);
  await expect(
    (await missing.client.volumes.fromName("v")).removeFile("nope"),
  ).rejects.toThrow(NotFoundError);

  const broken = removingClient(v2, new Error("rpc broke"));
  await expect(
    (await broken.client.volumes.fromName("v")).removeFile("a"),
  ).rejects.toThrow("rpc broke");

  const ok = removingClient(v2);
  const volume = await ok.client.volumes.fromName("v");
  await expect(
    volume.withMountOptions({ readOnly: true }).removeFile("a"),
  ).rejects.toThrow(InvalidError);
  await expect(new Volume("vo-123").removeFile("a")).rejects.toThrow(
    InvalidError,
  );
  expect(ok.calls).toHaveLength(0);
});
