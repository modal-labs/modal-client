import { ClientError, Status } from "nice-grpc";
import { InvalidError, NotFoundError } from "modal";
import { expect, test } from "vitest";
import { FileDescriptor } from "../proto/modal_proto/api";
import { createMockModalClients } from "../test-support/grpc_mock";
import {
  DEFAULT_OUTPUT as OUTPUT,
  SANDBOX_ID,
  settle,
  startFakeWorker,
} from "../test-support/fake_worker";
import { TaskExecStdioFileDescriptor } from "../proto/modal_proto/task_command_router";

/**
 * Output is fetched when a caller reads it, and not before. An exec whose output
 * nobody wants should put nothing on the wire for it.
 *
 * These enter where callers do - `sandbox.exec()` - against a local worker over
 * a real socket with the control plane mocked, because whether a request is
 * issued depends on everything between the caller and the wire, which is what a
 * test starting further down cannot see.
 */

const V1_SANDBOX_ID = "sb-nGEijt9WbBMlGrsPH9FOaC";

test("exec() alone reads no output", async () => {
  const w = await startFakeWorker();
  try {
    const sandbox = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    const process = await sandbox.exec(["echo", "hi"]);
    expect(process).toBeDefined();

    await settle();
    expect(w.reads).toEqual([]);
  } finally {
    await w.shutdown();
  }
});

test("reaching for stdout without reading reads no output", async () => {
  const w = await startFakeWorker();
  try {
    const sandbox = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    const process = await sandbox.exec(["echo", "hi"]);

    const stream = process.stdout;
    expect(stream).toBeDefined();

    await settle();
    expect(w.reads).toEqual([]);
  } finally {
    await w.shutdown();
  }
});

test("reading stdout reads that descriptor only, and returns the output", async () => {
  const w = await startFakeWorker();
  try {
    const sandbox = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    const process = await sandbox.exec(["echo", "hi"]);

    expect(await process.stdout.readText()).toBe(OUTPUT);
    // Reading one descriptor must not fetch the other.
    expect(w.reads).toEqual([
      TaskExecStdioFileDescriptor.TASK_EXEC_STDIO_FILE_DESCRIPTOR_STDOUT,
    ]);
  } finally {
    await w.shutdown();
  }
});

test("recovering an exec resumes stdin without starting another command", async () => {
  const w = await startFakeWorker();
  w.mockClient.profile.sandboxChannelIdleTimeoutMs = 0;
  try {
    const sandbox = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    const original = await sandbox.exec(["cat"]);
    await original.stdin.writeText("first ");
    const resumed = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    try {
      const recovered = await resumed.processes.get(original.processId, {
        mode: "binary",
      });
      expect(recovered.processId).toBe(original.processId);
      expect(w.calls).toEqual({ starts: 1, stdinStatuses: 1 });
      expect(original.processId).toMatch(/^ex-[0-9a-f]{32}$/);

      await recovered.stdin.writeBytes(new TextEncoder().encode("second"));
      await recovered.stdin.close();
      const [input] = w.execs.values();
      expect(Buffer.from(input.bytes).toString()).toBe("first second");
      expect(input.closed).toBe(true);
      expect(await recovered.wait()).toBe(7);
      expect(await recovered.stdout.readText()).toBe(OUTPUT);
    } finally {
      resumed.detach();
    }
    expect(w.routerAccessTaskIds).toEqual([undefined, undefined]);

    const closed = await sandbox.processes.get(original.processId);
    await expect(closed.stdin.writeText("ignored")).rejects.toThrow(
      "stdin already closed",
    );
    expect(await closed.wait()).toBe(7);
    await expect(sandbox.processes.get("my-process")).rejects.toThrow(
      "Expected a process ID starting with 'ex-'.",
    );
    await expect(
      sandbox.processes.get("ex-00000000-0000-0000-0000-000000000000"),
    ).rejects.toThrow("not found in this Sandbox or has expired");
    w.execs.delete(original.processId.slice(3));
    await expect(sandbox.processes.get(original.processId)).rejects.toThrow(
      "not found in this Sandbox or has expired",
    );
    const processes = sandbox.processes;
    sandbox.detach();
    expect(() => sandbox.processes).toThrow(/closed|detached/i);
    await expect(processes.get(original.processId)).rejects.toThrow(
      /closed|detached/i,
    );
    expect(w.calls).toEqual({ starts: 1, stdinStatuses: 4 });
  } finally {
    await w.shutdown();
  }
});

test("recovering an exec with expired router access throws NotFoundError", async () => {
  const { mockClient, mockCpClient } = createMockModalClients();
  mockCpClient.handleUnary("SandboxGetTaskIdV2", () => ({
    taskId: "ta-finished",
  }));
  mockCpClient.handleUnary("SandboxGetCommandRouterAccess", () => {
    throw new ClientError(
      "/SandboxGetCommandRouterAccess",
      Status.FAILED_PRECONDITION,
      "sandbox has already finished",
    );
  });
  const sandbox = await mockClient.sandboxes.fromId(SANDBOX_ID);
  try {
    const recovery = sandbox.processes.get(
      "ex-00000000-0000-0000-0000-000000000000",
    );
    await expect(recovery).rejects.toBeInstanceOf(NotFoundError);
    await expect(recovery).rejects.toThrow(
      "Container process not found in this Sandbox or has expired",
    );
    mockCpClient.assertExhausted();
  } finally {
    sandbox.detach();
  }
});

test("exec stdout resumes at a saved byte position on a recovered handle", async () => {
  const encoder = new TextEncoder();
  const w = await startFakeWorker([
    encoder.encode("prefix"),
    encoder.encode("😀"),
  ]);
  try {
    const sandbox = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    const original = await sandbox.exec(["cat"]);
    const reader = original.stdout.getReader();
    expect(await reader.read()).toEqual({ done: false, value: "prefix" });
    const offset = original.stdout.tell();
    await reader.cancel();
    const resumed = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    try {
      const recovered = await resumed.processes.get(original.processId);
      recovered.stdout.seek(offset);
      expect(await recovered.stdout.readText()).toBe("😀");
      expect(recovered.stdout.tell()).toBe(10);
    } finally {
      resumed.detach();
    }
  } finally {
    await w.shutdown();
  }
});

test("exec output seek keeps the reader and resets the UTF-8 decoder", async () => {
  const w = await startFakeWorker([
    new Uint8Array([0x78, 0xef]),
    new Uint8Array([0xbb, 0xbf, 0x41, 0xf0, 0x9f]),
    new Uint8Array([0x98, 0x80, 0x5a]),
  ]);
  try {
    const sandbox = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    const process = await sandbox.exec(["cat"]);
    expect(() => process.stdout.seek(-1)).toThrow("non-negative");
    process.stdout.seek(1);
    const reader = process.stdout.getReader();
    expect(await reader.read()).toEqual({ done: false, value: "\ufeffA" });
    expect(process.stdout.tell()).toBe(5);
    const stream = process.stdout;
    process.stdout.seek(9);
    expect(process.stdout).toBe(stream);
    expect(process.stdout.tell()).toBe(9);
    expect(await reader.read()).toEqual({ done: false, value: "Z" });
    process.stdout.seek(5);
    expect(await reader.read()).toEqual({ done: false, value: "😀Z" });
    expect(process.stdout.tell()).toBe(10);
    expect(await reader.read()).toEqual({ done: true, value: undefined });
    expect(await reader.read()).toEqual({ done: true, value: undefined });
    process.stdout.seek(0);
    expect(process.stdout).toBe(stream);
    expect(process.stdout.tell()).toBe(0);
    await expect(reader.read()).rejects.toThrow(InvalidError);
    await expect(reader.read()).rejects.toThrow("already been fully consumed");
    reader.releaseLock();
    await expect(stream.readText()).rejects.toThrow(
      "already been fully consumed",
    );
    await expect(stream.readBytes()).rejects.toThrow(
      "already been fully consumed",
    );
    await expect(
      (async () => {
        for await (const chunk of stream) {
          throw new Error(`Unexpected output: ${chunk}`);
        }
      })(),
    ).rejects.toThrow("already been fully consumed");
    process.stderr.seek(6);
    await expect(process.stderr.readText()).rejects.toThrow(TypeError);
    const legacy = await sandbox.exec(["cat"]);
    expect(await legacy.stdout.readText()).toBe("x\ufeffA😀Z");
  } finally {
    await w.shutdown();
  }
});

test("exec output seek after reader cancellation defers the error until read", async () => {
  const w = await startFakeWorker();
  try {
    const sandbox = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    const { stdout } = await sandbox.exec(["cat"]);
    const reader = stdout.getReader();
    await reader.cancel();
    stdout.seek(42);
    expect(stdout.tell()).toBe(42);
    await expect(reader.read()).rejects.toThrow("already been fully consumed");
    reader.releaseLock();
    expect(w.reads).toEqual([]);
  } finally {
    await w.shutdown();
  }
});

test("exec output without seeking preserves replacement decoding and BOM handling", async () => {
  const w = await startFakeWorker([
    new Uint8Array([0xef, 0xbb, 0xbf]),
    new Uint8Array([0xe0, 0x80, 0x41]),
  ]);
  try {
    const sandbox = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    const process = await sandbox.exec(["cat"]);
    expect(await process.stdout.readText()).toBe("��A");
    expect(process.stdout.tell()).toBe(6);
  } finally {
    await w.shutdown();
  }
});

test("a failed binary exec output readText preserves its starting checkpoint", async () => {
  const w = await startFakeWorker([
    new Uint8Array([0x61, 0x62]),
    new Uint8Array([0xff, 0x63]),
  ]);
  try {
    const sandbox = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    const { stdout } = await sandbox.exec(["cat"], { mode: "binary" });
    stdout.seek(1);
    await expect(stdout.readText()).rejects.toThrow(TypeError);
    expect(stdout.tell()).toBe(1);
    expect(await stdout.readBytes()).toEqual(
      new Uint8Array([0x62, 0xff, 0x63]),
    );
    expect(stdout.tell()).toBe(4);
  } finally {
    await w.shutdown();
  }
});

test("failed readText at EOF restores the checkpoint but cannot replay", async () => {
  const w = await startFakeWorker([new Uint8Array([0x61, 0x62, 0xc2])]);
  try {
    const sandbox = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    const { stdout } = await sandbox.exec(["cat"], { mode: "binary" });
    stdout.seek(1);
    await expect(stdout.readText()).rejects.toThrow(TypeError);
    expect(stdout.tell()).toBe(1);
    await expect(stdout.readBytes()).rejects.toThrow(
      new InvalidError(
        "Cannot read: this output stream has already been fully consumed",
      ),
    );
  } finally {
    await w.shutdown();
  }
});

test("binary exec output readText decodes strictly after a sequential seek", async () => {
  const w = await startFakeWorker([
    new Uint8Array([0x61, 0xef, 0xbb, 0xbf, 0xc2, 0xa3]),
  ]);
  try {
    const sandbox = await w.mockClient.sandboxes.fromId(SANDBOX_ID);
    const { stdout, stderr } = await sandbox.exec(["cat"], { mode: "binary" });
    stdout.seek(1);
    expect(await stdout.readText()).toBe("\ufeff£");
    stderr.seek(5);
    await expect(stderr.readText()).rejects.toThrow(TypeError);
  } finally {
    await w.shutdown();
  }
});

/**
 * A Sandbox's own output comes from the control plane rather than a worker, so
 * it gets the same treatment against a streaming mock of `SandboxGetLogs`.
 */
function serveLogs(
  mockCpClient: any,
  batches: string[][],
): { reads: FileDescriptor[] } {
  const reads: FileDescriptor[] = [];
  mockCpClient.sandboxGetLogs = async function* (request: {
    fileDescriptor: FileDescriptor;
  }) {
    reads.push(request.fileDescriptor);
    for (const [index, items] of batches.entries()) {
      yield {
        entryId: String(index + 1),
        items: items.map((data) => ({ data })),
        // The reader keeps asking until a batch says it is done.
        eof: index === batches.length - 1,
      };
    }
  };
  return { reads };
}

test("attaching to a Sandbox reads no logs", async () => {
  const { mockClient, mockCpClient } = createMockModalClients();
  mockCpClient.handleUnary("SandboxWait", () => ({}));
  const { reads } = serveLogs(mockCpClient, [["line-0\n"]]);

  const sandbox = await mockClient.sandboxes.fromId(V1_SANDBOX_ID);
  expect(sandbox).toBeDefined();

  await settle();
  expect(reads).toEqual([]);
});

test("reaching for Sandbox.stdout without reading reads no logs", async () => {
  const { mockClient, mockCpClient } = createMockModalClients();
  mockCpClient.handleUnary("SandboxWait", () => ({}));
  const { reads } = serveLogs(mockCpClient, [["line-0\n"]]);

  const sandbox = await mockClient.sandboxes.fromId(V1_SANDBOX_ID);
  const stream = sandbox.stdout;
  expect(stream).toBeDefined();

  await settle();
  expect(reads).toEqual([]);
});

test("reading Sandbox.stdout reads that descriptor only, and returns the output", async () => {
  const { mockClient, mockCpClient } = createMockModalClients();
  mockCpClient.handleUnary("SandboxWait", () => ({}));
  const { reads } = serveLogs(mockCpClient, [
    ["line-0\n", "line-1\n"],
    ["line-2\n"],
  ]);

  const sandbox = await mockClient.sandboxes.fromId(V1_SANDBOX_ID);
  expect(await sandbox.stdout.readText()).toBe(OUTPUT);
  // Reading one descriptor must not fetch the other.
  expect(reads).toEqual([FileDescriptor.FILE_DESCRIPTOR_STDOUT]);
});

test("reading Sandbox.stderr reads stderr", async () => {
  const { mockClient, mockCpClient } = createMockModalClients();
  mockCpClient.handleUnary("SandboxWait", () => ({}));
  const { reads } = serveLogs(mockCpClient, [["oh dear\n"]]);

  const sandbox = await mockClient.sandboxes.fromId(V1_SANDBOX_ID);
  expect(await sandbox.stderr.readText()).toBe("oh dear\n");
  expect(reads).toEqual([FileDescriptor.FILE_DESCRIPTOR_STDERR]);
});
