import { createHash } from "node:crypto";
import {
  Agent as HttpAgent,
  globalAgent as globalHttpAgent,
  request as httpRequest,
  type AgentOptions,
  type IncomingMessage,
} from "node:http";
import {
  Agent as HttpsAgent,
  globalAgent as globalHttpsAgent,
  request as httpsRequest,
} from "node:https";
import { arrayBuffer } from "node:stream/consumers";

import type { ModalGrpcClient } from "./client";
import type { Profile } from "./config";
import { extraCAHttpContext, type ExtraCAHttpContext } from "./tls";

const blobUploadRetryAttempts = 3;
const blobUploadRetryDelayMs = 300;
const blobDownloadRetryAttempts = 5;
const blobDownloadRetryDelayMs = 100;

type BlobUpload = { headers: Record<string, string>; body: Uint8Array };
type DenoHttpClient = { close(): void };
declare const Deno: {
  createHttpClient(options: { caCerts: string[] }): DenoHttpClient;
};

async function fetchBlob(
  url: string,
  context: ExtraCAHttpContext | undefined,
  upload?: BlobUpload,
): Promise<Pick<Response, "ok" | "statusText" | "arrayBuffer">> {
  if (!context) {
    return upload ? fetch(url, { method: "PUT", ...upload }) : fetch(url);
  }
  if ("caCerts" in context) {
    const client = Deno.createHttpClient({ caCerts: context.caCerts });
    try {
      const init = { client, ...(upload && { method: "PUT", ...upload }) };
      const response = await fetch(url, init);
      const { ok, statusText } = response;
      const body = !upload && ok ? await response.arrayBuffer() : undefined;
      if (!body) await response.body?.cancel();
      return { ok, statusText, arrayBuffer: async () => body! };
    } finally {
      client.close();
    }
  }
  const target = new URL(url);
  const response = await new Promise<IncomingMessage>((resolve, reject) => {
    const options = {
      method: upload ? "PUT" : "GET",
      headers: upload && {
        ...upload.headers,
        "Content-Length": upload.body.length,
      },
    };
    // Inherit Node's configured proxy without sharing sockets across CA contexts.
    const httpAgentOptions = (
      globalHttpAgent as HttpAgent & {
        options?: AgentOptions;
      }
    ).options;
    const request =
      target.protocol === "http:"
        ? httpRequest(
            target,
            {
              ...options,
              agent: new HttpAgent({ ...httpAgentOptions, keepAlive: false }),
            },
            resolve,
          )
        : httpsRequest(
            target,
            {
              ...options,
              agent: new HttpsAgent({
                ...globalHttpsAgent.options,
                keepAlive: false,
                maxCachedSessions: 0,
                secureContext: context.secureContext,
              }),
            },
            resolve,
          );
    request.on("error", reject).end(upload?.body);
  });
  const status = response.statusCode ?? 0;
  const ok = status >= 200 && status < 300;
  if (upload || !ok) response.destroy();
  return {
    ok,
    statusText: response.statusMessage ?? "",
    arrayBuffer: () => arrayBuffer(response),
  };
}

async function retryHttpRequest<T>(
  fn: () => Promise<T>,
  attempts: number,
  baseDelayMs: number,
): Promise<T> {
  let delay = baseDelayMs;
  let lastErr: unknown;
  for (let attempt = 0; attempt < attempts; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      if (attempt < attempts - 1) {
        await new Promise((resolve) => setTimeout(resolve, delay));
        delay *= 2;
      }
    }
  }
  throw lastErr;
}

export async function blobUpload(
  cpClient: ModalGrpcClient,
  profile: Profile,
  data: Uint8Array,
): Promise<string> {
  const contentMd5 = createHash("md5").update(data).digest("base64");
  const contentSha256 = createHash("sha256").update(data).digest("base64");
  const resp = await cpClient.blobCreate({
    contentMd5,
    contentSha256Base64: contentSha256,
    contentLength: data.length,
  });
  if (resp.multipart) {
    throw new Error(
      "Function input size exceeds multipart upload threshold, unsupported by this SDK version",
    );
  } else if (resp.uploadUrl) {
    const url = resp.uploadUrl;
    const context = extraCAHttpContext(profile);
    const headers = {
      "Content-Type": "application/octet-stream",
      "Content-MD5": contentMd5,
    };
    await retryHttpRequest(
      async () => {
        const response = await fetchBlob(url, context, { headers, body: data });
        if (!response.ok) {
          throw new Error(`Failed blob upload: ${response.statusText}`);
        }
      },
      blobUploadRetryAttempts,
      blobUploadRetryDelayMs,
    );
    // Skip client-side ETag header validation for now (MD5 checksum).
    return resp.blobId;
  } else {
    throw new Error("Missing upload URL in BlobCreate response");
  }
}

export async function blobDownload(
  cpClient: ModalGrpcClient,
  profile: Profile,
  blobId: string,
): Promise<Uint8Array> {
  const resp = await cpClient.blobGet({ blobId });
  const context = extraCAHttpContext(profile);
  return retryHttpRequest(
    async () => {
      const response = await fetchBlob(resp.downloadUrl, context);
      if (!response.ok) {
        throw new Error(`Failed to download blob: ${response.statusText}`);
      }
      return new Uint8Array(await response.arrayBuffer());
    },
    blobDownloadRetryAttempts,
    blobDownloadRetryDelayMs,
  );
}

// Exported for testing only.
export { retryHttpRequest as _retryHttpRequest };
