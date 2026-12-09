import { readFile } from "node:fs/promises";
import { homedir } from "node:os";
import path from "node:path";
import { ClientError, Status } from "nice-grpc";
import type { ModalGrpcClient } from "./client";
import { OIDCTokenExchangeRequest } from "../proto/modal_proto/api";
import { InvalidError } from "./errors";
import type { TokenFetcher } from "./auth_token_manager";

/**
 * Not a ClientError, so AuthTokenManager keeps using a cached access token instead of failing fast.
 * The client turns it into UNAUTHENTICATED when there is no cached token.
 *
 * @internal
 * @hidden
 */
export class IdentityTokenRejected extends Error {
  constructor(message: string) {
    super(message);
    this.name = "IdentityTokenRejected";
  }
}

/**
 * @internal
 * @hidden
 */
export type AnonymousConnection = {
  client: Pick<ModalGrpcClient, "oIDCTokenExchange">;
  close(): void;
};

/**
 * Exchanges the identity token in `tokenFile` for a Modal access token. The file is read again for
 * every exchange, over a connection with no Modal credentials.
 *
 * @internal
 * @hidden
 */
export function oidcTokenFetcher(
  tokenFile: string,
  trustId: string,
  connect: (timeoutMs: number) => Promise<AnonymousConnection>,
): TokenFetcher {
  const filePath = expandHome(tokenFile);
  return async (options) => {
    const identityToken = await readIdentityToken(filePath);
    const { client, close } = await connect(options.timeoutMs);
    try {
      const resp = await client.oIDCTokenExchange(
        OIDCTokenExchangeRequest.create({
          oidcTrustId: trustId,
          identityToken,
        }),
        options,
      );
      return resp.accessToken;
    } catch (err) {
      if (
        err instanceof ClientError &&
        (err.code === Status.UNAUTHENTICATED ||
          err.code === Status.PERMISSION_DENIED)
      ) {
        throw new IdentityTokenRejected(err.details);
      }
      throw err;
    } finally {
      close();
    }
  };
}

async function readIdentityToken(filePath: string): Promise<string> {
  let contents: string;
  try {
    contents = await readFile(filePath, "utf-8");
  } catch (err) {
    const reason = err instanceof Error ? err.message : String(err);
    throw new InvalidError(
      `Could not read the OIDC token file ${filePath}: ${reason}.`,
    );
  }
  const identityToken = contents.trim();
  if (!identityToken) {
    throw new InvalidError(`The OIDC token file ${filePath} is empty.`);
  }
  return identityToken;
}

function expandHome(filePath: string): string {
  if (filePath === "~" || filePath.startsWith("~/")) {
    return path.join(homedir(), filePath.slice(1));
  }
  return filePath;
}
