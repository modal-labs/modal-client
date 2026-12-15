import { X509Certificate } from "node:crypto";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import tls, { type SecureContext } from "node:tls";
import { ChannelCredentials } from "@grpc/grpc-js";
import type { Profile } from "./config";
import { DefaultLogger, type Logger } from "./logger";

const grpcRootsFile = process.env.GRPC_DEFAULT_SSL_ROOTS_FILE_PATH;
const grpcCiphers = process.env.GRPC_SSL_CIPHER_SUITES;
const defaultLogger = new DefaultLogger();
const warnedPaths = new Set<string>();
let grpcRoots: Buffer | undefined;

/** @internal */
export const sandboxEgressCAFileEnv = "MODAL_SANDBOX_EGRESS_CA_CERT_FILE";

function warnInvalidPath(
  logger: Logger,
  source: string,
  path: string,
  error: unknown,
) {
  const key = `${source}: ${path}`;
  if (warnedPaths.has(key)) return;
  warnedPaths.add(key);
  logger.warn(`Ignoring ${source}`, "path", path, "error", error);
}

function readCertificates(path: string): string[] {
  if (!statSync(path).isFile()) throw new Error("not a regular file");
  const pem = readFileSync(path, "utf8");
  const certs = (
    pem.match(
      /-----BEGIN CERTIFICATE-----[\s\S]*?-----END CERTIFICATE-----/g,
    ) ?? []
  ).filter((cert) => {
    try {
      new X509Certificate(cert);
      return true;
    } catch {
      return false;
    }
  });
  if (certs.length === 0) throw new Error("no PEM certificates found");
  return certs;
}

function extraCertificates(profile: Profile, logger: Logger): string[] {
  const { extraCACertFile: file, extraCACertDir: dir } = profile;
  const certs: string[] = [];
  const add = (path: string, source: string) => {
    try {
      certs.push(...readCertificates(path));
    } catch (error) {
      warnInvalidPath(logger, source, path, error);
    }
  };
  if (file) add(file, "MODAL_EXTRA_CA_CERT_FILE");
  const sandboxEgressCAFile = process.env[sandboxEgressCAFileEnv];
  if (sandboxEgressCAFile) add(sandboxEgressCAFile, sandboxEgressCAFileEnv);
  if (dir) {
    try {
      for (const name of readdirSync(dir)) {
        if (/^[0-9a-f]{8}\.[0-9]+$/.test(name)) {
          add(join(dir, name), "certificate in MODAL_EXTRA_CA_CERT_DIR");
        }
      }
    } catch (error) {
      warnInvalidPath(logger, "MODAL_EXTRA_CA_CERT_DIR", dir, error);
    }
  }
  return certs;
}

function createExtraCAContext(
  certs: string[],
  logger: Logger,
  ciphers?: string,
): SecureContext | undefined {
  if (process.versions.deno) {
    // Deno adds these certificates to its configured trust store.
    return tls.createSecureContext({ ca: certs, ciphers });
  }
  const context = tls.createSecureContext({ ciphers });
  const store = context.context as { addCACert?: (cert: string) => void };
  if (typeof store?.addCACert === "function") {
    // An explicit TLS `ca` replaces default roots, which can include
    // OpenSSL lookup paths not enumerated by getCACertificates().
    for (const cert of certs) store.addCACert(cert);
    return context;
  }
  const roots = tls.getCACertificates?.();
  if (roots?.length) {
    return tls.createSecureContext({ ca: [...roots, ...certs], ciphers });
  }
  logger.warn(
    "Cannot add Modal extra CA certificates without replacing default TLS trust",
  );
}

export type ExtraCAHttpContext =
  | { secureContext: SecureContext }
  | { caCerts: string[] };

/** @internal */
export function extraCAHttpContext(
  profile: Profile,
): ExtraCAHttpContext | undefined {
  const certs = extraCertificates(profile, defaultLogger);
  if (!certs.length) return undefined;
  if (process.versions.deno) return { caCerts: certs };
  const secureContext = createExtraCAContext(certs, defaultLogger);
  return secureContext ? { secureContext } : undefined;
}

/** @internal */
export function grpcTLSCredentials(
  profile: Profile,
  logger: Logger,
): ChannelCredentials {
  const certs = extraCertificates(profile, logger);
  if (!certs.length) return ChannelCredentials.createSsl();
  if (grpcRootsFile) {
    grpcRoots ??= readFileSync(grpcRootsFile);
    return ChannelCredentials.createSsl(
      Buffer.concat([grpcRoots, Buffer.from(`\n${certs.join("\n")}`)]),
    );
  }
  const context = createExtraCAContext(certs, logger, grpcCiphers);
  return context
    ? ChannelCredentials.createFromSecureContext(context)
    : ChannelCredentials.createSsl();
}
