package modal

import (
	"bytes"
	"context"
	"crypto/md5"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/base64"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"strings"
	"time"

	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

const (
	blobUploadRetryAttempts   = 3
	blobUploadRetryDelay      = 300 * time.Millisecond
	blobDownloadRetryAttempts = 5
	blobDownloadRetryDelay    = 100 * time.Millisecond
)

func blobHTTPClient(ctx context.Context, logger *slog.Logger, profile Profile) *http.Client {
	if profile.ExtraCACertFile == "" && profile.ExtraCACertDir == "" && os.Getenv(sandboxEgressCAFileEnv) == "" {
		return http.DefaultClient
	}
	client := *http.DefaultClient
	base := client.Transport
	if base == nil {
		base = http.DefaultTransport
	}
	transport, ok := base.(*http.Transport)
	if !ok {
		logger.WarnContext(ctx, "Cannot add Modal extra CA certificates to custom HTTP transport")
		return http.DefaultClient
	}
	var baseRoots *x509.CertPool
	if transport.TLSClientConfig != nil {
		baseRoots = transport.TLSClientConfig.RootCAs
	}
	roots := profile.extraCARoots(ctx, logger, baseRoots)
	if roots == nil {
		return http.DefaultClient
	}
	transport = transport.Clone()
	transport.TLSClientConfig = transport.TLSClientConfig.Clone()
	if transport.TLSClientConfig == nil {
		transport.TLSClientConfig = &tls.Config{}
	}
	transport.TLSClientConfig.RootCAs = roots
	client.Transport = transport
	return &client
}

// retryHTTPRequest retries an HTTP operation with exponential backoff.
func retryHTTPRequest[T any](ctx context.Context, logger *slog.Logger, operation string, attempts int, baseDelay time.Duration, fn func() (T, error)) (T, error) {
	delay := baseDelay
	var zero T
	var lastErr error
	for attempt := range attempts {
		result, err := fn()
		if err == nil {
			return result, nil
		}
		lastErr = err
		if attempt < attempts-1 {
			logger.DebugContext(ctx, fmt.Sprintf("%s failed (attempt %d/%d), retrying",
				operation, attempt+1, attempts), "error", lastErr.Error())
			select {
			case <-ctx.Done():
				return zero, ctx.Err()
			case <-time.After(delay):
			}
			delay *= 2
		}
	}
	return zero, lastErr
}

type blobTarget struct {
	cpClient             pb.ModalClientClient
	ipClient             pb.ModalClientClient
	functionID           string
	regionalBlobsEnabled bool
}

func blobUpload(ctx context.Context, target blobTarget, logger *slog.Logger, profile Profile, data []byte) (string, error) {
	md5sum := md5.Sum(data)
	sha256sum := sha256.Sum256(data)
	req := pb.BlobCreateRequest_builder{
		ContentMd5:          base64.StdEncoding.EncodeToString(md5sum[:]),
		ContentSha256Base64: base64.StdEncoding.EncodeToString(sha256sum[:]),
		ContentLength:       int64(len(data)),
	}

	var resp *pb.BlobCreateResponse
	var err error
	if target.regionalBlobsEnabled && target.ipClient != nil && target.functionID != "" {
		functionReq := req
		functionReq.FunctionId = target.functionID
		resp, err = target.ipClient.FunctionBlobCreate(ctx, functionReq.Build())
		switch status.Code(err) {
		case codes.OK, codes.FailedPrecondition, codes.Unimplemented:
		default:
			return "", fmt.Errorf("failed to create function blob: %w", err)
		}
	}
	if resp == nil {
		resp, err = target.cpClient.BlobCreate(ctx, req.Build())
		if err != nil {
			return "", fmt.Errorf("failed to create blob: %w", err)
		}
	}

	if resp.HasMultiparts() || resp.WhichUploadTypeOneof() == pb.BlobCreateResponse_Multipart_case {
		return "", fmt.Errorf("Function input size exceeds multipart upload threshold, unsupported by this SDK version")
	}
	var uploadURLs, blobIDs []string
	if resp.GetUploadUrls() != nil || len(resp.GetBlobIds()) > 0 {
		uploadURLs, blobIDs = resp.GetUploadUrls().GetItems(), resp.GetBlobIds()
		if len(uploadURLs) != len(blobIDs) {
			return "", fmt.Errorf("mismatched upload target counts: upload_urls=%d, blob_ids=%d", len(uploadURLs), len(blobIDs))
		}
	} else if resp.WhichUploadTypeOneof() == pb.BlobCreateResponse_UploadUrl_case {
		uploadURLs, blobIDs = []string{resp.GetUploadUrl()}, []string{resp.GetBlobId()}
	}
	if len(uploadURLs) == 0 {
		return "", fmt.Errorf("missing upload URL in BlobCreate response")
	}

	for i, url := range uploadURLs {
		var blobID string
		blobID, err = uploadBlob(ctx, logger, profile, url, blobIDs[i], data, req.ContentMd5)
		if err == nil {
			return blobID, nil
		}
	}
	return "", fmt.Errorf("failed to upload blob: %w", err)
}

func uploadBlob(ctx context.Context, logger *slog.Logger, profile Profile, uploadURL, blobID string, data []byte, contentMd5 string) (string, error) {
	httpClient := blobHTTPClient(ctx, logger, profile)
	if httpClient != http.DefaultClient {
		defer httpClient.CloseIdleConnections()
	}
	return retryHTTPRequest(ctx, logger, "blob upload", blobUploadRetryAttempts, blobUploadRetryDelay, func() (string, error) {
		req, err := http.NewRequestWithContext(ctx, "PUT", uploadURL, bytes.NewReader(data))
		if err != nil {
			return "", fmt.Errorf("failed to create upload request: %w", err)
		}
		req.Header.Set("Content-Type", "application/octet-stream")
		req.Header.Set("Content-MD5", contentMd5)
		uploadResp, err := httpClient.Do(req)
		if err != nil {
			return "", fmt.Errorf("failed to upload blob: %w", err)
		}
		defer func() {
			if err := uploadResp.Body.Close(); err != nil {
				logger.DebugContext(ctx, "failed to close upload response body", "error", err.Error())
			}
		}()
		if uploadResp.StatusCode < 200 || uploadResp.StatusCode >= 300 {
			return "", fmt.Errorf("failed blob upload: %s", uploadResp.Status)
		}
		return blobID, nil
	})
}

// blobDownload downloads a blob by its ID.
func blobDownload(ctx context.Context, target blobTarget, logger *slog.Logger, profile Profile, blobID string) ([]byte, error) {
	var resp *pb.BlobGetResponse
	var err error
	if strings.HasPrefix(blobID, "fp-") {
		if target.ipClient == nil || target.functionID == "" {
			return nil, fmt.Errorf("cannot download function blob %s without function context", blobID)
		}
		resp, err = target.ipClient.FunctionBlobGet(ctx, pb.BlobGetRequest_builder{BlobId: blobID, FunctionId: target.functionID}.Build())
	} else {
		resp, err = target.cpClient.BlobGet(ctx, pb.BlobGetRequest_builder{BlobId: blobID}.Build())
	}
	if err != nil {
		return nil, err
	}
	httpClient := blobHTTPClient(ctx, logger, profile)
	if httpClient != http.DefaultClient {
		defer httpClient.CloseIdleConnections()
	}
	return retryHTTPRequest(ctx, logger, "blob download", blobDownloadRetryAttempts, blobDownloadRetryDelay, func() ([]byte, error) {
		req, err := http.NewRequestWithContext(ctx, "GET", resp.GetDownloadUrl(), nil)
		if err != nil {
			return nil, fmt.Errorf("failed to create download request: %w", err)
		}
		s3resp, err := httpClient.Do(req)
		if err != nil {
			return nil, fmt.Errorf("failed to download blob: %w", err)
		}
		defer func() {
			if err := s3resp.Body.Close(); err != nil {
				logger.DebugContext(ctx, "failed to close download response body", "error", err.Error())
			}
		}()
		if s3resp.StatusCode < 200 || s3resp.StatusCode >= 300 {
			return nil, fmt.Errorf("failed blob download: %s", s3resp.Status)
		}
		buf, err := io.ReadAll(s3resp.Body)
		if err != nil {
			return nil, fmt.Errorf("failed to read blob data: %w", err)
		}
		return buf, nil
	})
}
