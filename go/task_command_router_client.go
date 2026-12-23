package modal

import (
	"context"
	"crypto/tls"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"golang.org/x/sync/singleflight"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/keepalive"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/emptypb"
)

// execCommandRouter is the command router surface used by ContainerProcess and ProcessService.
type execCommandRouter interface {
	ExecStart(ctx context.Context, request *pb.TaskExecStartRequest) (*pb.TaskExecStartResponse, error)
	ExecStdinWrite(ctx context.Context, taskID, execID string, offset uint64, data []byte, eof bool) error
	ExecStdinStatus(ctx context.Context, taskID, execID string) (*pb.TaskExecStdinStatusResponse, error)
	ExecStdinWriteStream(ctx context.Context, taskID, execID string, source io.ReadSeeker) (int64, error)
	ExecTerminate(ctx context.Context, taskID, execID string) error
	ExecWait(ctx context.Context, taskID, execID string, deadline *time.Time) (*pb.TaskExecWaitResponse, error)
	ExecStdioRead(ctx context.Context, taskID, execID string, fd pb.FileDescriptor, deadline *time.Time) io.ReadCloser
	execStdioReadAt(ctx context.Context, taskID, execID string, fd pb.FileDescriptor, deadline *time.Time, offset uint64) io.ReadCloser
}

// retryOptions configures retry behavior for callWithRetriesOnTransientErrors.
type retryOptions struct {
	BaseDelay   time.Duration
	DelayFactor float64
	MaxRetries  *int // nil means retry forever
	Deadline    *time.Time
	// ExcludeCodes lists gRPC status codes to exclude from retries even
	// if they would otherwise be retryable. Use this to let errors like
	// DeadlineExceeded propagate immediately when the caller has
	// specified their own deadline.
	ExcludeCodes     []codes.Code
	MaxThrottleWait  *time.Duration
	Logger           *slog.Logger
	OnTransientError func(ctx context.Context, code codes.Code) error
}

// defaultRetryOptions returns the default retry options.
func defaultRetryOptions() retryOptions {
	maxRetries := 10
	return retryOptions{
		BaseDelay:   10 * time.Millisecond,
		DelayFactor: 2.0,
		MaxRetries:  &maxRetries,
		Deadline:    nil,
	}
}

var commandRouterRetryableCodes = map[codes.Code]struct{}{
	codes.DeadlineExceeded: {},
	codes.Unavailable:      {},
	codes.Canceled:         {},
	codes.Internal:         {},
	codes.Unknown:          {},
}

// streamingStdinChunkSize is the number of bytes per outbound stdin stream
// message. It bounds the per-failure resend cost while amortizing per-chunk
// overhead.
const streamingStdinChunkSize = 256 * 1024

// streamingStdinMaxResumeAttempts caps resume retries for ExecStdinWriteStream:
// 10 total attempts, matching the unary path's retry budget.
const streamingStdinMaxResumeAttempts = 9

// parseJwtExpiration extracts the expiration time from a JWT token.
// Returns (nil, nil) if the token has no exp claim.
// Returns an error if the token is malformed.
func parseJwtExpiration(jwt string) (*int64, error) {
	parts := strings.Split(jwt, ".")
	if len(parts) != 3 {
		return nil, fmt.Errorf("malformed JWT: expected 3 parts, got %d", len(parts))
	}

	payloadB64 := parts[1]
	switch len(payloadB64) % 4 {
	case 2:
		payloadB64 += "=="
	case 3:
		payloadB64 += "="
	}

	payloadJSON, err := base64.URLEncoding.DecodeString(payloadB64)
	if err != nil {
		return nil, fmt.Errorf("malformed JWT: base64 decode: %w", err)
	}

	var payload struct {
		Exp json.Number `json:"exp"`
	}
	if err := json.Unmarshal(payloadJSON, &payload); err != nil {
		return nil, fmt.Errorf("malformed JWT: json unmarshal: %w", err)
	}

	if payload.Exp == "" {
		return nil, nil
	}

	exp, err := payload.Exp.Int64()
	if err != nil {
		return nil, fmt.Errorf("malformed JWT: exp not an integer: %w", err)
	}

	return &exp, nil
}

var errDeadlineExceeded = errors.New("deadline exceeded")

type throttleRetryAttemptKey struct{}

func throttleRetryAttempt(ctx context.Context) int {
	attempt, _ := ctx.Value(throttleRetryAttemptKey{}).(int)
	return attempt
}

func serverRetryAfter(err error) (time.Duration, bool) {
	policy := getServerRetryPolicy(err)
	if policy == nil {
		return 0, false
	}
	return max(time.Duration(float64(policy.GetRetryAfterSecs())*float64(time.Second)), 100*time.Millisecond), true
}

// callWithRetriesOnTransientErrors retries the given function on transient gRPC errors.
//
// ResourceExhausted is retried only when the server attaches a retry policy to the error.
// A server-requested throttle wait that doesn't fit before the deadline returns errDeadlineExceeded.
func callWithRetriesOnTransientErrors[T any](
	ctx context.Context,
	fn func(ctx context.Context) (*T, error),
	opts retryOptions,
	closed *atomic.Bool,
) (*T, error) {
	delay := opts.BaseDelay
	numRetries := 0
	numThrottledRetries := 0
	var throttleWaitTotal time.Duration
	throttleDisabled := opts.MaxThrottleWait != nil && *opts.MaxThrottleWait == 0

	isExcluded := func(code codes.Code) bool {
		for _, excluded := range opts.ExcludeCodes {
			if excluded == code {
				return true
			}
		}
		return false
	}

	for {
		if opts.Deadline != nil && time.Now().After(*opts.Deadline) {
			return nil, errDeadlineExceeded
		}

		result, err := fn(context.WithValue(ctx, throttleRetryAttemptKey{}, numThrottledRetries))
		if err == nil {
			return result, nil
		}

		st, ok := status.FromError(err)
		if !ok {
			return nil, err
		}
		if closed != nil && closed.Load() && st.Code() == codes.Canceled {
			return nil, ClientClosedError{Exception: "Unable to perform operation on a detached sandbox"}
		}

		if st.Code() == codes.ResourceExhausted && !throttleDisabled && !isExcluded(st.Code()) {
			if retryAfter, ok := serverRetryAfter(err); ok {
				if opts.Deadline != nil && !time.Now().Add(retryAfter).Before(*opts.Deadline) {
					return nil, errDeadlineExceeded
				}
				if opts.MaxThrottleWait != nil && throttleWaitTotal+retryAfter > *opts.MaxThrottleWait {
					return nil, err
				}
				if opts.Logger != nil {
					opts.Logger.DebugContext(ctx, "Server requested retry delay",
						"throttle_retries", numThrottledRetries, "server_delay", retryAfter)
				}
				// Throttling says nothing about the connection's health.
				select {
				case <-ctx.Done():
					return nil, ctx.Err()
				case <-time.After(retryAfter):
				}
				numThrottledRetries++
				throttleWaitTotal += retryAfter
				continue
			}
		}

		if _, retryable := commandRouterRetryableCodes[st.Code()]; !retryable {
			return nil, err
		}
		if isExcluded(st.Code()) {
			return nil, err
		}

		if opts.MaxRetries != nil && numRetries >= *opts.MaxRetries {
			return nil, err
		}

		if opts.OnTransientError != nil {
			if hookErr := opts.OnTransientError(ctx, st.Code()); hookErr != nil {
				return nil, hookErr
			}
		}

		// Clamp the backoff to the remaining deadline budget so we don't
		// sleep past the deadline. If the budget is already exhausted, the
		// next iteration's top-of-loop check returns errDeadlineExceeded
		// with `time.Now()` actually past the deadline — letting callers
		// translate consistently against the wall clock.
		sleepFor := delay
		if opts.Deadline != nil {
			if remaining := time.Until(*opts.Deadline); remaining < sleepFor {
				sleepFor = remaining
			}
		}
		if sleepFor < 0 {
			sleepFor = 0
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(sleepFor):
		}

		delay = time.Duration(float64(delay) * opts.DelayFactor)
		numRetries++
	}
}

// taskCommandRouterClient provides a client for the TaskCommandRouter gRPC service.
type taskCommandRouterClient struct {
	// connMu guards mutations to the fields below, not the connection itself: it
	// is held while the bookkeeping is changed and released before anything goes
	// on the wire, so operations still run concurrently and inFlight counts how
	// many. Dialling happens under it, which is only cheap because grpc.NewClient
	// connects lazily. Code reads stubValue only while it holds an operation
	// lease; it cannot be replaced until inFlight returns to zero.
	//
	// The connection is dropped when nothing has used it for idleTimeout and
	// dialled again by the next operation, so nothing may hold stubValue across
	// one.
	connMu    sync.Mutex
	stubValue pb.TaskCommandRouterClient
	conn      *grpc.ClientConn
	inFlight  int
	draining  bool
	idle      idleCountdown
	target    string
	creds     credentials.TransportCredentials
	// How long the client may go unused before its connection is given up. Zero
	// keeps it up until the client is closed.
	idleTimeout time.Duration
	// Incremented whenever an idle connection is rebuilt. A stream opened on an
	// earlier generation belongs to the connection that was given up.
	generation      uint64
	maxThrottleWait *time.Duration

	serverClient    pb.ModalClientClient
	taskID          string
	sandboxID       string
	isV2            bool
	fetchAccess     func(ctx context.Context) (*commandRouterAccess, error)
	serverURL       string
	jwt             atomic.Pointer[string]
	jwtExp          atomic.Pointer[int64]
	logger          *slog.Logger
	warnings        *serverWarningLogger
	closed          atomic.Bool
	refreshJwtGroup singleflight.Group
}

// access is the router access returned by SandboxCreateV2, which lets a freshly
// created sandbox connect without a round-trip. Pass nil to look it up instead.
func initTaskCommandRouterClient(
	ctx context.Context,
	serverClient pb.ModalClientClient,
	taskID string,
	sandboxID string,
	isV2 bool,
	access *commandRouterAccess,
	fetchAccess func(ctx context.Context) (*commandRouterAccess, error),
	logger *slog.Logger,
	warnings *serverWarningLogger,
	profile Profile,
) (*taskCommandRouterClient, error) {
	if access == nil {
		var err error
		if fetchAccess != nil {
			access, err = fetchAccess(ctx)
		} else {
			access, err = getCommandRouterAccess(ctx, serverClient, taskID, sandboxID, isV2)
		}
		if err != nil {
			return nil, err
		}
	}

	logger.DebugContext(ctx, "Using command router access for task", "task_id", taskID, "url", access.url)

	jwt := access.jwt
	jwtExp, err := parseJwtExpiration(jwt)
	if err != nil {
		return nil, fmt.Errorf("parseJwtExpiration: %w", err)
	}

	url, err := url.Parse(access.url)
	if err != nil {
		return nil, fmt.Errorf("failed to parse task router URL: %w", err)
	}

	if url.Scheme != "https" {
		return nil, fmt.Errorf("task router URL must be https, got: %s", access.url)
	}

	host := url.Hostname()
	port := url.Port()
	if port == "" {
		port = "443"
	}
	target := fmt.Sprintf("%s:%s", host, port)

	var creds credentials.TransportCredentials
	if profile.isLocalhost() {
		logger.WarnContext(ctx, "Using insecure TLS (skip certificate verification) for task command router")
		creds = insecure.NewCredentials()
	} else {
		creds = credentials.NewTLS(&tls.Config{RootCAs: profile.extraCARoots(ctx, logger, nil)})
	}

	client, err := newTaskCommandRouterClient(commandRouterParams{
		serverClient:    serverClient,
		taskID:          taskID,
		sandboxID:       sandboxID,
		isV2:            isV2,
		fetchAccess:     fetchAccess,
		serverURL:       access.url,
		jwt:             jwt,
		jwtExp:          jwtExp,
		target:          target,
		creds:           creds,
		idleTimeout:     profile.SandboxChannelIdleTimeout,
		logger:          logger,
		warnings:        warnings,
		maxThrottleWait: profile.MaxThrottleWait,
	})
	if err != nil {
		return nil, err
	}

	logger.DebugContext(ctx, "Successfully initialized command router client", "task_id", taskID)
	return client, nil
}

// commandRouterParams is everything a client needs to reach the command router,
// and to reach it again after giving its connection up.
type commandRouterParams struct {
	serverClient pb.ModalClientClient
	taskID       string
	sandboxID    string
	isV2         bool
	fetchAccess  func(ctx context.Context) (*commandRouterAccess, error)
	serverURL    string
	jwt          string
	jwtExp       *int64
	// Held so the connection can be rebuilt, not only opened.
	target      string
	creds       credentials.TransportCredentials
	idleTimeout time.Duration
	logger      *slog.Logger
	// Shared with the control plane connection when the caller has one; nil makes a private one.
	warnings        *serverWarningLogger
	maxThrottleWait *time.Duration
}

// newTaskCommandRouterClient dials the command router and returns a client for
// it. A client gives its connection up once nothing has used it and dials again
// on the next operation, so it needs the means to do that from the start.
func newTaskCommandRouterClient(p commandRouterParams) (*taskCommandRouterClient, error) {
	if p.target == "" {
		return nil, fmt.Errorf("command router client for task %s needs a dial target", p.taskID)
	}

	if p.warnings == nil {
		p.warnings = newServerWarningLogger(p.logger)
	}
	conn, err := dialCommandRouter(p.target, p.creds, p.warnings)
	if err != nil {
		return nil, err
	}

	client := &taskCommandRouterClient{
		stubValue:       pb.NewTaskCommandRouterClient(conn),
		conn:            conn,
		target:          p.target,
		creds:           p.creds,
		idleTimeout:     p.idleTimeout,
		serverClient:    p.serverClient,
		taskID:          p.taskID,
		sandboxID:       p.sandboxID,
		isV2:            p.isV2,
		fetchAccess:     p.fetchAccess,
		serverURL:       p.serverURL,
		logger:          p.logger,
		warnings:        p.warnings,
		maxThrottleWait: p.maxThrottleWait,
	}
	client.jwt.Store(&p.jwt)
	client.jwtExp.Store(p.jwtExp)
	// The connection is live from here on, so start the countdown now rather
	// than when the first operation finishes: an operation may never come, and
	// nothing else would give the connection back.
	client.connMu.Lock()
	client.armIdleTimerLocked()
	client.connMu.Unlock()
	return client, nil
}

// dialCommandRouter opens a connection to the command router. It is called
// again when an idle connection has been given up and a new one is needed.
func dialCommandRouter(
	target string,
	creds credentials.TransportCredentials,
	warnings *serverWarningLogger,
) (*grpc.ClientConn, error) {
	conn, err := grpc.NewClient(
		target,
		grpc.WithTransportCredentials(creds),
		grpc.WithChainUnaryInterceptor(serverWarningUnaryInterceptor(warnings)),
		grpc.WithChainStreamInterceptor(serverWarningStreamInterceptor(warnings)),
		grpc.WithInitialWindowSize(windowSize),
		grpc.WithInitialConnWindowSize(windowSize),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(maxMessageSize),
			grpc.MaxCallSendMsgSize(maxMessageSize),
		),
		grpc.WithKeepaliveParams(keepalive.ClientParameters{
			Time:                30 * time.Second,
			Timeout:             10 * time.Second,
			PermitWithoutStream: true,
		}),
	)
	if err != nil {
		return nil, fmt.Errorf("failed to create task command router connection: %w", err)
	}
	return conn, nil
}

type commandRouterAccess struct {
	jwt string
	url string
}

func getCommandRouterAccess(
	ctx context.Context,
	serverClient pb.ModalClientClient,
	taskID string,
	sandboxID string,
	isV2 bool,
) (*commandRouterAccess, error) {
	if isV2 {
		resp, err := serverClient.SandboxGetCommandRouterAccess(ctx, pb.SandboxGetCommandRouterAccessRequest_builder{
			SandboxId: &sandboxID,
		}.Build())
		if err != nil {
			return nil, err
		}
		return &commandRouterAccess{jwt: resp.GetJwt(), url: resp.GetUrl()}, nil
	}

	resp, err := serverClient.TaskGetCommandRouterAccess(ctx, pb.TaskGetCommandRouterAccessRequest_builder{
		TaskId: taskID,
	}.Build())
	if err != nil {
		return nil, err
	}
	return &commandRouterAccess{jwt: resp.GetJwt(), url: resp.GetUrl()}, nil
}

// Close closes the gRPC connection and cancels all in-flight operations.
func (c *taskCommandRouterClient) Close() error {
	if !c.closed.CompareAndSwap(false, true) {
		return nil
	}
	c.connMu.Lock()
	defer c.connMu.Unlock()
	c.idle.stop()
	if c.conn != nil {
		conn := c.conn
		// The stub is left in place. Close does not wait for operations already
		// under way - that is the point of it - so one of them may still read
		// the stub, and a call on a closed connection is an error where a call
		// on a nil stub is a panic.
		c.conn = nil
		return conn.Close()
	}
	return nil
}

// closeWhenIdle refuses new operations and lets current operations finish.
func (c *taskCommandRouterClient) closeWhenIdle() {
	c.connMu.Lock()
	defer c.connMu.Unlock()
	c.draining = true
	c.idle.stop()
	if c.inFlight == 0 {
		c.releaseLocked()
	}
}

func (c *taskCommandRouterClient) releaseLocked() {
	if c.draining {
		c.closed.Store(true)
	}
	if c.conn != nil {
		conn := c.conn
		c.conn = nil
		if err := conn.Close(); err != nil {
			c.logger.DebugContext(context.Background(), "Failed to release sandbox connection", "error", err)
		}
	}
}

// beginOp says the client is about to be used: it holds off the idle timer and
// dials again if the connection was already given up. It returns the generation
// being used; every call must be paired with endOp.
func (c *taskCommandRouterClient) beginOp() (uint64, error) {
	c.connMu.Lock()
	defer c.connMu.Unlock()

	if c.closed.Load() || c.draining {
		return 0, ClientClosedError{Exception: "Unable to perform operation on a detached sandbox"}
	}
	c.idle.stop()
	if c.conn == nil {
		conn, err := dialCommandRouter(c.target, c.creds, c.warnings)
		if err != nil {
			return 0, err
		}
		c.conn, c.stubValue = conn, pb.NewTaskCommandRouterClient(conn)
		c.generation++
		c.logger.DebugContext(context.Background(), "Reconnected to the command router after an idle release", "task_id", c.taskID)
	}
	c.inFlight++
	return c.generation, nil
}

// endOp says the caller is done. The last one out starts the clock on giving
// the connection back.
func (c *taskCommandRouterClient) endOp() {
	c.connMu.Lock()
	defer c.connMu.Unlock()

	c.inFlight--
	if c.inFlight > 0 {
		return
	}
	if c.draining {
		c.releaseLocked()
		return
	}
	c.armIdleTimerLocked()
}

// armIdleTimerLocked starts the countdown to giving the connection back. The
// caller must hold connMu and must have nothing in flight.
func (c *taskCommandRouterClient) armIdleTimerLocked() {
	if c.conn == nil {
		return
	}
	c.idle.arm(c.idleTimeout, c.closeIfStillIdle)
}

// closeIfStillIdle gives the connection back, so a Sandbox nobody is using
// costs nothing at all - no socket, and none of the goroutines behind it. The
// next operation dials again.
func (c *taskCommandRouterClient) closeIfStillIdle(seq uint64) {
	c.connMu.Lock()
	defer c.connMu.Unlock()

	if !c.idle.fired(seq) {
		return
	}
	if c.inFlight > 0 || c.conn == nil {
		return
	}
	c.logger.DebugContext(context.Background(), "Releasing the command router connection to an idle Sandbox", "task_id", c.taskID)
	c.releaseLocked()
}

func (c *taskCommandRouterClient) authContext(ctx context.Context) context.Context {
	return metadata.AppendToOutgoingContext(ctx,
		"authorization", "Bearer "+*c.jwt.Load(),
		"x-throttle-retry-attempt", strconv.Itoa(throttleRetryAttempt(ctx)),
	)
}

func (c *taskCommandRouterClient) refreshJwt(ctx context.Context) error {
	const jwtRefreshBufferSeconds = 30

	if c.closed.Load() {
		return errors.New("client is closed")
	}

	// If the current JWT expiration is already far enough in the future, don't refresh.
	if exp := c.jwtExp.Load(); exp != nil && *exp-time.Now().Unix() > jwtRefreshBufferSeconds {
		c.logger.DebugContext(ctx, "Skipping JWT refresh because expiration is far enough in the future", "task_id", c.taskID)
		return nil
	}

	_, err, _ := c.refreshJwtGroup.Do("refresh", func() (any, error) {
		if exp := c.jwtExp.Load(); exp != nil && *exp-time.Now().Unix() > jwtRefreshBufferSeconds {
			return nil, nil
		}

		var resp *commandRouterAccess
		var err error
		if c.fetchAccess != nil {
			resp, err = c.fetchAccess(ctx)
		} else {
			resp, err = getCommandRouterAccess(ctx, c.serverClient, c.taskID, c.sandboxID, c.isV2)
		}
		if err != nil {
			return nil, fmt.Errorf("failed to refresh JWT: %w", err)
		}

		if resp.url != c.serverURL {
			c.logger.WarnContext(ctx, "Task router URL changed during session")
		}

		jwt := resp.jwt
		c.jwt.Store(&jwt)
		jwtExp, err := parseJwtExpiration(jwt)
		if err != nil {
			// Log warning but continue - we'll refresh on every auth failure instead of proactively.
			c.logger.WarnContext(ctx, "parseJwtExpiration during refresh", "error", err)
		}
		c.jwtExp.Store(jwtExp)
		return nil, nil
	})
	return err
}

type retryableClient interface {
	authContext(ctx context.Context) context.Context
	refreshJwt(ctx context.Context) error
}

// The caller holds an operation lease across authentication and all retries.
func callWithAuthRetry[T any](ctx context.Context, c retryableClient, fn func(context.Context) (*T, error)) (*T, error) {
	resp, err := fn(c.authContext(ctx))
	if err != nil {
		if st, ok := status.FromError(err); ok && st.Code() == codes.Unauthenticated {
			if refreshErr := c.refreshJwt(ctx); refreshErr != nil {
				return nil, refreshErr
			}
			return fn(c.authContext(ctx))
		}
	}
	return resp, err
}

func callCommandRouterUnary[T any](ctx context.Context, c *taskCommandRouterClient, fn func(context.Context) (*T, error)) (*T, error) {
	return callCommandRouterWithRetries(ctx, c, func(ctx context.Context) (*T, error) {
		return callWithAuthRetry(ctx, c, fn)
	}, defaultRetryOptions())
}

func callCommandRouterWithRetries[T any](ctx context.Context, c *taskCommandRouterClient, fn func(ctx context.Context) (*T, error), opts retryOptions) (*T, error) {
	if _, err := c.beginOp(); err != nil {
		return nil, err
	}
	defer c.endOp()
	opts.MaxThrottleWait = c.maxThrottleWait
	opts.Logger = c.logger
	return callWithRetriesOnTransientErrors(ctx, fn, opts, &c.closed)
}

// SetNetworkAccess replaces the task's outbound network allowlist (domains + CIDRs).
func (c *taskCommandRouterClient) SetNetworkAccess(ctx context.Context, request *pb.TaskSetNetworkAccessRequest) error {
	_, err := callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*pb.TaskSetNetworkAccessResponse, error) {
		return c.stubValue.TaskSetNetworkAccess(authCtx, request)
	})
	return err
}

// SetExperimentalOutboundPolicy replaces the task's experimental outbound policy.
func (c *taskCommandRouterClient) SetExperimentalOutboundPolicy(ctx context.Context, request *pb.TaskSetExperimentalOutboundPolicyRequest) error {
	_, err := callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*pb.TaskSetExperimentalOutboundPolicyResponse, error) {
		return c.stubValue.TaskSetOutboundPolicy(authCtx, request)
	})
	return err
}

// MountDirectory mounts an image at a directory in the container.
func (c *taskCommandRouterClient) MountDirectory(ctx context.Context, request *pb.TaskMountDirectoryRequest) error {
	_, err := callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*emptypb.Empty, error) {
		return c.stubValue.TaskMountDirectory(authCtx, request)
	})
	return err
}

// UnmountDirectory unmounts a directory in the container.
func (c *taskCommandRouterClient) UnmountDirectory(ctx context.Context, request *pb.TaskUnmountDirectoryRequest) error {
	_, err := callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*emptypb.Empty, error) {
		return c.stubValue.TaskUnmountDirectory(authCtx, request)
	})
	return err
}

// ReloadVolumes reloads all Volumes mounted in the task to reflect their latest committed state.
//
// timeout is the client-side deadline. If the reload does not complete within
// this window, the call is cancelled and a TimeoutError is returned.
func (c *taskCommandRouterClient) ReloadVolumes(ctx context.Context, request *pb.TaskReloadVolumesRequest, timeout time.Duration) error {
	overallDeadline := time.Now().Add(timeout)
	opts := defaultRetryOptions()
	opts.ExcludeCodes = []codes.Code{codes.DeadlineExceeded, codes.Canceled}
	opts.Deadline = &overallDeadline
	_, err := callCommandRouterWithRetries(ctx, c, func(ctx context.Context) (*pb.TaskReloadVolumesResponse, error) {
		remaining := time.Until(overallDeadline)
		callCtx, cancel := context.WithTimeout(ctx, remaining)
		defer cancel()
		return callWithAuthRetry(callCtx, c, func(authCtx context.Context) (*pb.TaskReloadVolumesResponse, error) {
			return c.stubValue.TaskReloadVolumes(authCtx, request)
		})
	}, opts)
	if err != nil && (errors.Is(err, errDeadlineExceeded) || time.Now().After(overallDeadline)) {
		return TimeoutError{Exception: "Timeout expired"}
	}
	return err
}

// SnapshotDirectory snapshots a directory into a new image.
//
// Mirrors SnapshotFilesystem: `timeout` is the overall budget across all
// retry attempts. Each attempt receives the *remaining* budget as its
// per-call gRPC deadline; any error observed at or after the deadline
// is translated into a TimeoutError. Errors observed *before* the
// deadline (including a caller-driven ctx cancellation) are propagated
// unchanged.
func (c *taskCommandRouterClient) SnapshotDirectory(ctx context.Context, request *pb.TaskSnapshotDirectoryRequest, timeout time.Duration) (*pb.TaskSnapshotDirectoryResponse, error) {
	overallDeadline := time.Now().Add(timeout)
	opts := defaultRetryOptions()
	opts.ExcludeCodes = []codes.Code{codes.DeadlineExceeded, codes.Canceled}
	opts.Deadline = &overallDeadline
	resp, err := callCommandRouterWithRetries(ctx, c, func(ctx context.Context) (*pb.TaskSnapshotDirectoryResponse, error) {
		remaining := time.Until(overallDeadline)
		callCtx, cancel := context.WithTimeout(ctx, remaining)
		defer cancel()
		return callWithAuthRetry(callCtx, c, func(authCtx context.Context) (*pb.TaskSnapshotDirectoryResponse, error) {
			return c.stubValue.TaskSnapshotDirectory(authCtx, request)
		})
	}, opts)
	if err != nil && (errors.Is(err, errDeadlineExceeded) || time.Now().After(overallDeadline)) {
		return nil, TimeoutError{Exception: "Timeout expired"}
	}
	return resp, err
}

// SnapshotFilesystem snapshots the full container filesystem into a new image.
//
// `timeout` is the overall budget across all retry attempts: each
// attempt receives the *remaining* budget as its per-call gRPC
// deadline, and retries are aborted once the deadline elapses (rather
// than granting another fresh full window). DeadlineExceeded / Canceled
// responses are excluded from retries so the deadline isn't reset by
// another attempt.
//
// Any error observed at or after the deadline is translated into a
// TimeoutError. Errors observed *before* the deadline are propagated
// unchanged — that includes the caller's own ctx cancellation (which
// grpc-go surfaces as codes.Canceled), so callers see their cancel
// rather than a misleading timeout.
func (c *taskCommandRouterClient) SnapshotFilesystem(ctx context.Context, request *pb.TaskSnapshotFilesystemRequest, timeout time.Duration) (*pb.TaskSnapshotFilesystemResponse, error) {
	overallDeadline := time.Now().Add(timeout)
	opts := defaultRetryOptions()
	opts.ExcludeCodes = []codes.Code{codes.DeadlineExceeded, codes.Canceled}
	opts.Deadline = &overallDeadline
	resp, err := callCommandRouterWithRetries(ctx, c, func(ctx context.Context) (*pb.TaskSnapshotFilesystemResponse, error) {
		// Per-call timeout = remaining budget on the overall deadline.
		// A zero or negative remaining time would still create a usable
		// (already-expired) context, which grpc-go reports as DeadlineExceeded.
		remaining := time.Until(overallDeadline)
		callCtx, cancel := context.WithTimeout(ctx, remaining)
		defer cancel()
		return callWithAuthRetry(callCtx, c, func(authCtx context.Context) (*pb.TaskSnapshotFilesystemResponse, error) {
			return c.stubValue.TaskSnapshotFilesystem(authCtx, request)
		})
	}, opts)
	if err != nil && (errors.Is(err, errDeadlineExceeded) || time.Now().After(overallDeadline)) {
		return nil, TimeoutError{Exception: "Timeout expired"}
	}
	return resp, err
}

// SnapshotMemory snapshots the memory and filesystem of the container.
func (c *taskCommandRouterClient) SnapshotMemory(ctx context.Context, request *pb.TaskSnapshotMemoryRequest, timeout time.Duration) (*pb.TaskSnapshotMemoryResponse, error) {
	overallDeadline := time.Now().Add(timeout)
	opts := defaultRetryOptions()
	opts.ExcludeCodes = []codes.Code{codes.DeadlineExceeded, codes.Canceled}
	opts.Deadline = &overallDeadline
	resp, err := callCommandRouterWithRetries(ctx, c, func(ctx context.Context) (*pb.TaskSnapshotMemoryResponse, error) {
		remaining := time.Until(overallDeadline)
		callCtx, cancel := context.WithTimeout(ctx, remaining)
		defer cancel()
		return callWithAuthRetry(callCtx, c, func(authCtx context.Context) (*pb.TaskSnapshotMemoryResponse, error) {
			return c.stubValue.TaskSnapshotMemory(authCtx, request)
		})
	}, opts)
	if err != nil && (errors.Is(err, errDeadlineExceeded) || time.Now().After(overallDeadline)) {
		return nil, TimeoutError{Exception: "Timeout expired"}
	}
	return resp, err
}

// SandboxWaitUntilReady waits until the Sandbox is ready.
func (c *taskCommandRouterClient) SandboxWaitUntilReady(ctx context.Context, taskID string, timeout time.Duration) (*pb.SandboxWaitUntilReadyTcrResponse, error) {
	opts := defaultRetryOptions()
	overallDeadline := time.Now().Add(timeout)
	opts.Deadline = &overallDeadline

	resp, err := callCommandRouterWithRetries(ctx, c, func(ctx context.Context) (*pb.SandboxWaitUntilReadyTcrResponse, error) {
		remaining := max(time.Until(overallDeadline), time.Millisecond)
		request := pb.SandboxWaitUntilReadyTcrRequest_builder{
			TaskId:  taskID,
			Timeout: float32(remaining.Seconds()),
		}.Build()
		callCtx, cancel := context.WithTimeout(ctx, remaining)
		defer cancel()
		return callWithAuthRetry(callCtx, c, func(authCtx context.Context) (*pb.SandboxWaitUntilReadyTcrResponse, error) {
			return c.stubValue.SandboxWaitUntilReady(authCtx, request)
		})
	}, opts)
	if err != nil {
		if errors.Is(err, errDeadlineExceeded) {
			return nil, TimeoutError{Exception: "Timeout expired"}
		}
		return nil, err
	}
	return resp, nil
}

// ContainerCreate creates an additional container in the task.
func (c *taskCommandRouterClient) ContainerCreate(ctx context.Context, request *pb.TaskContainerCreateRequest) (*pb.TaskContainerCreateResponse, error) {
	return callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*pb.TaskContainerCreateResponse, error) {
		return c.stubValue.TaskContainerCreate(authCtx, request)
	})
}

// ContainerGet returns the latest container associated with a logical name.
func (c *taskCommandRouterClient) ContainerGet(ctx context.Context, request *pb.TaskContainerGetRequest) (*pb.TaskContainerGetResponse, error) {
	return callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*pb.TaskContainerGetResponse, error) {
		return c.stubValue.TaskContainerGet(authCtx, request)
	})
}

// ContainerList lists containers associated with the task.
func (c *taskCommandRouterClient) ContainerList(ctx context.Context, request *pb.TaskContainerListRequest) (*pb.TaskContainerListResponse, error) {
	return callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*pb.TaskContainerListResponse, error) {
		return c.stubValue.TaskContainerList(authCtx, request)
	})
}

// ContainerTerminate terminates a tracked container.
func (c *taskCommandRouterClient) ContainerTerminate(ctx context.Context, request *pb.TaskContainerTerminateRequest) error {
	_, err := callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*pb.TaskContainerTerminateResponse, error) {
		return c.stubValue.TaskContainerTerminate(authCtx, request)
	})
	return err
}

// ContainerWait waits for a tracked container to reach a terminal result.
func (c *taskCommandRouterClient) ContainerWait(ctx context.Context, request *pb.TaskContainerWaitRequest) (*pb.TaskContainerWaitResponse, error) {
	return callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*pb.TaskContainerWaitResponse, error) {
		return c.stubValue.TaskContainerWait(authCtx, request)
	})
}

// ExecStart starts a command execution.
func (c *taskCommandRouterClient) ExecStart(ctx context.Context, request *pb.TaskExecStartRequest) (*pb.TaskExecStartResponse, error) {
	// The first failure after which the command may have started: the request
	// may have reached the router. Retrying is only safe on the same task,
	// where the router dedupes on the exec ID.
	var maybeStartedErr error
	response, err := callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*pb.TaskExecStartResponse, error) {
		response, err := c.stubValue.TaskExecStart(authCtx, request)
		if _, retryable := commandRouterRetryableCodes[status.Code(err)]; retryable && !requestNotStarted(err) && maybeStartedErr == nil {
			maybeStartedErr = err
		}
		return response, err
	})
	// NotFound, a shutdown rejection and a request the task never started mean the last attempt didn't start the
	// command, but an earlier one may have. Report that one, so the caller
	// doesn't start the command a second time on another task.
	if err != nil && maybeStartedErr != nil && (status.Code(err) == codes.NotFound || hasShuttingDownMarker(err) || requestNotStarted(err)) {
		return nil, maybeStartedErr
	}
	return response, err
}

// taskErrorDetail returns the TaskErrorDetail in err's status, or nil without
// one.
func taskErrorDetail(err error) *pb.TaskErrorDetail {
	st, ok := status.FromError(err)
	if !ok {
		return nil
	}
	for _, detail := range st.Details() {
		if d, ok := detail.(*pb.TaskErrorDetail); ok {
			return d
		}
	}
	return nil
}

func requestNotStarted(err error) bool {
	return taskErrorDetail(err).GetRequestProgress() == pb.TaskErrorDetail_REQUEST_PROGRESS_NOT_STARTED
}

// ExecStdinWrite writes data to stdin of an exec.
func (c *taskCommandRouterClient) ExecStdinWrite(ctx context.Context, taskID, execID string, offset uint64, data []byte, eof bool) error {
	request := pb.TaskExecStdinWriteRequest_builder{
		TaskId: taskID,
		ExecId: execID,
		Offset: offset,
		Data:   data,
		Eof:    eof,
	}.Build()

	_, err := callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*pb.TaskExecStdinWriteResponse, error) {
		return c.stubValue.TaskExecStdinWrite(authCtx, request)
	})
	return err
}

// ExecStdinStatus returns the current stdin write status for an exec'd
// command, to support resuming a stdin stream from the right offset.
//
// Evicts any in-flight stdin stream for the exec.
func (c *taskCommandRouterClient) ExecStdinStatus(ctx context.Context, taskID, execID string) (*pb.TaskExecStdinStatusResponse, error) {
	if _, err := c.beginOp(); err != nil {
		return nil, err
	}
	defer c.endOp()
	return c.execStdinStatus(ctx, taskID, execID)
}

func (c *taskCommandRouterClient) execStdinStatus(ctx context.Context, taskID, execID string) (*pb.TaskExecStdinStatusResponse, error) {
	request := pb.TaskExecStdinStatusRequest_builder{
		TaskId: taskID,
		ExecId: execID,
	}.Build()

	opts := defaultRetryOptions()
	opts.MaxThrottleWait = c.maxThrottleWait
	opts.Logger = c.logger
	return callWithRetriesOnTransientErrors(ctx, func(ctx context.Context) (*pb.TaskExecStdinStatusResponse, error) {
		return callWithAuthRetry(ctx, c, func(authCtx context.Context) (*pb.TaskExecStdinStatusResponse, error) {
			return c.stubValue.TaskExecStdinStatus(authCtx, request)
		})
	}, opts, &c.closed)
}

// isStreamingStdinResumableCode reports whether a stdin stream attempt that
// failed with the given status code can be resumed. Adds Unauthenticated
// to the normal retryable codes, which is handled by refreshing the JWT
// between attempts rather than retrying in-stream.
func isStreamingStdinResumableCode(code codes.Code) bool {
	if code == codes.Unauthenticated {
		return true
	}
	_, ok := commandRouterRetryableCodes[code]
	return ok
}

// ExecStdinWriteStream streams source into the exec's stdin, with bounded
// resume on transient failures.
//
// On a resumable error, it queries ExecStdinStatus for
// the server's offset, seeks source to that point, and reopens the
// stream.
// Returns the total number of bytes streamed.
func (c *taskCommandRouterClient) ExecStdinWriteStream(ctx context.Context, taskID, execID string, source io.ReadSeeker) (int64, error) {
	if _, err := c.beginOp(); err != nil {
		return 0, err
	}
	defer c.endOp()
	var offset uint64
	attempt := 0
	for {
		if _, err := source.Seek(int64(offset), io.SeekStart); err != nil {
			return 0, err
		}
		attemptErr := c.execStdinWriteStreamAttempt(ctx, taskID, execID, offset, source)
		if attemptErr == nil {
			return source.Seek(0, io.SeekCurrent)
		}

		st, ok := status.FromError(attemptErr)
		if !ok {
			// Non-status errors (e.g. local source read failures) are not resumable.
			return 0, attemptErr
		}
		if c.closed.Load() && st.Code() == codes.Canceled {
			return 0, ClientClosedError{Exception: "Unable to perform operation on a detached sandbox"}
		}
		if !isStreamingStdinResumableCode(st.Code()) {
			return 0, attemptErr
		}
		attempt++
		if attempt > streamingStdinMaxResumeAttempts {
			return 0, attemptErr
		}
		// There is no in-stream auth retry: refresh the JWT here so the next
		// resume attempt opens its stream with a fresh token.
		if st.Code() == codes.Unauthenticated {
			if refreshErr := c.refreshJwt(ctx); refreshErr != nil {
				return 0, refreshErr
			}
		}
		statusResp, statusErr := c.execStdinStatus(ctx, taskID, execID)
		if statusErr != nil {
			return 0, statusErr
		}
		if statusResp.GetClosed() {
			// If the server's byte count matches everything we streamed and the source is
			// exhausted, the upload completed and only the response was lost.
			currentPos, err := source.Seek(0, io.SeekCurrent)
			if err != nil {
				return 0, err
			}
			if statusResp.GetNumBytesWritten() == uint64(currentPos) {
				endPos, seekErr := source.Seek(0, io.SeekEnd)
				if seekErr != nil {
					return 0, seekErr
				}
				if endPos == currentPos {
					c.logger.DebugContext(ctx, "ExecStdinWriteStream completed but response was lost", "exec_id", execID, "error", attemptErr)
					return currentPos, nil
				}
			}
			return 0, attemptErr
		}
		offset = statusResp.GetNumBytesWritten()
		c.logger.DebugContext(ctx, "ExecStdinWriteStream resuming", "exec_id", execID, "offset", offset, "error", attemptErr)
	}
}

// execStdinWriteStreamAttempt performs a single client-streaming attempt:
// Start, Data chunks, then End (EOF). It does not retry; ExecStdinWriteStream
// owns resume.
func (c *taskCommandRouterClient) execStdinWriteStreamAttempt(ctx context.Context, taskID, execID string, offset uint64, source io.Reader) error {
	// Cancel the stream when bailing out before CloseAndRecv completes so an
	// abandoned attempt doesn't leak. A canceled stream ends without End,
	// which leaves stdin open server-side for resume.
	attemptCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	stream, err := c.stubValue.TaskExecStdinWriteStream(c.authContext(attemptCtx))
	if err != nil {
		return err
	}

	// When Send fails because the stream was aborted remotely, it returns
	// io.EOF and the actual result must be retrieved from CloseAndRecv. A nil
	// CloseAndRecv error means the server completed the RPC successfully, so
	// the attempt succeeded even though the final sends were not consumed.
	sendErrStatus := func(sendErr error) error {
		if errors.Is(sendErr, io.EOF) {
			_, recvErr := stream.CloseAndRecv()
			return recvErr
		}
		return sendErr
	}

	start := pb.TaskExecStdinWriteStreamRequest_builder{
		Start: pb.TaskExecStdinWriteStreamStart_builder{
			TaskId: taskID,
			ExecId: execID,
			Offset: offset,
		}.Build(),
	}.Build()
	if err := stream.Send(start); err != nil {
		return sendErrStatus(err)
	}

	buf := make([]byte, streamingStdinChunkSize)
	for {
		n, readErr := source.Read(buf)
		if n > 0 {
			msg := pb.TaskExecStdinWriteStreamRequest_builder{Data: buf[:n]}.Build()
			if err := stream.Send(msg); err != nil {
				return sendErrStatus(err)
			}
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			return readErr
		}
	}

	// The server closes the exec's stdin only on this explicit End message.
	// A stream that breaks before it leaves stdin open for resume.
	end := pb.TaskExecStdinWriteStreamRequest_builder{
		End: &pb.TaskExecStdinWriteStreamEnd{},
	}.Build()
	if err := stream.Send(end); err != nil {
		return sendErrStatus(err)
	}
	_, err = stream.CloseAndRecv()
	return err
}

// ExecTerminate requests a stop without waiting for the exec to exit.
func (c *taskCommandRouterClient) ExecTerminate(ctx context.Context, taskID, execID string) error {
	request := pb.TaskExecTerminateRequest_builder{
		TaskId: taskID,
		ExecId: execID,
	}.Build()
	_, err := callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*pb.TaskExecTerminateResponse, error) {
		return c.stubValue.TaskExecTerminate(authCtx, request)
	})
	return err
}

// execWaitWithHook waits for an exec to complete, invoking onTransientError on retryable failures.
func (c *taskCommandRouterClient) execWaitWithHook(
	ctx context.Context,
	taskID, execID string,
	deadline *time.Time,
	onTransientError func(ctx context.Context, code codes.Code) error,
) (*pb.TaskExecWaitResponse, error) {
	request := pb.TaskExecWaitRequest_builder{
		TaskId: taskID,
		ExecId: execID,
	}.Build()

	if deadline != nil && time.Now().After(*deadline) {
		return nil, ExecTimeoutError{Exception: fmt.Sprintf("deadline exceeded while waiting for exec %s", execID)}
	}

	opts := retryOptions{
		BaseDelay:        1 * time.Second, // Retry after 1s since total time is expected to be long.
		DelayFactor:      1,               // Fixed delay.
		MaxRetries:       nil,             // Retry forever.
		Deadline:         deadline,
		OnTransientError: onTransientError,
	}

	resp, err := callCommandRouterWithRetries(ctx, c, func(ctx context.Context) (*pb.TaskExecWaitResponse, error) {
		return callWithAuthRetry(ctx, c, func(authCtx context.Context) (*pb.TaskExecWaitResponse, error) {
			// Set a per-call timeout of 60 seconds
			callCtx, cancel := context.WithTimeout(authCtx, 60*time.Second)
			defer cancel()
			return c.stubValue.TaskExecWait(callCtx, request)
		})
	}, opts)

	if err != nil {
		st, ok := status.FromError(err)
		if (ok && st.Code() == codes.DeadlineExceeded) || errors.Is(err, errDeadlineExceeded) {
			return nil, ExecTimeoutError{Exception: fmt.Sprintf("deadline exceeded while waiting for exec %s", execID)}
		}
	}
	return resp, err
}

// ExecWait waits for an exec to complete and returns the exit code.
func (c *taskCommandRouterClient) ExecWait(ctx context.Context, taskID, execID string, deadline *time.Time) (*pb.TaskExecWaitResponse, error) {
	return c.execWaitWithHook(ctx, taskID, execID, deadline, nil)
}

const (
	stdioRetryInitialDelay = 10 * time.Millisecond
	stdioRetryDelayFactor  = 2.0
	stdioMaxRetries        = 10
)

type stdioRetry struct {
	client *taskCommandRouterClient

	delay            time.Duration
	retriesRemaining int
	didAuthRetry     bool
}

func newStdioRetry(c *taskCommandRouterClient) stdioRetry {
	return stdioRetry{
		client:           c,
		delay:            stdioRetryInitialDelay,
		retriesRemaining: stdioMaxRetries,
	}
}

func (s *stdioRetry) reset() {
	s.didAuthRetry = false
	s.delay = stdioRetryInitialDelay
	s.retriesRemaining = stdioMaxRetries
}

// recoverFrom determines whether or not to retry a failed open or read, and
// with what error if not. It waits out the backoff itself.
func (s *stdioRetry) recoverFrom(
	ctx context.Context,
	err error,
	beforeBackoff func(delay time.Duration) error,
	wrapCtxErr func(error) error,
) (retry bool, fatal error) {
	errStatus := status.Code(err)

	if errStatus == codes.Unauthenticated && !s.didAuthRetry {
		if refreshErr := s.client.refreshJwt(ctx); refreshErr != nil {
			return false, refreshErr
		}
		s.didAuthRetry = true
		return true, nil
	}
	if s.client.closed.Load() && errStatus == codes.Canceled {
		return false, ClientClosedError{Exception: "Unable to perform operation on a detached sandbox"}
	}
	if _, retryable := commandRouterRetryableCodes[errStatus]; !retryable || s.retriesRemaining <= 0 {
		return false, err
	}
	if beforeBackoff != nil {
		if giveUp := beforeBackoff(s.delay); giveUp != nil {
			return false, giveUp
		}
	}

	s.client.logger.DebugContext(ctx, "Retrying stdio read with delay", "delay", s.delay, "error", err)
	select {
	case <-ctx.Done():
		ctxErr := ctx.Err()
		if wrapCtxErr != nil {
			ctxErr = wrapCtxErr(ctxErr)
		}
		return false, ctxErr
	case <-time.After(s.delay):
	}
	s.delay = time.Duration(float64(s.delay) * stdioRetryDelayFactor)
	s.retriesRemaining--
	return true, nil
}

// execStdioReader reads one exec's stdout or stderr.
//
// Nothing is pulled from the wire until Read asks for it: the stream is opened
// by the first read and each chunk is fetched by the read that wants it. There
// is no goroutine behind this, and it holds nothing beyond the chunk it is
// handing over, so a caller who reads part of the output and stops leaves
// nothing running. What grpc-go has already received is still buffered under
// it. Wrap it in a bufio.Reader for read-ahead.
type execStdioReader struct {
	chunkReader
	stdioRetry

	taskID string
	execID string
	fd     pb.TaskExecStdioFileDescriptor

	// Set only when the exec has a deadline, in which case running past it is a
	// timeout rather than an ordinary cancellation.
	deadline    time.Time
	hasDeadline bool

	stream       grpc.ServerStreamingClient[pb.TaskExecStdioReadResponse]
	streamCancel context.CancelFunc
	// The connection this stream was opened on. If the client has since dialled
	// again the stream is stale, and reopening it is not a fault.
	streamGeneration uint64
	// Where the next read resumes, so a reopened stream picks up where the last
	// one left off rather than repeating output the caller has seen.
	offset uint64
}

// ExecStdioRead returns a reader over an exec's stdout or stderr.
func (c *taskCommandRouterClient) ExecStdioRead(
	ctx context.Context,
	taskID, execID string,
	fd pb.FileDescriptor,
	deadline *time.Time,
) io.ReadCloser {
	return c.execStdioReadAt(ctx, taskID, execID, fd, deadline, 0)
}

func (c *taskCommandRouterClient) execStdioReadAt(
	ctx context.Context,
	taskID, execID string,
	fd pb.FileDescriptor,
	deadline *time.Time,
	offset uint64,
) io.ReadCloser {
	ctx, cancel := context.WithCancel(ctx)
	r := &execStdioReader{
		stdioRetry: newStdioRetry(c),
		taskID:     taskID,
		execID:     execID,
		offset:     offset,
	}
	r.ctx, r.cancel = ctx, cancel
	r.fetch, r.dropStream = r.fill, r.closeStream

	switch fd {
	case pb.FileDescriptor_FILE_DESCRIPTOR_STDOUT:
		r.fd = pb.TaskExecStdioFileDescriptor_TASK_EXEC_STDIO_FILE_DESCRIPTOR_STDOUT
	case pb.FileDescriptor_FILE_DESCRIPTOR_STDERR:
		r.fd = pb.TaskExecStdioFileDescriptor_TASK_EXEC_STDIO_FILE_DESCRIPTOR_STDERR
	case pb.FileDescriptor_FILE_DESCRIPTOR_INFO, pb.FileDescriptor_FILE_DESCRIPTOR_UNSPECIFIED:
		r.err = fmt.Errorf("unsupported file descriptor: %v", fd)
	default:
		r.err = fmt.Errorf("invalid file descriptor: %v", fd)
	}

	if deadline != nil {
		r.deadline, r.hasDeadline = *deadline, true
		r.ctx, r.cancel = context.WithDeadline(ctx, *deadline)
	}
	return r
}

func (r *execStdioReader) closeStream() {
	if r.streamCancel != nil {
		r.streamCancel()
		r.streamCancel = nil
	}
	r.stream = nil
}

// fill pulls the next chunk into pending, opening or reopening the stream as it
// needs to. It returns io.EOF once the output is finished.
func (r *execStdioReader) fill() error {
	// A read in progress is what keeps the client in use. Between reads it may
	// go idle and give its connection back, taking this stream with it; the
	// next read dials again and reopens where it left off.
	generation, err := r.client.beginOp()
	if err != nil {
		return err
	}
	defer r.client.endOp()

	for {
		if err := r.ctx.Err(); err != nil {
			return r.contextErr(err)
		}

		if r.stream != nil && r.streamGeneration != generation {
			// The connection was released between reads. Reopen on the current
			// one without touching the stream that belonged to the old one.
			r.closeStream()
		}

		if r.stream == nil {
			if err := r.openStream(generation); err != nil {
				if retry, fatal := r.recoverFrom(err); !retry {
					return fatal
				}
				continue
			}
		}

		item, err := r.stream.Recv()
		if err == io.EOF {
			return io.EOF
		}
		if err != nil {
			r.closeStream()
			if retry, fatal := r.recoverFrom(err); !retry {
				return fatal
			}
			continue
		}

		r.reset()
		r.offset += uint64(len(item.GetData()))
		// One chunk per message, and fill only runs with pending empty, so the
		// chunk replaces it. The log reader concatenates instead because a
		// batch there carries several items.
		r.pending = item.GetData()
		return nil
	}
}

func (r *execStdioReader) openStream(generation uint64) error {
	streamCtx, cancel := context.WithCancel(r.ctx)
	stream, err := r.client.stubValue.TaskExecStdioRead(
		r.client.authContext(streamCtx),
		pb.TaskExecStdioReadRequest_builder{
			TaskId:         r.taskID,
			ExecId:         r.execID,
			Offset:         r.offset,
			FileDescriptor: r.fd,
		}.Build(),
	)
	if err != nil {
		cancel()
		return err
	}
	r.stream, r.streamCancel = stream, cancel
	r.streamGeneration = generation
	return nil
}

// recoverFrom says whether a failed open or read is worth another go, and with
// what error if it is not. It waits out the backoff itself.
func (r *execStdioReader) recoverFrom(err error) (retry bool, fatal error) {
	return r.stdioRetry.recoverFrom(r.ctx, err, func(delay time.Duration) error {
		// Sleeping past the exec's deadline is a timeout, not a retry.
		if r.hasDeadline && time.Until(r.deadline) <= delay {
			return r.timeoutErr()
		}
		return nil
	}, r.contextErr)
}

func (r *execStdioReader) contextErr(err error) error {
	if r.hasDeadline && errors.Is(err, context.DeadlineExceeded) {
		return r.timeoutErr()
	}
	return err
}

func (r *execStdioReader) timeoutErr() error {
	return ExecTimeoutError{
		Exception: fmt.Sprintf("deadline exceeded while streaming stdio for exec %s", r.execID),
	}
}

// sandboxStdioReader reads a V2 Sandbox's stdout or stderr.
type sandboxStdioReader struct {
	chunkReader
	stdioRetry

	taskID string
	fd     pb.SandboxStdioFileDescriptor

	stream       grpc.ServerStreamingClient[pb.SandboxStdioReadV2Response]
	streamCancel context.CancelFunc
	// The connection this stream was opened on.
	streamGeneration uint64
	// Where the next read resumes, so a reopened stream picks up where the last
	// one left off rather than repeating output the caller has seen.
	offset int64
}

// SandboxStdioReadV2 returns a reader over a V2 Sandbox's stdout or stderr.
func (c *taskCommandRouterClient) SandboxStdioReadV2(
	ctx context.Context,
	taskID string,
	fd pb.FileDescriptor,
) io.ReadCloser {
	ctx, cancel := context.WithCancel(ctx)
	r := &sandboxStdioReader{
		stdioRetry: newStdioRetry(c),
		taskID:     taskID,
	}
	r.ctx, r.cancel = ctx, cancel
	r.fetch, r.dropStream = r.fill, r.closeStream

	switch fd {
	case pb.FileDescriptor_FILE_DESCRIPTOR_STDOUT:
		r.fd = pb.SandboxStdioFileDescriptor_SANDBOX_STDIO_FILE_DESCRIPTOR_STDOUT
	case pb.FileDescriptor_FILE_DESCRIPTOR_STDERR:
		r.fd = pb.SandboxStdioFileDescriptor_SANDBOX_STDIO_FILE_DESCRIPTOR_STDERR
	case pb.FileDescriptor_FILE_DESCRIPTOR_INFO, pb.FileDescriptor_FILE_DESCRIPTOR_UNSPECIFIED:
		r.err = fmt.Errorf("unsupported file descriptor: %v", fd)
	default:
		r.err = fmt.Errorf("invalid file descriptor: %v", fd)
	}
	return r
}

func (r *sandboxStdioReader) closeStream() {
	if r.streamCancel != nil {
		r.streamCancel()
		r.streamCancel = nil
	}
	r.stream = nil
}

// fill pulls the next chunk into pending, opening or reopening the stream as it
// needs to. It returns io.EOF once the output is finished.
func (r *sandboxStdioReader) fill() error {
	generation, err := r.client.beginOp()
	if err != nil {
		return err
	}
	defer r.client.endOp()

	for {
		if err := r.ctx.Err(); err != nil {
			return err
		}

		if r.stream != nil && r.streamGeneration != generation {
			// The connection was released between reads. Reopen on the current
			// one without touching the stream that belonged to the old one.
			r.closeStream()
		}

		opened := false
		if r.stream == nil {
			if err := r.openStream(generation); err != nil {
				if retry, fatal := r.recoverFrom(err); !retry {
					return fatal
				}
				continue
			}
			opened = true
		}

		item, err := r.stream.Recv()
		if err == io.EOF {
			return io.EOF
		}
		if err != nil {
			r.closeStream()
			if retry, fatal := r.recoverFrom(err); !retry {
				return fatal
			}
			continue
		}

		data := item.GetData()
		if len(data) == 0 {
			return fmt.Errorf("received empty message streaming stdio from Sandbox %s", r.client.sandboxID)
		}
		if opened {
			if dropped := int64(item.GetStartingOffset()) - r.offset; dropped > 0 {
				r.client.logger.WarnContext(r.ctx,
					"V2 Sandbox stdio: dropped bytes. Only the most recent portion of output is retained",
					"sandbox_id", r.client.sandboxID, "dropped_bytes", dropped)
			}
			r.offset = int64(item.GetStartingOffset())
		}

		r.reset()
		r.offset += int64(len(data))
		r.pending = data
		return nil
	}
}

func (r *sandboxStdioReader) openStream(generation uint64) error {
	streamCtx, cancel := context.WithCancel(r.ctx)
	stream, err := r.client.stubValue.SandboxStdioReadV2(
		r.client.authContext(streamCtx),
		pb.SandboxStdioReadV2Request_builder{
			TaskId:         r.taskID,
			Offset:         uint64(r.offset),
			FileDescriptor: r.fd,
		}.Build(),
	)
	if err != nil {
		cancel()
		return err
	}
	r.stream, r.streamCancel = stream, cancel
	r.streamGeneration = generation
	return nil
}

func (r *sandboxStdioReader) recoverFrom(err error) (retry bool, fatal error) {
	return r.stdioRetry.recoverFrom(r.ctx, err, nil, nil)
}

// SandboxStdinWriteV2 writes data to stdin of a V2 Sandbox's entrypoint process.
func (c *taskCommandRouterClient) SandboxStdinWriteV2(ctx context.Context, taskID string, offset uint64, data []byte, eof bool) error {
	request := pb.SandboxStdinWriteV2Request_builder{
		TaskId: taskID,
		Offset: offset,
		Data:   data,
		Eof:    eof,
	}.Build()

	_, err := callCommandRouterUnary(ctx, c, func(authCtx context.Context) (*pb.SandboxStdinWriteV2Response, error) {
		return c.stubValue.SandboxStdinWriteV2(authCtx, request)
	})
	return err
}
