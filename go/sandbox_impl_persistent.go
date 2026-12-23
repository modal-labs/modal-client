package modal

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync"
	"time"

	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

// Default lifetime limits of each session of a persistent Sandbox. A session
// that hits one is paused.
const (
	persistentSandboxSessionTimeout     = 60 * time.Minute
	persistentSandboxSessionIdleTimeout = 5 * time.Minute
)

// The experimental options that set the session timeout and session idle
// timeout of a persistent Sandbox, in whole seconds.
const (
	sessionTimeoutOption     = "persistent_sandbox_session_timeout"
	sessionIdleTimeoutOption = "persistent_sandbox_session_idle_timeout"
)

// How long a session lets running commands finish before it stops, by
// default and at most.
const (
	persistentSandboxDrainTimeout    = time.Minute
	persistentSandboxMaxDrainTimeout = 10 * time.Minute
)

// The experimental option that sets a persistent Sandbox's drain timeout, in
// whole seconds.
const drainTimeoutSecsOption = "drain_timeout_secs"

// The experimental option that resumes a paused persistent Sandbox when a
// client connects to one of its encrypted ports.
const resumeOnConnectOption = "resume_on_connect"

// persistentDrainTimeout returns the drain timeout the "drain_timeout_secs"
// experimental option sets, or the default when it is unset.
func persistentDrainTimeout(options map[string]any) (time.Duration, error) {
	drainTimeout, err := persistentOptionDuration(options, drainTimeoutSecsOption, persistentSandboxDrainTimeout)
	if err != nil {
		return 0, err
	}
	if drainTimeout > persistentSandboxMaxDrainTimeout {
		return 0, InvalidError{Exception: fmt.Sprintf(`Experimental option "drain_timeout_secs" must be between 1 and %d, got %d.`, int(persistentSandboxMaxDrainTimeout/time.Second), int(drainTimeout/time.Second))}
	}
	return drainTimeout, nil
}

// persistentOptionDuration returns the duration the experimental option name
// sets, a positive whole number of seconds, or def when it is unset.
func persistentOptionDuration(options map[string]any, name string, def time.Duration) (time.Duration, error) {
	value, set := options[name]
	if !set {
		return def, nil
	}
	secs, ok := value.(int)
	if !ok {
		return 0, InvalidError{Exception: fmt.Sprintf(`Experimental option %q must be an int, got %T.`, name, value)}
	}
	if secs <= 0 {
		return 0, InvalidError{Exception: fmt.Sprintf(`Experimental option %q must be positive, got %d.`, name, secs)}
	}
	return time.Duration(secs) * time.Second, nil
}

// Resuming is unavailable while the previous session drains and saves its
// state, or another resume is in progress, so it is retried for the longest
// drain plus time to save the state.
const persistentResumeRetryTimeout = persistentSandboxMaxDrainTimeout + 10*time.Minute

// Pausing is unavailable while a session is starting, so it is retried this
// long.
const persistentPauseRetryTimeout = 120 * time.Second

// Busy retries back off between these delays.
const (
	persistentBusyRetryMinDelay = time.Second
	persistentBusyRetryMaxDelay = 10 * time.Second
)

const (
	// Maximum delay honored from a server poll_after_ms hint.
	persistentMaxPollAfter = 30 * time.Second
	// Client timeout for ~50s server-side long-poll RPCs (WaitStart / WaitStop).
	persistentLongPollTimeout = 65 * time.Second
	// Default delay between SxSandboxResume retries on wait_resume when poll_after_ms is omitted.
	persistentDefaultWaitResumeDelay = time.Second
)

func persistentPollSleep(wait *pb.SxSandboxSessionWait, hasDeadline bool, deadline time.Time, def time.Duration) time.Duration {
	delay := def
	if wait.HasPollAfterMs() {
		delay = time.Duration(wait.GetPollAfterMs()) * time.Millisecond
	}
	delay = min(max(delay, 0), persistentMaxPollAfter)
	if hasDeadline {
		delay = min(delay, max(time.Until(deadline), 0))
	}
	return delay
}

func persistentWaitContext(ctx context.Context, hasDeadline bool, deadline time.Time, firstAttempt bool) (context.Context, context.CancelFunc, time.Duration, []grpc.CallOption) {
	if !hasDeadline {
		callCtx, cancel := context.WithTimeout(ctx, persistentLongPollTimeout)
		return callCtx, cancel, persistentLongPollTimeout, nil
	}
	remaining := time.Until(deadline)
	if remaining <= 0 && firstAttempt {
		// Caller requested an immediate probe (timeout=0): allow one quick RPC to observe an already-settled state.
		callCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
		return callCtx, cancel, 0, []grpc.CallOption{noCallRetries()}
	}
	if remaining < time.Millisecond {
		remaining = time.Millisecond
	}
	timeout := min(persistentLongPollTimeout, remaining)
	callCtx, cancel := context.WithTimeout(ctx, timeout)
	return callCtx, cancel, remaining, nil
}

func isDeadlineExceeded(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var te TimeoutError
	if errors.As(err, &te) {
		return true
	}
	return status.Code(err) == codes.DeadlineExceeded
}

func sleepWithContext(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

// retryWhileBusy calls call until it succeeds, retrying retryable errors until
// deadline. Only for calls that are idempotent. It backs off on its own, so
// call should disable the client's per-call retries.
func retryWhileBusy[T any](ctx context.Context, deadline time.Time, call func() (T, error)) (T, error) {
	delay := persistentBusyRetryMinDelay
	for {
		resp, err := call()
		if err == nil || !isRetryableGrpc(err) || ctx.Err() != nil || time.Now().After(deadline) {
			return resp, err
		}
		select {
		case <-ctx.Done():
			var zero T
			return zero, ctx.Err()
		case <-time.After(delay):
		}
		delay = min(delay*2, persistentBusyRetryMaxDelay)
	}
}

// noCallRetries disables the client's per-call retries.
func noCallRetries() retryCallOption {
	retries := 0
	return retryCallOption{retries: &retries}
}

// How often wait checks whether the persistent Sandbox has been terminated.
const persistentWaitPollInterval = time.Second

var persistentTerminatedResult = pb.GenericResult_builder{Status: pb.GenericResult_GENERIC_STATUS_TERMINATED}.Build()

// isNonRecoverableError reports errors caused by the caller rather than by the
// session, which a new session can't fix.
func isNonRecoverableError(err error) bool {
	var invalid InvalidError
	var terminated SandboxTerminatedError
	var closed ClientClosedError
	return errors.As(err, &invalid) || errors.As(err, &terminated) || errors.As(err, &closed)
}

// hasShuttingDownMarker reports whether err carries TaskShuttingDown: the
// session was shutting down and never started the failed request.
func hasShuttingDownMarker(err error) bool {
	st, ok := status.FromError(err)
	if !ok {
		return false
	}
	for _, detail := range st.Details() {
		if _, ok := detail.(*pb.TaskShuttingDown); ok {
			return true
		}
	}
	return false
}

// sessionStopping reports whether the server said the session takes no new
// work.
func sessionStopping(err error) bool {
	if hasShuttingDownMarker(err) {
		return true
	}
	switch taskErrorDetail(err).GetTaskState() {
	case pb.TaskErrorDetail_TASK_STATE_DRAINING,
		pb.TaskErrorDetail_TASK_STATE_TEARING_DOWN,
		pb.TaskErrorDetail_TASK_STATE_FINISHED:
		return true
	}
	return false
}

func canReportPaused(err error) bool {
	return sessionStopping(err) || !isNonRecoverableError(err)
}

type sessionLivenessChecker func(ctx context.Context, markExpired bool) error

// Liveness probe cadence for persistent Sandbox ExecWait calls.
// Package vars so unit tests can shorten the elapsed-time probe window.
var (
	livenessTimeProbeInitial = 60 * time.Second
	livenessTimeProbeMax     = 300 * time.Second
)

// Per-call timeout for advisory session liveness probes (WaitStart with wait_until_ready=false).
const persistentLivenessProbeTimeout = 10 * time.Second

// persistentCommandRouterClient wraps a taskCommandRouterClient to surface
// persistent Sandbox session pause or termination during in-flight ExecWait
// and ExecTerminate calls.
type persistentCommandRouterClient struct {
	*taskCommandRouterClient
	checkSessionAlive sessionLivenessChecker
	isHandleClosed    func() bool
}

func (c *persistentCommandRouterClient) ExecTerminate(ctx context.Context, taskID, execID string) error {
	err := c.taskCommandRouterClient.ExecTerminate(ctx, taskID, execID)
	if err == nil {
		return nil
	}
	var closedErr ClientClosedError
	if errors.As(err, &closedErr) {
		if c.isHandleClosed == nil || !c.isHandleClosed() {
			if checkErr := c.checkSessionAlive(ctx, false); checkErr != nil {
				return checkErr
			}
		}
		return err
	}
	st, ok := status.FromError(err)
	if ok && ctx.Err() == nil && (st.Code() == codes.NotFound ||
		st.Code() == codes.FailedPrecondition ||
		st.Code() == codes.Unavailable ||
		st.Code() == codes.Internal ||
		st.Code() == codes.Unknown ||
		st.Code() == codes.Canceled ||
		st.Code() == codes.DeadlineExceeded) {
		if checkErr := c.checkSessionAlive(ctx, false); checkErr != nil {
			return checkErr
		}
	}
	return err
}

func (c *persistentCommandRouterClient) ExecWait(ctx context.Context, taskID, execID string, deadline *time.Time) (*pb.TaskExecWaitResponse, error) {
	checkAlive := func(probeParent context.Context, markExpired bool) error {
		probeCtx := probeParent
		var cancel context.CancelFunc
		if deadline != nil {
			if time.Now().After(*deadline) {
				return ExecTimeoutError{Exception: fmt.Sprintf("deadline exceeded while waiting for exec %s", execID)}
			}
			probeCtx, cancel = context.WithDeadline(probeParent, *deadline)
			defer cancel()
		}
		checkErr := c.checkSessionAlive(probeCtx, markExpired)
		if checkErr == nil && deadline != nil && probeCtx.Err() == context.DeadlineExceeded && probeParent.Err() == nil {
			return ExecTimeoutError{Exception: fmt.Sprintf("deadline exceeded while waiting for exec %s", execID)}
		}
		return checkErr
	}

	consecutiveTransient := 0
	nextLivenessProbe := 3
	livenessProbeGap := 3
	waitStarted := time.Now()
	timeProbeGap := livenessTimeProbeInitial
	nextTimeProbe := timeProbeGap
	onTransientError := func(ctx context.Context, code codes.Code) error {
		if code == codes.DeadlineExceeded {
			consecutiveTransient = 0
			nextLivenessProbe = 3
			livenessProbeGap = 3
		} else {
			consecutiveTransient++
		}
		elapsed := time.Since(waitStarted)
		failureDue := consecutiveTransient >= nextLivenessProbe
		timeDue := elapsed >= nextTimeProbe
		if !failureDue && !timeDue {
			return nil
		}
		if failureDue {
			livenessProbeGap = min(livenessProbeGap*2, 30)
			nextLivenessProbe = consecutiveTransient + livenessProbeGap
		}
		if timeDue {
			timeProbeGap = min(timeProbeGap*2, livenessTimeProbeMax)
		}
		nextTimeProbe = elapsed + timeProbeGap
		return checkAlive(ctx, false)
	}

	resp, err := c.execWaitWithHook(ctx, taskID, execID, deadline, onTransientError)
	if err != nil {
		var closedErr ClientClosedError
		if errors.As(err, &closedErr) {
			if c.isHandleClosed == nil || !c.isHandleClosed() {
				if checkErr := checkAlive(ctx, false); checkErr != nil {
					return nil, checkErr
				}
			}
			return nil, err
		}
		st, ok := status.FromError(err)
		if ok && (st.Code() == codes.NotFound || st.Code() == codes.FailedPrecondition) {
			if checkErr := checkAlive(ctx, false); checkErr != nil {
				return nil, checkErr
			}
		}
		return nil, err
	}
	if resp != nil && resp.GetStopReason() == pb.TaskExecStopReason_TASK_EXEC_STOP_REASON_TASK_SHUTDOWN {
		if checkErr := checkAlive(ctx, true); checkErr != nil {
			return nil, checkErr
		}
	}
	return resp, nil
}

// persistentSession pairs a session's V2 backend with its immutable generation.
type persistentSession struct {
	*sandboxImplV2
	generation int64
}

// sandboxImplPersistent backs a persistent Sandbox, whose object ID is the ID
// of the persistent Sandbox.
//
// Work that a new session can run resumes a stopped session, unless
// disableImplicitResume is set.
type sandboxImplPersistent struct {
	client *Client
	id     string // the persistent Sandbox ID
	// disableImplicitResume is set before the handle is shared and never changes.
	disableImplicitResume bool
	// implicitResumeMu lets concurrent operations share one implicit resume.
	implicitResumeMu sync.Mutex

	mu       sync.Mutex // protects metadata, session, sessionGeneration, discoveredGeneration, expired, closed
	metadata *pb.SxSandboxInfo
	// session is the current session, which this handle sends work to, keyed by
	// sessionGeneration. It may reject work at any time, since it can expire
	// without this handle knowing.
	session              *persistentSession
	sessionGeneration    int64
	discoveredGeneration int64
	// expired is set once this handle knows that the current session has
	// expired. Only adopting live access clears it.
	expired         bool
	closed          bool
	sessionLookupMu sync.Mutex
}

func newSandboxImplPersistent(client *Client, id string, info *pb.SxSandboxInfo) *sandboxImplPersistent {
	p := &sandboxImplPersistent{client: client, id: id, disableImplicitResume: client.profile.SandboxExplicitResume}
	if info != nil {
		p.applyMetadata(info, nil, false)
	}
	return p
}

// acquireLiveSession returns the current live session, discovering live access
// on cold attach. Returns SandboxPaused if the session is stopped or expired.
func (p *sandboxImplPersistent) acquireLiveSession(ctx context.Context) (*persistentSession, error) {
	if err := p.checkOpen(); err != nil {
		return nil, err
	}
	p.mu.Lock()
	if p.metadata.HasTerminatedAt() {
		err := p.terminatedError()
		p.mu.Unlock()
		return nil, err
	}
	if p.expired {
		p.mu.Unlock()
		return nil, persistentSessionPaused()
	}
	if p.session != nil {
		s := p.session
		p.mu.Unlock()
		return s, nil
	}
	p.mu.Unlock()

	p.sessionLookupMu.Lock()
	defer p.sessionLookupMu.Unlock()
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		return nil, ClientClosedError{Exception: "Unable to perform operation on a detached sandbox"}
	}
	if p.metadata.HasTerminatedAt() {
		err := p.terminatedError()
		p.mu.Unlock()
		return nil, err
	}
	if p.expired {
		p.mu.Unlock()
		return nil, persistentSessionPaused()
	}
	if p.session != nil {
		s := p.session
		p.mu.Unlock()
		return s, nil
	}
	discoveredGen := p.discoveredGeneration
	p.mu.Unlock()

	access, err := p.waitStart(ctx, discoveredGen, false, false, false, time.Time{})
	if err != nil {
		return nil, err
	}
	p.adoptAccess(access)
	return p.knownSession()
}

// resumeImplicitly returns a session that replaces stopped, resuming unless a
// concurrent operation already has.
func (p *sandboxImplPersistent) resumeImplicitly(ctx context.Context, stopped *persistentSession) (*persistentSession, error) {
	p.implicitResumeMu.Lock()
	defer p.implicitResumeMu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	session, err := p.knownSession()
	var paused SandboxPaused
	if err != nil && !errors.As(err, &paused) {
		return nil, err
	}
	if err == nil && session != stopped {
		return session, nil
	}
	p.mu.Lock()
	afterGen := p.sessionGeneration
	if afterGen == 0 {
		afterGen = p.discoveredGeneration
	}
	p.mu.Unlock()
	if err := p.resumeWithAfterGen(ctx, afterGen); err != nil {
		return nil, err
	}
	return p.knownSession()
}

// knownSession returns the current session without looking anything up.
func (p *sandboxImplPersistent) knownSession() (*persistentSession, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil, ClientClosedError{Exception: "Unable to perform operation on a detached sandbox"}
	}
	if p.metadata.HasTerminatedAt() {
		return nil, p.terminatedError()
	}
	if p.session == nil || p.expired {
		return nil, persistentSessionPaused()
	}
	return p.session, nil
}

// createSandboxPersistent creates a persistent Sandbox and returns the
// implementation for its first session.
func createSandboxPersistent(ctx context.Context, client *Client, app *App, image *Image, params *SandboxCreateParams) (sandboxImpl, error) {
	if params.Timeout != 0 || params.IdleTimeout != 0 {
		return nil, InvalidError{Exception: "Persistent Sandboxes manage their own session timeouts and don't support Timeout or IdleTimeout."}
	}
	if params.requestsGPU() || params.PTY {
		return nil, InvalidError{Exception: "GPUs and PTYs are not supported by persistent Sandboxes yet."}
	}
	if params.ExperimentalEnableSnapshot {
		return nil, InvalidError{Exception: "Memory snapshots are not supported by persistent Sandboxes."}
	}
	if len(params.Env) > 0 {
		return nil, InvalidError{Exception: "Env is not supported by persistent Sandboxes yet."}
	}
	if len(params.OutboundPolicy.ephemeralSecretRefs()) > 0 {
		return nil, InvalidError{Exception: "Ephemeral credentials are not supported by persistent Sandboxes yet."}
	}
	drainTimeout, err := persistentDrainTimeout(params.ExperimentalOptions)
	if err != nil {
		return nil, err
	}
	sessionTimeout, err := persistentOptionDuration(params.ExperimentalOptions, sessionTimeoutOption, persistentSandboxSessionTimeout)
	if err != nil {
		return nil, err
	}
	sessionIdleTimeout, err := persistentOptionDuration(params.ExperimentalOptions, sessionIdleTimeoutOption, persistentSandboxSessionIdleTimeout)
	if err != nil {
		return nil, err
	}

	image, err = image.Build(ctx, app, nil)
	if err != nil {
		return nil, err
	}

	resolvable := resolvableSecrets(params.Secrets)
	if err := hydrateSandboxSecrets(ctx, client, append(append(append([]*Secret{}, resolvable...), params.ExperimentalOutboundPolicy.secrets()...), params.OutboundPolicy.secrets()...), params.CloudBucketMounts); err != nil {
		return nil, err
	}
	// Every session is created from the same definition, so credentials must
	// live in server-side Secrets rather than inline in the request.
	sources, err := secretSources(params.Secrets, nil)
	if err != nil {
		return nil, err
	}
	for _, source := range sources {
		if source.HasEnv() {
			return nil, InvalidError{Exception: "Ephemeral credentials are not supported by persistent Sandboxes yet."}
		}
	}

	definitionParams := *params
	definitionParams.Secrets = resolvable
	definitionParams.Timeout = sessionTimeout
	definitionParams.IdleTimeout = sessionIdleTimeout
	definitionParams.drainTimeout = drainTimeout
	v2Req, err := buildSandboxCreateV2RequestProto(app.AppID, image.ImageID, definitionParams, sources)
	if err != nil {
		return nil, err
	}
	warnDeprecatedNetworkParams(ctx, client.logger, params)

	resp, err := client.cpClient.SxSandboxCreate(ctx, pb.SxSandboxCreateRequest_builder{
		AppId:      v2Req.GetAppId(),
		Definition: v2Req.GetDefinition(),
		Tags:       v2Req.GetTags(),
	}.Build())
	if err != nil {
		if st, ok := status.FromError(err); ok && st.Code() == codes.AlreadyExists {
			return nil, AlreadyExistsError{Exception: st.Message()}
		}
		return nil, err
	}
	client.logger.DebugContext(ctx, "Created persistent Sandbox",
		"persistent_sandbox_id", resp.GetSxId(),
		"sandbox_id", resp.GetSandboxId())
	impl := newSandboxImplPersistent(client, resp.GetSxId(), resp.GetSandbox())
	switch resp.WhichOutcome() {
	case pb.SxSandboxCreateResponse_Access_case:
		impl.adoptAccess(resp.GetAccess())
	case pb.SxSandboxCreateResponse_WaitStart_case:
		access, err := impl.waitStart(ctx, resp.GetWaitStart().GetGeneration(), false, true, false, time.Time{})
		if err != nil {
			var paused SandboxPaused
			var conflict ConflictError
			if errors.As(err, &paused) {
				// Session 1 stopped before the wait resolved (e.g. fast entrypoint or
				// concurrent pause); return the handle so callers retain the Sandbox ID.
				impl.mu.Lock()
				impl.sessionGeneration = resp.GetWaitStart().GetGeneration()
				impl.expired = true
				impl.mu.Unlock()
			} else if errors.As(err, &conflict) {
				return nil, ConflictError{Exception: fmt.Sprintf("Persistent Sandbox %s failed to start: %s", resp.GetSxId(), conflict.Exception)}
			} else {
				return nil, err
			}
		} else {
			impl.adoptAccess(access)
		}
	default:
		return nil, ExecutionError{Exception: "SxSandboxCreate returned unexpected empty outcome"}
	}
	return impl, nil
}

func (p *sandboxImplPersistent) sandboxID() string    { return p.id }
func (p *sandboxImplPersistent) modalClient() *Client { return p.client }

// currentSession returns the session operations are currently forwarded to.
func (p *sandboxImplPersistent) currentSession() *persistentSession {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.session
}

func (p *sandboxImplPersistent) isTerminated() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.metadata.HasTerminatedAt()
}

// Session lookup and resume

func persistentSessionPaused() SandboxPaused {
	return SandboxPaused{Exception: "The current Sandbox session has stopped or is shutting down. Call ExperimentalResume and retry."}
}

// maxResumesPerOperation is how many times one operation resumes a session
// that stopped while the operation was being sent.
const maxResumesPerOperation = 3

// run runs op on the session. Each time the session has stopped accepting
// work, it runs op on a resumed session. Another caller can pause a session
// that was just resumed, so the operation may resume more than once. With
// implicit resume disabled, or for session-bound work, a stopped session is
// reported instead.
func run[T any](
	ctx context.Context,
	p *sandboxImplPersistent,
	sessionBound bool,
	op func(session *persistentSession) (T, error),
) (T, error) {
	return runWithRetry(ctx, p, sessionBound, func(session *persistentSession) (T, bool, error) {
		result, err := op(session)
		return result, err != nil && canReportPaused(err), err
	})
}

func runWithRetry[T any](
	ctx context.Context,
	p *sandboxImplPersistent,
	sessionBound bool,
	op func(session *persistentSession) (T, bool, error),
) (T, error) {
	var zero T
	resumesLeft := maxResumesPerOperation
	tryResume := func(stopped *persistentSession) error {
		resumesLeft--
		if _, resumeErr := p.resumeImplicitly(ctx, stopped); resumeErr != nil {
			var resumePaused SandboxPaused
			if errors.As(resumeErr, &resumePaused) && resumesLeft > 0 {
				return nil
			}
			return resumeErr
		}
		return nil
	}
	for {
		session, err := p.acquireLiveSession(ctx)
		if err != nil {
			var paused SandboxPaused
			if !errors.As(err, &paused) || resumesLeft <= 0 || sessionBound || p.disableImplicitResume {
				return zero, err
			}
			if resumeErr := tryResume(p.currentSession()); resumeErr != nil {
				return zero, resumeErr
			}
			continue
		}
		result, canRetry, err := op(session)
		if err == nil || resumesLeft <= 0 || !canRetry {
			return result, err
		}
		checkErr := p.sessionError(ctx, session, err)
		var paused SandboxPaused
		if !errors.As(checkErr, &paused) || sessionBound || p.disableImplicitResume {
			return result, checkErr
		}
		if resumeErr := tryResume(session); resumeErr != nil {
			return result, resumeErr
		}
	}
}

func (p *sandboxImplPersistent) makeFetchAccess(generation int64) func(ctx context.Context) (*commandRouterAccess, error) {
	return func(ctx context.Context) (*commandRouterAccess, error) {
		access, err := p.waitStart(ctx, generation, false, false, false, time.Time{})
		if err != nil {
			return nil, err
		}
		cra := access.GetCommandRouterAccess()
		if cra == nil {
			return nil, ExecutionError{Exception: "SxSandboxSessionWaitStart returned access without command_router_access"}
		}
		return &commandRouterAccess{url: cra.GetUrl(), jwt: cra.GetJwt()}, nil
	}
}

func (p *sandboxImplPersistent) probeSessionLiveness(ctx context.Context, generation int64) (bool, error) {
	callCtx, cancel := context.WithTimeout(ctx, persistentLivenessProbeTimeout)
	resp, err := p.client.cpClient.SxSandboxSessionWaitStart(callCtx, pb.SxSandboxSessionWaitStartRequest_builder{
		SxId:           p.id,
		Generation:     generation,
		WaitUntilReady: false,
	}.Build(), noCallRetries())
	cancel()
	if err != nil {
		if status.Code(err) == codes.FailedPrecondition {
			p.mu.Lock()
			if p.sessionGeneration == generation {
				p.expired = true
			}
			p.mu.Unlock()
			return false, ConflictError{Exception: status.Convert(err).Message()}
		}
		// Swallow transient liveness lookup errors so callers preserve their retry/error behavior.
		return false, nil
	}
	outcome := resp.WhichOutcome()
	stopped := outcome == pb.SxSandboxSessionWaitStartResponse_WaitStop_case || outcome == pb.SxSandboxSessionWaitStartResponse_Stopped_case
	p.mu.Lock()
	sameGen := p.sessionGeneration == generation
	if sameGen && stopped {
		p.expired = true
	}
	p.mu.Unlock()
	if resp.GetSandbox() != nil && (sameGen || resp.GetSandbox().HasTerminatedAt()) {
		p.applyMetadata(resp.GetSandbox(), nil, false)
	}
	return stopped, nil
}

func (p *sandboxImplPersistent) makeCheckSessionAlive(generation int64) sessionLivenessChecker {
	return func(ctx context.Context, markExpired bool) error {
		if markExpired {
			p.mu.Lock()
			if p.sessionGeneration == generation {
				p.expired = true
			}
			p.mu.Unlock()
		}
		sessionStopped, err := p.probeSessionLiveness(ctx, generation)
		if err != nil {
			return err
		}
		if err := p.checkNotTerminated(); err != nil {
			return err
		}
		if sessionStopped || markExpired {
			return persistentSessionPaused()
		}
		return nil
	}
}

func (p *sandboxImplPersistent) adoptAccess(access *pb.SxSandboxSessionAccess) bool {
	var initAccess *commandRouterAccess
	if cra := access.GetCommandRouterAccess(); cra != nil {
		initAccess = &commandRouterAccess{url: cra.GetUrl(), jwt: cra.GetJwt()}
	}
	p.mu.Lock()
	previous := p.session
	prevGen := p.sessionGeneration
	gen := access.GetGeneration()
	if prevGen > 0 && gen < prevGen {
		// Never let a delayed response from an older generation replace a newer session.
		p.mu.Unlock()
		return false
	}
	p.sessionGeneration = gen
	if gen > p.discoveredGeneration {
		p.discoveredGeneration = gen
	}
	p.expired = false
	if previous != nil && prevGen == gen && previous.id == access.GetSbId() {
		p.mu.Unlock()
		previous.refreshSessionAccess(access.GetTaskId(), initAccess)
		return true
	}
	params := sandboxImplParams{
		taskID:                  access.GetTaskId(),
		initCommandRouterAccess: initAccess,
		fetchAccess:             p.makeFetchAccess(gen),
	}
	session := &persistentSession{
		sandboxImplV2: newSandboxImplV2(p.client, access.GetSbId(), params),
		generation:    gen,
	}
	p.session = session
	closed := p.closed
	p.mu.Unlock()
	if previous != nil {
		previous.close()
	}
	if closed {
		session.close()
	}
	return true
}

// longPoll runs call until it returns done=true or an error, bounding each
// attempt with persistentWaitContext, retrying long-poll rollovers and
// transient gRPC errors within deadline, and sleeping according to the
// returned wait hint between polls.
func longPoll[T any](
	ctx context.Context,
	hasDeadline bool,
	deadline time.Time,
	timeoutErr error,
	call func(callCtx context.Context, opts ...grpc.CallOption) (result T, wait *pb.SxSandboxSessionWait, done bool, err error),
) (T, error) {
	var zero T
	attempts := 0
	transientDelay := 100 * time.Millisecond
	for {
		if attempts > 0 && hasDeadline && !time.Now().Before(deadline) {
			return zero, timeoutErr
		}
		callCtx, cancel, remaining, opts := persistentWaitContext(ctx, hasDeadline, deadline, attempts == 0)
		attempts++
		result, wait, done, err := call(callCtx, opts...)
		cancel()
		if err != nil {
			if hasDeadline && ctx.Err() == nil {
				if isDeadlineExceeded(err) {
					if !time.Now().Before(deadline) {
						return zero, timeoutErr
					}
					if remaining > persistentLongPollTimeout {
						continue
					}
				}
				if isRetryableGrpc(err) && time.Now().Before(deadline) {
					sleep := min(transientDelay, max(time.Until(deadline), 0))
					if sleepErr := sleepWithContext(ctx, sleep); sleepErr != nil {
						return zero, sleepErr
					}
					transientDelay = min(transientDelay*2, 3*time.Second)
					continue
				}
			}
			return zero, err
		}
		transientDelay = 100 * time.Millisecond
		if done {
			return result, nil
		}
		if hasDeadline && !time.Now().Before(deadline) {
			return zero, timeoutErr
		}
		if err := sleepWithContext(ctx, persistentPollSleep(wait, hasDeadline, deadline, 0)); err != nil {
			return zero, err
		}
	}
}

func (p *sandboxImplPersistent) waitStart(ctx context.Context, generation int64, waitUntilReady bool, raiseOnStoppedError bool, hasDeadline bool, deadline time.Time) (*pb.SxSandboxSessionAccess, error) {
	timeoutErr := TimeoutError{Exception: fmt.Sprintf("Timed out waiting for persistent Sandbox %s to start.", p.id)}
	targetGen := generation
	return longPoll(ctx, hasDeadline, deadline, timeoutErr, func(callCtx context.Context, opts ...grpc.CallOption) (*pb.SxSandboxSessionAccess, *pb.SxSandboxSessionWait, bool, error) {
		resp, err := p.client.cpClient.SxSandboxSessionWaitStart(callCtx, pb.SxSandboxSessionWaitStartRequest_builder{
			SxId:           p.id,
			Generation:     targetGen,
			WaitUntilReady: waitUntilReady,
		}.Build(), opts...)
		if err != nil {
			if status.Code(err) == codes.FailedPrecondition || status.Code(err) == codes.Aborted {
				_ = p.refreshMetadata(ctx, p.currentSession())
				if termErr := p.checkNotTerminated(); termErr != nil {
					return nil, nil, false, termErr
				}
				return nil, nil, false, ConflictError{Exception: status.Convert(err).Message()}
			}
			return nil, nil, false, err
		}
		if resp.GetSandbox() != nil {
			p.applyMetadata(resp.GetSandbox(), nil, false)
		}
		switch resp.WhichOutcome() {
		case pb.SxSandboxSessionWaitStartResponse_Access_case:
			return resp.GetAccess(), nil, true, nil
		case pb.SxSandboxSessionWaitStartResponse_WaitStart_case:
			if g := resp.GetWaitStart().GetGeneration(); g != 0 {
				targetGen = g
			}
			return nil, resp.GetWaitStart(), false, nil
		case pb.SxSandboxSessionWaitStartResponse_WaitStop_case, pb.SxSandboxSessionWaitStartResponse_Stopped_case:
			var stoppedGen int64
			stoppedErr := ""
			if resp.WhichOutcome() == pb.SxSandboxSessionWaitStartResponse_WaitStop_case {
				stoppedGen = resp.GetWaitStop().GetGeneration()
			} else {
				stoppedGen = resp.GetStopped().GetGeneration()
				stoppedErr = resp.GetStopped().GetError()
			}
			if stoppedGen == 0 {
				stoppedGen = targetGen
			}
			p.mu.Lock()
			if stoppedGen > 0 && p.sessionGeneration == 0 && stoppedGen > p.discoveredGeneration {
				p.discoveredGeneration = stoppedGen
			}
			if p.sessionGeneration == 0 || p.sessionGeneration == stoppedGen {
				p.expired = true
			}
			p.mu.Unlock()
			if p.isTerminated() {
				if stoppedErr != "" {
					return nil, nil, false, SandboxTerminatedError{Exception: stoppedErr}
				}
				return nil, nil, false, p.terminatedError()
			}
			if raiseOnStoppedError && stoppedErr != "" {
				return nil, nil, false, RemoteError{Exception: stoppedErr}
			}
			return nil, nil, false, persistentSessionPaused()
		default:
			return nil, nil, false, ExecutionError{Exception: "SxSandboxSessionWaitStart returned unexpected empty outcome"}
		}
	})
}

func (p *sandboxImplPersistent) waitStop(ctx context.Context, generation int64, hasDeadline bool, deadline time.Time, timeoutErr error) (*pb.SxSandboxSessionStopped, error) {
	if timeoutErr == nil {
		timeoutErr = TimeoutError{Exception: fmt.Sprintf("Timed out waiting for persistent Sandbox %s to stop.", p.id)}
	}
	return longPoll(ctx, hasDeadline, deadline, timeoutErr, func(callCtx context.Context, opts ...grpc.CallOption) (*pb.SxSandboxSessionStopped, *pb.SxSandboxSessionWait, bool, error) {
		resp, err := p.client.cpClient.SxSandboxSessionWaitStop(callCtx, pb.SxSandboxSessionWaitStopRequest_builder{
			SxId:       p.id,
			Generation: generation,
		}.Build(), opts...)
		if err != nil {
			return nil, nil, false, err
		}
		if resp.GetSandbox() != nil {
			p.applyMetadata(resp.GetSandbox(), nil, false)
		}
		switch resp.WhichOutcome() {
		case pb.SxSandboxSessionWaitStopResponse_Stopped_case:
			return resp.GetStopped(), nil, true, nil
		case pb.SxSandboxSessionWaitStopResponse_WaitStop_case:
			return nil, resp.GetWaitStop(), false, nil
		default:
			return nil, nil, false, ExecutionError{Exception: "SxSandboxSessionWaitStop returned unexpected empty outcome"}
		}
	})
}

func (p *sandboxImplPersistent) sessionError(ctx context.Context, session *persistentSession, err error) error {
	if ctx.Err() != nil {
		return err
	}
	p.mu.Lock()
	current := p.session == session && !p.metadata.HasTerminatedAt()
	gen := p.sessionGeneration
	if current && sessionStopping(err) {
		p.expired = true
	}
	p.mu.Unlock()
	if current {
		if _, checkErr := p.probeSessionLiveness(ctx, gen); checkErr != nil {
			return checkErr
		}
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.metadata.HasTerminatedAt() {
		return p.terminatedError()
	}
	if p.session != session || p.expired {
		return persistentSessionPaused()
	}
	return err
}

func runErr(ctx context.Context, p *sandboxImplPersistent, sessionBound bool, op func(session *persistentSession) error) error {
	_, err := run(ctx, p, sessionBound, func(session *persistentSession) (struct{}, error) {
		return struct{}{}, op(session)
	})
	return err
}

// A status read may expire the session it observed. Only adopting access can
// choose a session.
func (p *sandboxImplPersistent) refreshMetadata(ctx context.Context, observed *persistentSession) error {
	resp, err := p.client.cpClient.SxSandboxGet(ctx, pb.SxSandboxGetRequest_builder{SxId: p.id}.Build())
	if err == nil {
		p.applyMetadata(resp.GetSandbox(), observed, false)
	}
	return err
}

func (p *sandboxImplPersistent) applyMetadata(info *pb.SxSandboxInfo, observed *persistentSession, resume bool) {
	if info == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	terminal := info.HasTerminatedAt()
	if p.metadata.HasTerminatedAt() && !terminal {
		return
	}
	if !terminal && !resume && observed != nil && observed != p.session {
		return
	}
	infoGen := info.GetGeneration()
	if p.sessionGeneration > 0 && infoGen > 0 && infoGen < p.sessionGeneration && !terminal {
		return
	}
	p.metadata = info
	if terminal {
		p.expired = true
		return
	}
	if p.sessionGeneration > 0 {
		if !resume && infoGen > p.sessionGeneration {
			p.expired = true
		}
	} else if infoGen > 0 {
		if p.discoveredGeneration == 0 {
			p.discoveredGeneration = infoGen
		} else if !resume && infoGen > p.discoveredGeneration {
			p.expired = true
		}
	}
}

func (p *sandboxImplPersistent) knownMetadata() *pb.SxSandboxInfo {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.metadata
}

func (p *sandboxImplPersistent) ensureMetadata(ctx context.Context) (*pb.SxSandboxInfo, error) {
	if info := p.knownMetadata(); info != nil {
		return info, nil
	}
	p.sessionLookupMu.Lock()
	defer p.sessionLookupMu.Unlock()
	if p.knownMetadata() == nil {
		if err := p.refreshMetadata(ctx, nil); err != nil {
			return nil, err
		}
	}
	return p.knownMetadata(), nil
}

func (p *sandboxImplPersistent) checkOpen() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return ClientClosedError{Exception: "Unable to perform operation on a detached sandbox"}
	}
	return nil
}

func (p *sandboxImplPersistent) terminatedError() error {
	return SandboxTerminatedError{Exception: fmt.Sprintf("Persistent Sandbox %s has been terminated.", p.id)}
}

func (p *sandboxImplPersistent) checkNotTerminated() error {
	if p.isTerminated() {
		return p.terminatedError()
	}
	return nil
}

// Operations

// Each session runs its own entrypoint, so the entrypoint's stdio streams
// can't follow one process across sessions. They fail when used.
var errPersistentStdioUnsupported = InvalidError{Exception: "Reading or writing the entrypoint's stdin, stdout or stderr isn't supported for persistent Sandboxes yet. Use Exec to run commands."}

func (p *sandboxImplPersistent) stdioUnsupported(context.Context) (string, *taskCommandRouterClient, error) {
	if err := p.checkOpen(); err != nil {
		return "", nil, err
	}
	return "", nil, errPersistentStdioUnsupported
}

func (p *sandboxImplPersistent) stdin() io.WriteCloser {
	return &sbStdinV2{getCommandRouter: p.stdioUnsupported}
}

func (p *sandboxImplPersistent) outputStream(fd pb.FileDescriptor) io.ReadCloser {
	return &lazyStreamReader{
		readCheck: p.checkOpen,
		initFunc: func() io.ReadCloser {
			return failedReader{err: errPersistentStdioUnsupported}
		},
	}
}

// getTags reads the tags the persistent Sandbox was created with. They never
// change, so reading them never resumes it.
func (p *sandboxImplPersistent) getTags(ctx context.Context) (map[string]string, error) {
	resp, err := p.client.cpClient.SxSandboxGet(ctx, pb.SxSandboxGetRequest_builder{
		SxId: p.id,
	}.Build())
	if err != nil {
		return nil, err
	}
	tags := make(map[string]string, len(resp.GetSandbox().GetTags()))
	for _, tag := range resp.GetSandbox().GetTags() {
		tags[tag.GetTagName()] = tag.GetTagValue()
	}
	return tags, nil
}

func (p *sandboxImplPersistent) setTags(ctx context.Context, tags map[string]string) error {
	return InvalidError{Exception: "The tags of a persistent Sandbox can't be changed; pass them to Sandboxes.Create instead."}
}

func (p *sandboxImplPersistent) setName(ctx context.Context, name string) error {
	return InvalidError{Exception: "The name of a persistent Sandbox can't be changed."}
}

// createConnectToken addresses the persistent Sandbox, not a session, so its
// tokens keep working across sessions and are created without resuming it.
func (p *sandboxImplPersistent) createConnectToken(ctx context.Context, port uint32, userMetadata string) (*SandboxCreateConnectCredentials, error) {
	resp, err := p.client.cpClient.SxSandboxCreateConnectToken(ctx, pb.SxSandboxCreateConnectTokenRequest_builder{
		SxId:         p.id,
		UserMetadata: userMetadata,
		Port:         &port,
	}.Build())
	if err != nil {
		return nil, err
	}
	return &SandboxCreateConnectCredentials{URL: resp.GetUrl(), Token: resp.GetToken()}, nil
}

func (p *sandboxImplPersistent) terminate(ctx context.Context) error {
	resp, err := p.client.cpClient.SxSandboxTerminate(ctx, pb.SxSandboxTerminateRequest_builder{
		SxId: p.id,
	}.Build())
	if err != nil {
		return err
	}
	p.applyMetadata(resp.GetSandbox(), nil, false)
	return nil
}

// pause stops the current session, which saves its state for the next resume,
// and optionally waits for it to stop.
//
// The session drains for up to the Sandbox's drain timeout first. It does
// nothing if the Sandbox is already paused. A paused Sandbox is never resumed
// in order to pause it.
func (p *sandboxImplPersistent) pause(ctx context.Context, wait bool) error {
	if err := p.checkNotTerminated(); err != nil {
		return err
	}
	observed := p.currentSession()
	req := pb.SxSandboxPauseRequest_builder{SxId: p.id}.Build()
	resp, err := retryWhileBusy(ctx, time.Now().Add(persistentPauseRetryTimeout), func() (*pb.SxSandboxPauseResponse, error) {
		return p.client.cpClient.SxSandboxPause(ctx, req, noCallRetries())
	})
	if err != nil {
		return err
	}
	p.applyMetadata(resp.GetSandbox(), observed, false)
	p.mu.Lock()
	if p.session == observed {
		p.expired = true
	}
	p.mu.Unlock()
	if !wait {
		return nil
	}
	switch resp.WhichOutcome() {
	case pb.SxSandboxPauseResponse_Stopped_case:
		if msg := resp.GetStopped().GetError(); msg != "" {
			return RemoteError{Exception: msg}
		}
		return nil
	case pb.SxSandboxPauseResponse_WaitStop_case:
		stopped, err := p.waitStop(ctx, resp.GetWaitStop().GetGeneration(), false, time.Time{}, nil)
		if err != nil {
			return err
		}
		if msg := stopped.GetError(); msg != "" {
			return RemoteError{Exception: msg}
		}
		return nil
	default:
		return ExecutionError{Exception: "SxSandboxPause returned unexpected empty outcome"}
	}
}

// resume starts a session from the latest saved state, unless one is already
// running.
func (p *sandboxImplPersistent) resume(ctx context.Context) error {
	p.mu.Lock()
	var afterGen int64
	if p.expired && p.sessionGeneration > 0 {
		afterGen = p.sessionGeneration
	}
	p.mu.Unlock()
	return p.resumeWithAfterGen(ctx, afterGen)
}

func (p *sandboxImplPersistent) resumeWithAfterGen(ctx context.Context, afterGen int64) error {
	p.sessionLookupMu.Lock()
	defer p.sessionLookupMu.Unlock()
	if err := p.checkNotTerminated(); err != nil {
		return err
	}

	deadline := time.Now().Add(persistentResumeRetryTimeout)
	req := pb.SxSandboxResumeRequest_builder{
		SxId:            p.id,
		AfterGeneration: &afterGen,
	}.Build()
	for {
		resp, err := retryWhileBusy(ctx, deadline, func() (*pb.SxSandboxResumeResponse, error) {
			return p.client.cpClient.SxSandboxResume(ctx, req, noCallRetries())
		})
		if err != nil {
			// A terminated Sandbox can't be resumed. The original error is kept
			// if the status lookup itself fails.
			if status.Code(err) == codes.FailedPrecondition || status.Code(err) == codes.Aborted {
				_ = p.refreshMetadata(ctx, p.currentSession())
				if terminated := p.checkNotTerminated(); terminated != nil {
					return terminated
				}
			}
			return err
		}
		p.applyMetadata(resp.GetSandbox(), nil, true)
		if err := p.checkNotTerminated(); err != nil {
			return err
		}
		switch resp.WhichOutcome() {
		case pb.SxSandboxResumeResponse_Access_case:
			p.adoptAccess(resp.GetAccess())
			return nil
		case pb.SxSandboxResumeResponse_WaitStart_case:
			access, err := p.waitStart(ctx, resp.GetWaitStart().GetGeneration(), false, true, true, deadline)
			if err != nil {
				return err
			}
			p.adoptAccess(access)
			return nil
		case pb.SxSandboxResumeResponse_WaitResume_case:
			if !time.Now().Before(deadline) {
				return TimeoutError{Exception: fmt.Sprintf("Timed out waiting to resume persistent Sandbox %s.", p.id)}
			}
			if err := sleepWithContext(ctx, persistentPollSleep(resp.GetWaitResume(), true, deadline, persistentDefaultWaitResumeDelay)); err != nil {
				return err
			}
		default:
			return ExecutionError{Exception: "SxSandboxResume returned unexpected empty outcome"}
		}
	}
}

func (p *sandboxImplPersistent) close() {
	p.mu.Lock()
	p.closed = true
	p.mu.Unlock()
	if session := p.currentSession(); session != nil {
		session.close()
	}
}

func (p *sandboxImplPersistent) wait(ctx context.Context) (int, error) {
	for {
		result, err := p.poll(ctx)
		if err != nil {
			return 0, err
		}
		if result != nil {
			return *result, nil
		}
		select {
		case <-ctx.Done():
			return 0, ctx.Err()
		case <-time.After(persistentWaitPollInterval):
		}
	}
}

func (p *sandboxImplPersistent) poll(ctx context.Context) (*int, error) {
	if !p.isTerminated() {
		if err := p.refreshMetadata(ctx, p.currentSession()); err != nil {
			return nil, err
		}
	}
	if p.isTerminated() {
		return getReturnCode(persistentTerminatedResult), nil
	}
	return nil, nil
}

func (p *sandboxImplPersistent) status(ctx context.Context) (*SandboxStatus, error) {
	return nil, InvalidError{Exception: "Status isn't supported for persistent Sandboxes yet."}
}

func (p *sandboxImplPersistent) waitForScheduling(ctx context.Context, timeout time.Duration) error {
	return runErr(ctx, p, false, func(s *persistentSession) error { return s.waitForScheduling(ctx, timeout) })
}

// tunnels are addressed by the persistent Sandbox, not a session, so they are
// served without a running session and never go stale across sessions.
func (p *sandboxImplPersistent) tunnels(ctx context.Context, _ time.Duration) (map[int]*Tunnel, error) {
	resp, err := p.client.cpClient.SxSandboxTunnelsList(ctx, pb.SxSandboxTunnelsListRequest_builder{
		SxId: p.id,
	}.Build())
	if err != nil {
		return nil, err
	}
	return tunnelsFromProtos(resp.GetTunnels()), nil
}

func (p *sandboxImplPersistent) getAppID(ctx context.Context) (string, error) {
	info, err := p.ensureMetadata(ctx)
	return info.GetAppId(), err
}

func (p *sandboxImplPersistent) logFilters(ctx context.Context) (logsFilters, error) {
	return logsFilters{SandboxID: p.id}, nil
}

// getExitSnapshot waits for the persistent Sandbox to be terminated. Pausing
// is not an exit: only termination produces its exit snapshot.
func (p *sandboxImplPersistent) getExitSnapshot(ctx context.Context, params *SandboxExperimentalGetExitSnapshotParams) (*Image, error) {
	var deadline time.Time
	hasDeadline := params != nil && params.Timeout != nil
	if hasDeadline {
		deadline = time.Now().Add(*params.Timeout)
	}
	timeoutErr := TimeoutError{Exception: fmt.Sprintf("timed out waiting for exit snapshot for Sandbox %s", p.id)}
	for {
		result, err := p.poll(ctx)
		if err != nil {
			return nil, err
		}
		if result != nil {
			break
		}
		if hasDeadline && time.Now().Add(persistentWaitPollInterval).After(deadline) {
			return nil, timeoutErr
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(persistentWaitPollInterval):
		}
	}
	generation := p.knownMetadata().GetGeneration()
	if generation == 0 {
		return nil, InvalidError{Exception: fmt.Sprintf("Persistent Sandbox %s has no exit snapshot: it was terminated without a session.", p.id)}
	}
	stopped, err := p.waitStop(ctx, generation, hasDeadline, deadline, timeoutErr)
	if err != nil {
		return nil, err
	}
	if imageID := stopped.GetExitSnapshotImageId(); imageID != "" {
		return &Image{ImageID: imageID, client: p.client}, nil
	}
	if msg := stopped.GetError(); msg != "" {
		return nil, SnapshotCreationError{Exception: msg}
	}
	return nil, SnapshotCreationError{Exception: fmt.Sprintf("Persistent Sandbox %s has no exit snapshot.", p.id)}
}

func (p *sandboxImplPersistent) snapshotMemory(ctx context.Context) (*SandboxSnapshot, error) {
	return nil, InvalidError{Exception: "Memory snapshots aren't supported for persistent Sandboxes."}
}

func (p *sandboxImplPersistent) wrapExecCommandRouter(router *taskCommandRouterClient, generation int64) execCommandRouter {
	return &persistentCommandRouterClient{
		taskCommandRouterClient: router,
		checkSessionAlive:       p.makeCheckSessionAlive(generation),
		isHandleClosed: func() bool {
			p.mu.Lock()
			defer p.mu.Unlock()
			return p.closed
		},
	}
}

func (p *sandboxImplPersistent) getCommandRouter(ctx context.Context) (string, *taskCommandRouterClient, error) {
	return p.commandRouter(ctx, false)
}

func (p *sandboxImplPersistent) commandRouter(ctx context.Context, sessionBound bool) (string, *taskCommandRouterClient, error) {
	if err := p.checkOpen(); err != nil {
		return "", nil, err
	}
	type router struct {
		taskID string
		client *taskCommandRouterClient
	}
	r, err := run(ctx, p, sessionBound, func(s *persistentSession) (router, error) {
		taskID, client, err := s.getCommandRouter(ctx)
		if err != nil {
			return router{}, err
		}
		return router{taskID, client}, nil
	})
	return r.taskID, r.client, err
}

func (p *sandboxImplPersistent) execCommandRouter(ctx context.Context, sessionBound bool) (string, execCommandRouter, error) {
	if err := p.checkOpen(); err != nil {
		return "", nil, err
	}
	type router struct {
		taskID string
		client execCommandRouter
	}
	r, err := run(ctx, p, sessionBound, func(s *persistentSession) (router, error) {
		taskID, client, err := s.getCommandRouter(ctx)
		if err != nil {
			return router{}, err
		}
		return router{taskID, p.wrapExecCommandRouter(client, s.generation)}, nil
	})
	return r.taskID, r.client, err
}

func (p *sandboxImplPersistent) waitUntilReady(ctx context.Context, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	waitCtx := ctx
	var cancel context.CancelFunc
	if timeout > 0 {
		waitCtx, cancel = context.WithDeadline(ctx, deadline)
		defer cancel()
	}
	err := runErr(waitCtx, p, false, func(_ *persistentSession) error {
		for {
			p.mu.Lock()
			gen := p.sessionGeneration
			p.mu.Unlock()
			access, err := p.waitStart(waitCtx, gen, true, false, true, deadline)
			if err != nil {
				return err
			}
			if p.adoptAccess(access) {
				return nil
			}
		}
	})
	if err != nil && waitCtx.Err() == context.DeadlineExceeded && ctx.Err() == nil && isDeadlineExceeded(err) {
		return TimeoutError{Exception: fmt.Sprintf("Timed out waiting for persistent Sandbox %s to start.", p.id)}
	}
	return err
}

func (p *sandboxImplPersistent) updateNetworkPolicy(ctx context.Context, params SandboxUpdateNetworkPolicyParams) error {
	return InvalidError{Exception: "Updating network access isn't supported for persistent Sandboxes yet."}
}

func (p *sandboxImplPersistent) updateOutboundPolicy(ctx context.Context, policy *ExperimentalOutboundPolicy) error {
	return InvalidError{Exception: "Updating the outbound policy isn't supported for persistent Sandboxes yet."}
}

func (p *sandboxImplPersistent) setOutboundPolicy(ctx context.Context, req *pb.SandboxSetOutboundPolicyRequest, opts ...grpc.CallOption) error {
	return InvalidError{Exception: "Setting the outbound policy isn't supported for persistent Sandboxes yet."}
}

func (p *sandboxImplPersistent) snapshotFilesystem(ctx context.Context, timeout, ttl time.Duration, containerID string) (*Image, error) {
	return run(ctx, p, containerID != "", func(s *persistentSession) (*Image, error) {
		return s.snapshotFilesystem(ctx, timeout, ttl, containerID)
	})
}

func (p *sandboxImplPersistent) snapshotDirectory(ctx context.Context, path string, timeout, ttl time.Duration, params *SandboxSnapshotDirectoryParams) (*Image, error) {
	return run(ctx, p, false, func(s *persistentSession) (*Image, error) {
		return s.snapshotDirectory(ctx, path, timeout, ttl, params)
	})
}

func (p *sandboxImplPersistent) mountImage(ctx context.Context, path string, image *Image, params *SandboxMountImageParams) error {
	return InvalidError{Exception: "Mounting images isn't supported for persistent Sandboxes yet."}
}

func (p *sandboxImplPersistent) unmountImage(ctx context.Context, path string) error {
	return InvalidError{Exception: "Mounting images isn't supported for persistent Sandboxes yet."}
}

func (p *sandboxImplPersistent) reloadVolumes(ctx context.Context, containerID string, timeout time.Duration) error {
	return runErr(ctx, p, containerID != "", func(s *persistentSession) error {
		return s.reloadVolumes(ctx, containerID, timeout)
	})
}

func (p *sandboxImplPersistent) startExec(ctx context.Context, req *pb.TaskExecStartRequest) (execCommandRouter, error) {
	// A sidecar container doesn't carry over to a replacement session.
	return runWithRetry(ctx, p, req.GetContainerId() != "", func(session *persistentSession) (execCommandRouter, bool, error) {
		router, neverStarted, err := startExecOn(ctx, session.sandboxImplV2, req)
		if err != nil {
			return nil, neverStarted, err
		}
		return p.wrapExecCommandRouter(router, session.generation), false, nil
	})
}

// startExecOn starts the exec on session. neverStarted reports whether a
// failed command is known not to have started, so that another session can
// safely run it.
func startExecOn(ctx context.Context, session *sandboxImplV2, req *pb.TaskExecStartRequest) (router *taskCommandRouterClient, neverStarted bool, err error) {
	taskID, router, err := session.getCommandRouter(ctx)
	if err != nil {
		var closed ClientClosedError
		return nil, !errors.As(err, &closed), err
	}
	req.SetTaskId(taskID)
	_, err = router.ExecStart(ctx, req)
	neverStarted = err != nil && (hasShuttingDownMarker(err) || requestNotStarted(err) || status.Code(err) == codes.NotFound)
	return router, neverStarted, err
}

func (p *sandboxImplPersistent) createSidecar(ctx context.Context, in sidecarCreateInputs) (sidecarCreateResult, error) {
	return run(ctx, p, false, func(s *persistentSession) (sidecarCreateResult, error) { return s.createSidecar(ctx, in) })
}
