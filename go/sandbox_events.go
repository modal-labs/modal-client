package modal

import (
	"context"
	"iter"
	"math"
	"net/netip"
	"time"

	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/timestamppb"
)

type SandboxEventType string

const (
	SandboxEventTypeExec SandboxEventType = "exec"
	SandboxEventTypeTCP  SandboxEventType = "tcp"
	SandboxEventTypeHTTP SandboxEventType = "http"
)

type SandboxEventState string

const (
	SandboxEventStateInProgress SandboxEventState = "in_progress"
	SandboxEventStateCompleted  SandboxEventState = "completed"
)

// SandboxEvent is exec, TCP, or HTTP activity recorded by a Sandbox.
// Byte counts are nil if unavailable or too large to fit in an int64.
type SandboxEvent interface {
	isSandboxEvent()
}

// SandboxExecEvent is a Sandbox command execution. Command is only the first
// argument (argv[0]).
type SandboxExecEvent struct {
	Type        SandboxEventType
	Command     string
	ExitCode    *int
	BytesIn     *int64
	BytesStdout *int64
	BytesStderr *int64
	ReceivedAt  time.Time
	StartedAt   *time.Time
	FinishedAt  *time.Time
	// Duration is the time from start to finish, or nil if either is unknown.
	Duration *time.Duration
}

func (SandboxExecEvent) isSandboxEvent() {}

type SandboxTCPEvent struct {
	Type SandboxEventType
	// SourceIP is the client's IP address, or empty if unavailable.
	SourceIP string
	Port     int
	BytesIn  *int64
	BytesOut *int64
	// ErrorReason describes why the connection failed, or empty if none.
	ErrorReason string
	ReceivedAt  time.Time
	ConnectedAt *time.Time
	ClosedAt    *time.Time
	// Duration is the time from receipt to close, or nil if not closed.
	Duration *time.Duration
}

func (SandboxTCPEvent) isSandboxEvent() {}

// SandboxHTTPEvent is an HTTP request received by a Sandbox. Path excludes the
// query string.
type SandboxHTTPEvent struct {
	Type       SandboxEventType
	Method     string
	Path       string
	StatusCode *int
	// SourceIP is the client's IP address, or empty if unavailable.
	SourceIP    string
	Port        int
	BytesIn     *int64
	BytesOut    *int64
	ReceivedAt  time.Time
	ConnectedAt *time.Time
	UpgradedAt  *time.Time
	FinishedAt  *time.Time
	// Duration is the time from receipt to finish, or nil if not finished.
	Duration  *time.Duration
	WebSocket bool
}

func (SandboxHTTPEvent) isSandboxEvent() {}

type SandboxEventFetchParams struct {
	// Since is inclusive and defaults to when the Sandbox was created.
	Since *time.Time
	// Until is exclusive and defaults to the current time.
	Until *time.Time
	// EventType filters by kind of activity. The zero value includes all types.
	EventType SandboxEventType
	// EventState filters by state. The zero value includes all states.
	EventState SandboxEventState
}

type SandboxEventTailParams struct {
	// Count is the maximum number of events to return (up to 1,000). It defaults to 100.
	Count int
	// EventType filters by kind of activity. The zero value includes all types.
	EventType SandboxEventType
	// EventState filters by state. The zero value includes all states.
	EventState SandboxEventState
}

// SandboxEvents provides access to exec, TCP, and HTTP activity in a Sandbox.
type SandboxEvents struct {
	sandbox *Sandbox
}

// Fetch fetches Sandbox events in a time range, oldest first.
//
// Each result reflects the event's latest known state when fetched.
// Recent events may not appear yet. Exec events capture only the first argument
// passed to [Sandbox.Exec]. HTTP paths exclude query strings.
//
// For example, to inspect completed exec events from the last hour:
//
//	since := time.Now().Add(-time.Hour)
//	events, err := sandbox.Events.Fetch(ctx, &modal.SandboxEventFetchParams{
//	    Since:      &since,
//	    EventType:  modal.SandboxEventTypeExec,
//	    EventState: modal.SandboxEventStateCompleted,
//	})
//	if err != nil {
//	    return err
//	}
//	for event, err := range events {
//	    if err != nil {
//	        return err
//	    }
//	    if exec, ok := event.(modal.SandboxExecEvent); ok && exec.ExitCode != nil {
//	        fmt.Println(exec.Command, *exec.ExitCode)
//	    }
//	}
func (e *SandboxEvents) Fetch(ctx context.Context, params *SandboxEventFetchParams) (iter.Seq2[SandboxEvent, error], error) {
	if err := e.ensureSupported(); err != nil {
		return nil, err
	}
	if params == nil {
		params = &SandboxEventFetchParams{}
	}
	if params.Since != nil && params.Until != nil && !params.Since.Before(*params.Until) {
		return nil, InvalidError{Exception: "Since must be before Until."}
	}
	eventType, state, err := sandboxEventFilters(params.EventType, params.EventState)
	if err != nil {
		return nil, err
	}
	since, err := sandboxEventTimestamp(params.Since)
	if err != nil {
		return nil, err
	}
	until, err := sandboxEventTimestamp(params.Until)
	if err != nil {
		return nil, err
	}
	return e.query(ctx, pb.SandboxGetEventsRequest_builder{
		SandboxId: e.sandbox.SandboxID,
		Range:     pb.SandboxGetEventsRequest_Range_builder{Since: since, Until: until}.Build(),
		EventType: eventType,
		State:     state,
	}), nil
}

// Tail fetches up to Count of the most recent matching Sandbox events, oldest
// first. It does not follow new events.
//
// For example, to inspect the last 10 HTTP events:
//
//	events, err := sandbox.Events.Tail(ctx, &modal.SandboxEventTailParams{
//	    Count:     10,
//	    EventType: modal.SandboxEventTypeHTTP,
//	})
//	if err != nil {
//	    return err
//	}
//	for event, err := range events {
//	    if err != nil {
//	        return err
//	    }
//	    if http, ok := event.(modal.SandboxHTTPEvent); ok && http.StatusCode != nil {
//	        fmt.Println(http.Method, http.Path, *http.StatusCode)
//	    }
//	}
func (e *SandboxEvents) Tail(ctx context.Context, params *SandboxEventTailParams) (iter.Seq2[SandboxEvent, error], error) {
	if err := e.ensureSupported(); err != nil {
		return nil, err
	}
	if params == nil {
		params = &SandboxEventTailParams{}
	}
	count := 100
	if params.Count != 0 {
		count = params.Count
	}
	if count < 1 || count > 1000 {
		return nil, InvalidError{Exception: "Count must be between 1 and 1000, inclusive."}
	}
	eventType, state, err := sandboxEventFilters(params.EventType, params.EventState)
	if err != nil {
		return nil, err
	}
	return e.query(ctx, pb.SandboxGetEventsRequest_builder{
		SandboxId: e.sandbox.SandboxID,
		Tail:      pb.SandboxGetEventsRequest_Tail_builder{Count: uint32(count)}.Build(),
		EventType: eventType,
		State:     state,
	}), nil
}

func (e *SandboxEvents) ensureSupported() error {
	if err := e.sandbox.ensureAttached(); err != nil {
		return err
	}
	if _, persistent := e.sandbox.impl.(*sandboxImplPersistent); persistent {
		return InvalidError{Exception: "Events aren't supported for persistent Sandboxes yet."}
	}
	return nil
}

func (e *SandboxEvents) query(ctx context.Context, query pb.SandboxGetEventsRequest_builder) iter.Seq2[SandboxEvent, error] {
	return func(yield func(SandboxEvent, error) bool) {
		if err := e.sandbox.ensureAttached(); err != nil {
			yield(nil, err)
			return
		}
		request := query
		for {
			if err := ctx.Err(); err != nil {
				yield(nil, err)
				return
			}
			response, err := e.sandbox.client.cpClient.SandboxGetEvents(ctx, request.Build())
			if err != nil {
				if status.Code(err) == codes.InvalidArgument {
					err = InvalidError{Exception: status.Convert(err).Message()}
				}
				yield(nil, err)
				return
			}
			for _, raw := range response.GetEvents() {
				if event := sandboxEventFromProto(raw); event != nil && !yield(event, nil) {
					return
				}
			}
			request.PageToken = response.GetNextPageToken()
			if request.Tail != nil || request.PageToken == "" {
				return
			}
		}
	}
}

func sandboxEventFilters(eventType SandboxEventType, state SandboxEventState) (pb.SandboxEventType, pb.SandboxEventState, error) {
	var t pb.SandboxEventType
	switch eventType {
	case "":
		t = pb.SandboxEventType_SANDBOX_EVENT_TYPE_UNSPECIFIED
	case SandboxEventTypeExec:
		t = pb.SandboxEventType_SANDBOX_EVENT_TYPE_EXEC
	case SandboxEventTypeTCP:
		t = pb.SandboxEventType_SANDBOX_EVENT_TYPE_TCP
	case SandboxEventTypeHTTP:
		t = pb.SandboxEventType_SANDBOX_EVENT_TYPE_HTTP
	default:
		return 0, 0, InvalidError{Exception: `EventType must be "exec", "tcp", or "http".`}
	}
	switch state {
	case "":
		return t, pb.SandboxEventState_SANDBOX_EVENT_STATE_UNSPECIFIED, nil
	case SandboxEventStateInProgress:
		return t, pb.SandboxEventState_SANDBOX_EVENT_STATE_IN_PROGRESS, nil
	case SandboxEventStateCompleted:
		return t, pb.SandboxEventState_SANDBOX_EVENT_STATE_COMPLETED, nil
	default:
		return 0, 0, InvalidError{Exception: `EventState must be "in_progress" or "completed".`}
	}
}

func sandboxEventTimestamp(t *time.Time) (*timestamppb.Timestamp, error) {
	if t == nil {
		return nil, nil
	}
	ts := timestamppb.New(*t)
	if err := ts.CheckValid(); err != nil {
		return nil, InvalidError{Exception: err.Error()}
	}
	return ts, nil
}

func optionalSandboxEventValue[T any](value T, present bool) *T {
	if !present {
		return nil
	}
	return &value
}

func optionalSandboxEventTime(ts *timestamppb.Timestamp) *time.Time {
	return optionalSandboxEventValue(ts.AsTime(), ts != nil)
}

func optionalSandboxEventBytes(value uint64, present bool) *int64 {
	return optionalSandboxEventValue(int64(value), present && value <= math.MaxInt64)
}

func sandboxEventDuration(start, end *time.Time) *time.Duration {
	if start == nil || end == nil {
		return nil
	}
	d := end.Sub(*start)
	return &d
}

func sandboxEventSourceIP(sourceIP string) string {
	ip, err := netip.ParseAddr(sourceIP)
	if err != nil {
		return ""
	}
	return ip.String()
}

func sandboxEventFromProto(raw *pb.SandboxEvent) SandboxEvent {
	switch raw.WhichEventOneof() {
	case pb.SandboxEvent_Exec_case:
		e := raw.GetExec()
		startedAt := optionalSandboxEventTime(e.GetStartedAt())
		finishedAt := optionalSandboxEventTime(e.GetFinishedAt())
		return SandboxExecEvent{
			Type:        SandboxEventTypeExec,
			Command:     e.GetCommand(),
			ExitCode:    optionalSandboxEventValue(int(e.GetExitCode()), e.HasExitCode()),
			BytesIn:     optionalSandboxEventBytes(e.GetBytesIn(), e.HasBytesIn()),
			BytesStdout: optionalSandboxEventBytes(e.GetBytesStdout(), e.HasBytesStdout()),
			BytesStderr: optionalSandboxEventBytes(e.GetBytesStderr(), e.HasBytesStderr()),
			ReceivedAt:  e.GetReceivedAt().AsTime(),
			StartedAt:   startedAt,
			FinishedAt:  finishedAt,
			Duration:    sandboxEventDuration(startedAt, finishedAt),
		}
	case pb.SandboxEvent_Tcp_case:
		e := raw.GetTcp()
		receivedAt := e.GetReceivedAt().AsTime()
		closedAt := optionalSandboxEventTime(e.GetClosedAt())
		return SandboxTCPEvent{
			Type:        SandboxEventTypeTCP,
			SourceIP:    sandboxEventSourceIP(e.GetSourceIp()),
			Port:        int(e.GetPort()),
			BytesIn:     optionalSandboxEventBytes(e.GetBytesIn(), e.HasBytesIn()),
			BytesOut:    optionalSandboxEventBytes(e.GetBytesOut(), e.HasBytesOut()),
			ErrorReason: e.GetErrorReason(),
			ReceivedAt:  receivedAt,
			ConnectedAt: optionalSandboxEventTime(e.GetConnectedAt()),
			ClosedAt:    closedAt,
			Duration:    sandboxEventDuration(&receivedAt, closedAt),
		}
	case pb.SandboxEvent_Http_case:
		e := raw.GetHttp()
		receivedAt := e.GetReceivedAt().AsTime()
		upgradedAt := optionalSandboxEventTime(e.GetUpgradedAt())
		finishedAt := optionalSandboxEventTime(e.GetFinishedAt())
		return SandboxHTTPEvent{
			Type:        SandboxEventTypeHTTP,
			Method:      e.GetMethod(),
			Path:        e.GetPath(),
			StatusCode:  optionalSandboxEventValue(int(e.GetStatusCode()), e.HasStatusCode()),
			SourceIP:    sandboxEventSourceIP(e.GetSourceIp()),
			Port:        int(e.GetPort()),
			BytesIn:     optionalSandboxEventBytes(e.GetBytesIn(), e.HasBytesIn()),
			BytesOut:    optionalSandboxEventBytes(e.GetBytesOut(), e.HasBytesOut()),
			ReceivedAt:  receivedAt,
			ConnectedAt: optionalSandboxEventTime(e.GetConnectedAt()),
			UpgradedAt:  upgradedAt,
			FinishedAt:  finishedAt,
			Duration:    sandboxEventDuration(&receivedAt, finishedAt),
			WebSocket:   upgradedAt != nil,
		}
	default:
		return nil
	}
}
