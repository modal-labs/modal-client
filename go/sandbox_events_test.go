package modal

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"math"
	"testing"
	"time"

	pb "github.com/modal-labs/modal-client/go/proto/modal_proto"
	"github.com/onsi/gomega"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/timestamppb"
)

type mockSandboxEventsClient struct {
	pb.ModalClientClient
	getEvents func(*pb.SandboxGetEventsRequest) (*pb.SandboxGetEventsResponse, error)
}

func (c *mockSandboxEventsClient) SandboxGetEvents(_ context.Context, req *pb.SandboxGetEventsRequest, _ ...grpc.CallOption) (*pb.SandboxGetEventsResponse, error) {
	return c.getEvents(req)
}

func sandboxForEventsTest(t *testing.T, id string, mock *mockSandboxEventsClient) *Sandbox {
	t.Helper()
	client := &Client{cpClient: &clientWithConn{ModalClientClient: mock}}
	sandbox, err := (&sandboxServiceImpl{client: client}).FromID(t.Context(), id, nil)
	gomega.NewWithT(t).Expect(err).NotTo(gomega.HaveOccurred())
	return sandbox
}

func collectSandboxEvents(t *testing.T, seq iter.Seq2[SandboxEvent, error], err error) []SandboxEvent {
	t.Helper()
	g := gomega.NewWithT(t)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	var events []SandboxEvent
	for event, err := range seq {
		g.Expect(err).NotTo(gomega.HaveOccurred())
		events = append(events, event)
	}
	return events
}

func TestSandboxEventsFetch(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	received := time.Date(2026, 10, 1, 12, 0, 0, 0, time.UTC)
	started, finished := received.Add(time.Second), received.Add(3*time.Second)
	expected := pb.SandboxGetEventsRequest_builder{
		SandboxId: "sb-test",
		Range:     pb.SandboxGetEventsRequest_Range_builder{Since: timestamppb.New(received), Until: timestamppb.New(finished)}.Build(),
		EventType: pb.SandboxEventType_SANDBOX_EVENT_TYPE_EXEC,
		State:     pb.SandboxEventState_SANDBOX_EVENT_STATE_COMPLETED,
	}
	var calls int
	sandbox := sandboxForEventsTest(t, "sb-test", &mockSandboxEventsClient{
		getEvents: func(req *pb.SandboxGetEventsRequest) (*pb.SandboxGetEventsResponse, error) {
			calls++
			switch calls {
			case 1:
				g.Expect(proto.Equal(req, expected.Build())).To(gomega.BeTrue())
				return pb.SandboxGetEventsResponse_builder{
					Events:        []*pb.SandboxEvent{pb.SandboxEvent_builder{}.Build()},
					NextPageToken: "next",
				}.Build(), nil
			case 2:
				expected.PageToken = "next"
				g.Expect(proto.Equal(req, expected.Build())).To(gomega.BeTrue())
				return pb.SandboxGetEventsResponse_builder{Events: []*pb.SandboxEvent{
					pb.SandboxEvent_builder{Exec: pb.SandboxExecEvent_builder{
						Command: "ls", ReceivedAt: timestamppb.New(received), StartedAt: timestamppb.New(started),
						FinishedAt: timestamppb.New(finished), ExitCode: proto.Int32(0), BytesStdout: proto.Uint64(0),
						BytesIn: proto.Uint64(math.MaxInt64), BytesStderr: proto.Uint64(uint64(math.MaxInt64) + 1),
					}.Build()}.Build(),
					pb.SandboxEvent_builder{Exec: pb.SandboxExecEvent_builder{
						Command: "pwd", ReceivedAt: timestamppb.New(started),
					}.Build()}.Build(),
				}}.Build(), nil
			default:
				return nil, errors.New("unexpected page")
			}
		},
	})
	seq, err := sandbox.Events.Fetch(t.Context(), &SandboxEventFetchParams{
		Since: &received, Until: &finished, EventType: SandboxEventTypeExec, EventState: SandboxEventStateCompleted,
	})
	g.Expect(calls).To(gomega.BeZero())
	events := collectSandboxEvents(t, seq, err)
	g.Expect(calls).To(gomega.Equal(2))
	duration := 2 * time.Second
	exitCode := 0
	g.Expect(events).To(gomega.Equal([]SandboxEvent{
		SandboxExecEvent{
			Type: SandboxEventTypeExec, Command: "ls", ReceivedAt: received,
			StartedAt: &started, FinishedAt: &finished, Duration: &duration,
			ExitCode: &exitCode, BytesIn: proto.Int64(math.MaxInt64), BytesStdout: proto.Int64(0),
		},
		SandboxExecEvent{Type: SandboxEventTypeExec, Command: "pwd", ReceivedAt: started},
	}))
	g.Expect(events[0].(SandboxExecEvent).Type).To(gomega.Equal(SandboxEventTypeExec))
	g.Expect(events[0].(SandboxExecEvent).Duration).To(gomega.HaveValue(gomega.Equal(2 * time.Second)))
	g.Expect(events[1].(SandboxExecEvent).Duration).To(gomega.BeNil())
}

func TestSandboxEventsTail(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	received := time.Date(2026, 10, 1, 12, 0, 0, 0, time.UTC)
	closed, finished := received.Add(time.Second), received.Add(3*time.Second)
	calls := 0
	expectedCount := uint32(100)
	sandbox := sandboxForEventsTest(t, "sb-test", &mockSandboxEventsClient{
		getEvents: func(req *pb.SandboxGetEventsRequest) (*pb.SandboxGetEventsResponse, error) {
			calls++
			expected := pb.SandboxGetEventsRequest_builder{
				SandboxId: "sb-test",
				Tail:      pb.SandboxGetEventsRequest_Tail_builder{Count: expectedCount}.Build(),
			}.Build()
			g.Expect(proto.Equal(req, expected)).To(gomega.BeTrue())
			return pb.SandboxGetEventsResponse_builder{
				Events: []*pb.SandboxEvent{
					pb.SandboxEvent_builder{Tcp: pb.SandboxTcpEvent_builder{
						SourceIp: "2001:0db8:0:0:0:0:0:1", Port: 443, ErrorReason: proto.String("connection_refused"),
						BytesIn: proto.Uint64(3), BytesOut: proto.Uint64(4),
						ReceivedAt: timestamppb.New(received), ClosedAt: timestamppb.New(closed),
					}.Build()}.Build(),
					pb.SandboxEvent_builder{Http: pb.SandboxHttpEvent_builder{
						Method: "GET", Path: "/ws", StatusCode: proto.Uint32(101), SourceIp: "unknown", Port: 443,
						ReceivedAt: timestamppb.New(closed), UpgradedAt: timestamppb.New(closed),
						FinishedAt: timestamppb.New(finished), BytesIn: proto.Uint64(5), BytesOut: proto.Uint64(0),
					}.Build()}.Build(),
					pb.SandboxEvent_builder{Tcp: pb.SandboxTcpEvent_builder{
						ReceivedAt: timestamppb.New(received),
					}.Build()}.Build(),
					pb.SandboxEvent_builder{Http: pb.SandboxHttpEvent_builder{
						SourceIp: "192.0.2.1", ReceivedAt: timestamppb.New(received),
					}.Build()}.Build(),
				},
				NextPageToken: "ignored",
			}.Build(), nil
		},
	})
	seq, err := sandbox.Events.Tail(t.Context(), nil)
	events := collectSandboxEvents(t, seq, err)
	g.Expect(calls).To(gomega.Equal(1))
	tcpDuration, httpDuration := time.Second, 2*time.Second
	statusCode := 101
	g.Expect(events).To(gomega.Equal([]SandboxEvent{
		SandboxTCPEvent{
			Type: SandboxEventTypeTCP, SourceIP: "2001:db8::1", Port: 443,
			BytesIn: proto.Int64(3), BytesOut: proto.Int64(4), ErrorReason: "connection_refused",
			ReceivedAt: received, ClosedAt: &closed, Duration: &tcpDuration,
		},
		SandboxHTTPEvent{
			Type: SandboxEventTypeHTTP, Method: "GET", Path: "/ws", StatusCode: &statusCode, Port: 443,
			ReceivedAt: closed, UpgradedAt: &closed, FinishedAt: &finished,
			BytesIn: proto.Int64(5), BytesOut: proto.Int64(0), Duration: &httpDuration, WebSocket: true,
		},
		SandboxTCPEvent{Type: SandboxEventTypeTCP, ReceivedAt: received},
		SandboxHTTPEvent{Type: SandboxEventTypeHTTP, SourceIP: "192.0.2.1", ReceivedAt: received},
	}))
	g.Expect(events[0].(SandboxTCPEvent).Duration).To(gomega.HaveValue(gomega.Equal(time.Second)))
	http := events[1].(SandboxHTTPEvent)
	g.Expect(http.Duration).To(gomega.HaveValue(gomega.Equal(2 * time.Second)))
	g.Expect(http.WebSocket).To(gomega.BeTrue())

	encoded, err := json.Marshal(events[1])
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(string(encoded)).To(gomega.SatisfyAll(
		gomega.ContainSubstring(`"Type":"http"`),
		gomega.ContainSubstring(`"Duration":2000000000`),
		gomega.ContainSubstring(`"WebSocket":true`),
	))

	seq, err = sandbox.Events.Tail(t.Context(), &SandboxEventTailParams{Count: 0})
	g.Expect(collectSandboxEvents(t, seq, err)).To(gomega.Equal(events))
	expectedCount = 10
	seq, err = sandbox.Events.Tail(t.Context(), &SandboxEventTailParams{Count: 10})
	g.Expect(collectSandboxEvents(t, seq, err)).To(gomega.Equal(events))
	g.Expect(calls).To(gomega.Equal(3))
}

func TestSandboxEventsFetchStopsAndYieldsRPCError(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	sentinel := errors.New("could not get the next page")
	var calls int
	sandbox := sandboxForEventsTest(t, "sb-test", &mockSandboxEventsClient{
		getEvents: func(req *pb.SandboxGetEventsRequest) (*pb.SandboxGetEventsResponse, error) {
			calls++
			if req.GetPageToken() == "next" {
				return nil, sentinel
			}
			expected := pb.SandboxGetEventsRequest_builder{
				SandboxId: "sb-test",
				Range:     pb.SandboxGetEventsRequest_Range_builder{}.Build(),
			}.Build()
			g.Expect(proto.Equal(req, expected)).To(gomega.BeTrue())
			return pb.SandboxGetEventsResponse_builder{
				Events:        []*pb.SandboxEvent{pb.SandboxEvent_builder{Exec: pb.SandboxExecEvent_builder{Command: "ls"}.Build()}.Build()},
				NextPageToken: "next",
			}.Build(), nil
		},
	})
	seq, err := sandbox.Events.Fetch(t.Context(), nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	for event, err := range seq {
		g.Expect(err).NotTo(gomega.HaveOccurred())
		g.Expect(event).To(gomega.BeAssignableToTypeOf(SandboxExecEvent{}))
		break
	}
	g.Expect(calls).To(gomega.Equal(1))

	var results []error
	for _, result := range seq {
		results = append(results, result)
	}
	g.Expect(results).To(gomega.Equal([]error{nil, sentinel}))
	g.Expect(calls).To(gomega.Equal(3))
}

func TestSandboxEventsValidation(t *testing.T) {
	t.Parallel()
	g := gomega.NewWithT(t)
	sandbox := sandboxForEventsTest(t, "sb-test", &mockSandboxEventsClient{})
	events := sandbox.Events
	for _, count := range []int{-1, 1001} {
		_, err := events.Tail(t.Context(), &SandboxEventTailParams{Count: count})
		g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("between 1 and 1000")))
		g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
	}
	now := time.Now()
	_, err := events.Fetch(t.Context(), &SandboxEventFetchParams{Since: &now, Until: &now})
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("Since must be before Until")))
	_, err = events.Fetch(t.Context(), &SandboxEventFetchParams{EventType: "tpc"})
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))
	_, err = events.Tail(t.Context(), &SandboxEventTailParams{EventState: "done"})
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))

	persistent := sandboxForEventsTest(t, "sx-test", &mockSandboxEventsClient{})
	_, err = persistent.Events.Fetch(t.Context(), nil)
	g.Expect(err).To(gomega.MatchError(gomega.ContainSubstring("persistent Sandboxes")))
	_, err = persistent.Events.Tail(t.Context(), nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(InvalidError{}))

	seq, err := events.Tail(t.Context(), nil)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	g.Expect(sandbox.Detach()).To(gomega.Succeed())
	_, err = events.Fetch(t.Context(), nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(ClientClosedError{}))
	_, err = events.Tail(t.Context(), nil)
	g.Expect(err).To(gomega.BeAssignableToTypeOf(ClientClosedError{}))
	var results []error
	for _, err := range seq {
		results = append(results, err)
	}
	g.Expect(results).To(gomega.ConsistOf(gomega.BeAssignableToTypeOf(ClientClosedError{})))
}
