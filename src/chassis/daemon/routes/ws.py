"""WebSocket `/api/v1/stream` multiplexing 1 Hz telemetry and llama-swap `/api/events`."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter(tags=["stream"])


@router.websocket("/api/v1/stream")
async def stream_events(websocket: WebSocket) -> None:
    scopes = websocket.scope.get("chassis_auth_scopes")
    if scopes is not None and "telemetry:stream" not in scopes:
        await websocket.close(
            code=4403,
            reason="Plugin token lacks required permission scope: 'telemetry:stream'",
        )
        return
    state = websocket.app.state.chassis
    subprotocol = websocket.scope.get("chassis_ws_subprotocol")
    await websocket.accept(subprotocol=subprotocol)
    state.stream_hub.register(websocket)
    try:
        # Send immediate initial state frame so UI populates without waiting 1s
        await websocket.send_json(
            {
                "type": "hello",
                "router": state.router_client.state.to_dict(),
                "pending_staged": state.workspace.llama_swap_pending_yaml.exists(),
            }
        )
        while True:
            # Keep connection alive; ignore client pings/messages
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        state.stream_hub.unregister(websocket)


stream_events._chassis_auth_classification = ("scopes", ("telemetry:stream",))  # type: ignore[attr-defined]
