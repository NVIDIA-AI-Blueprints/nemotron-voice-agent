# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107

"""The tool bridge: MCP over streamable HTTP, spoken as a runtime would in plain JSON-RPC over ``httpx``."""

import asyncio
import contextlib
import contextvars
import gc
import json
import socket
import unittest
import warnings
from unittest import mock

import httpx
import uvloop
from jsonschema import Draft202012Validator
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from nemotron_voice_agent.core.delegation.backend.harness.bridge import (
    ConductorDoor,
    McpBridge,
    WorkerDoor,
    _QuietServer,
)
from nemotron_voice_agent.core.delegation.backend.harness.protocol import (
    AppCall,
    CallRunning,
    CallSettled,
)
from nemotron_voice_agent.core.delegation.backend.harness.settings import Bridge
from nemotron_voice_agent.core.delegation.backend.port import DecisionRejected
from tests.unit.pipecat.delegation_core.harness.doubles import vocabulary
from tests.unit.pipecat.delegation_core.helpers import MENU, TEXTS, FakeTaskContext

ACCEPT = "application/json, text/event-stream"
# The test's stand-in for what a call's code sets in its context, such as the call id its log lines carry.
CALL = contextvars.ContextVar("call", default=None)
# The app's server runs on uvloop under uvicorn; the other tests run on asyncio.
LOOPS = {"asyncio": asyncio.new_event_loop, "uvloop": uvloop.new_event_loop}


class Tools:
    """A tool source: ``lookup`` answers, ``broken`` raises, ``slow`` never answers."""

    label = "shop"

    def tools(self):
        schema = {"type": "object", "properties": {}}
        return [{"type": "function", "name": name, "parameters": schema} for name in ("lookup", "broken", "slow")]

    async def execute(self, call_id, name, arguments):
        if name == "broken":
            raise RuntimeError("the shop is closed")
        if name == "slow":
            await asyncio.sleep(10)
        return json.dumps({"found": name})


class McpClient:
    """A runtime's side of the bridge: JSON-RPC over HTTP with a bearer token."""

    def __init__(self, url, token):
        self.url, self.token, self.ids = url, token, 0

    def headers(self):
        return {"authorization": f"Bearer {self.token}", "accept": ACCEPT, "mcp-protocol-version": "2025-06-18"}

    async def post(self, client, method, params=None, notify=False):
        payload = {"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})}
        if not notify:
            self.ids += 1
            payload["id"] = self.ids
        response = await client.post(self.url, headers=self.headers(), json=payload)
        if notify or response.status_code != 200:
            return response
        data = [line[5:].strip() for line in response.text.splitlines() if line.startswith("data:")]
        return json.loads(data[-1]) if data else response.json()

    async def connect(self, client):
        init = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "runtime", "version": "1"}}
        await self.post(client, "initialize", init)
        await self.post(client, "notifications/initialized", notify=True)

    async def call(self, client, name, arguments):
        return (await self.post(client, "tools/call", {"name": name, "arguments": arguments}))["result"]

    async def names(self, client):
        return [tool["name"] for tool in (await self.post(client, "tools/list", {}))["result"]["tools"]]


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bridge = McpBridge(Bridge(bind="127.0.0.1:0"))
        await self.bridge.start()
        self.http = httpx.AsyncClient(timeout=10)

    async def asyncTearDown(self):
        await self.http.aclose()
        await self.bridge.aclose()

    async def open(self, door):
        server = self.bridge.open(door)
        client = McpClient(server.url, server.token)
        await client.connect(self.http)
        return client

    async def worker(self, task=None):
        self.task = task or FakeTaskContext()
        self.mailbox = asyncio.Queue()
        door = WorkerDoor("w1", self.task, (Tools(),), self.mailbox, tool_timeout_seconds=0.3)
        return door, await self.open(door)

    async def test_retired_tokens_keep_alive_without_executing_tools_until_forgotten(self):
        # Stateless HTTP opens no server-sent stream. A runtime may probe the URL before it connects (Hermes sends
        # HEAD, then GET on a 405, waiting up to 5 s on each), so a stream left open would hold every session's start.
        door, client = await self.worker()
        ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
        self.assertEqual((await self.http.post(client.url, headers={"accept": ACCEPT}, json=ping)).status_code, 401)
        for method in ("HEAD", "GET", "DELETE"):
            response = await self.http.request(method, client.url, headers=client.headers(), timeout=2)
            self.assertEqual((response.status_code, response.headers.get("allow")), (405, "POST"))
        self.assertEqual((await client.names(self.http))[:1], ["get_menu"])
        self.bridge.close(door, "Not run: the task stopped.")
        self.assertEqual((await client.post(self.http, "ping"))["result"], {})
        self.assertEqual(await client.names(self.http), [])
        answer = await client.call(self.http, "lookup", {})
        self.assertEqual(answer["content"][0]["text"], "Not run: the task stopped.")
        self.assertFalse(answer["isError"])
        self.assertEqual(self.task.started, [])
        await self.bridge.forget(door)
        self.assertEqual((await client.post(self.http, "tools/list", {})).status_code, 401)

    async def test_the_worker_door_lists_each_tool_name_once(self):
        task = FakeTaskContext(declared=[MENU, {"type": "function", "name": "lookup", "parameters": {}}])
        _, client = await self.worker(task)
        self.assertEqual(await client.names(self.http), ["get_menu", "lookup", "broken", "slow"])

    async def test_legacy_and_modern_clients_use_one_stateless_bridge(self):
        _, client = await self.worker()

        async def check_headers(response):
            self.assertNotIn("mcp-session-id", response.headers)

        async with httpx.AsyncClient(
            headers=client.headers(), event_hooks={"response": [check_headers]}, timeout=10
        ) as http:
            for mode in ("initialize", "discover"):
                with self.subTest(mode=mode):
                    async with (
                        streamable_http_client(client.url, http_client=http) as (read, write),
                        ClientSession(read, write) as session,
                    ):
                        await getattr(session, mode)()
                        self.assertIn("lookup", [tool.name for tool in (await session.list_tools()).tools])
                        result = await session.call_tool("lookup", {})
                        self.assertEqual(result.content[0].text, '{"found": "lookup"}')

        call = {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "lookup", "arguments": {}}}
        foreign = {**client.headers(), "origin": "https://unrelated.invalid"}
        self.assertEqual((await self.http.post(client.url, headers=foreign, json=call)).status_code, 403)
        duplicates = [*client.headers().items(), ("authorization", "Bearer invalid")]
        self.assertEqual((await self.http.post(client.url, headers=duplicates, json=call)).status_code, 400)
        origin = client.url.removesuffix("/mcp")
        misplaced = await self.http.post(f"{origin}/unregistered", headers=client.headers(), json=call)
        self.assertEqual(misplaced.status_code, 404)
        self.assertEqual(len(self.task.started), 2)

    async def test_a_backend_call_is_answered_in_the_cores_words(self):
        _, client = await self.worker()
        found = json.dumps({"found": "lookup"})
        unknown = TEXTS.unknown_tool_output.format(name="nothing", offered="get_menu, lookup, broken, slow")
        cases = {
            "lookup": ("shop", "done", found),
            "broken": ("shop", "unclear", TEXTS.owed_output),
            "slow": ("shop", "unclear", TEXTS.owed_output),
            "nothing": ("harness", "failed", json.dumps({"error": unknown})),
        }
        for name, (label, outcome, reply) in cases.items():
            with self.subTest(name):
                result = await client.call(self.http, name, {"q": "teas"})
                # Never isError: three error results pause the server name in Hermes.
                self.assertEqual(result, {"content": [{"type": "text", "text": reply}], "isError": False})
                call_id = self.task.started[-1][0]
                self.assertEqual((self.task.started[-1][1], self.task.outcomes[call_id][1]), (label, outcome))
        running, settled = self.mailbox.get_nowait(), self.mailbox.get_nowait()
        self.assertEqual((type(running), type(settled)), (CallRunning, CallSettled))
        self.assertEqual(json.loads(running.call["arguments"]), {"q": "teas"})

    async def test_a_call_whose_routing_raises_is_not_run(self):
        # A failed_output of its own shows whose text the answer is.
        task = FakeTaskContext()
        task.texts = task.texts.model_copy(update={"failed_output": "{name} broke: {error}"})
        task.route = mock.Mock(side_effect=RuntimeError("the gate broke"))
        _, client = await self.worker(task)
        result = await client.call(self.http, "lookup", {})
        self.assertEqual(
            (result["content"][0]["text"], result["isError"]), ("lookup broke: RuntimeError: the gate broke", False)
        )
        self.assertEqual(task.started, [])

    async def test_a_rebound_door_serves_only_the_same_toolset(self):
        door, client = await self.worker()
        later = FakeTaskContext(work_id="W2", task_id="W2.1")
        self.assertTrue(door.rebind(later, (Tools(),)))
        self.assertEqual((await client.call(self.http, "lookup", {}))["content"][0]["text"], '{"found": "lookup"}')
        self.assertEqual(([label for _, label in later.started], self.task.started), (["shop"], []))
        self.assertFalse(door.rebind(FakeTaskContext(declared=()), (Tools(),)))
        menu = asyncio.ensure_future(client.call(self.http, "get_menu", {}))
        while not isinstance(event := await asyncio.wait_for(self.mailbox.get(), 5), AppCall):
            pass
        self.assertFalse(door.rebind(FakeTaskContext(), (Tools(),)))
        event.held.reply("{}")
        await menu
        self.bridge.close(door, "")
        self.assertFalse(door.rebind(FakeTaskContext(), (Tools(),)))

    async def test_the_conductor_door_places_each_call_as_a_decision(self):
        placed = []

        async def place(decision):
            if isinstance(decision, DecisionRejected):
                return json.dumps({"status": "rejected", "error": str(decision)})
            placed.append(decision)
            if len(placed) > 1:
                raise RuntimeError("the IM broke")
            return "Started W1 with W1.1."

        words = vocabulary()
        # A template of its own shows whose text the answer is.
        words.failed = "{name} broke: {error}"
        door = ConductorDoor("c1", words)
        client = await self.open(door)
        assert await client.names(self.http) == ["submit_decision"]
        schema = Draft202012Validator(door.tools()[0]["input_schema"])
        targeted = {"action": "stop", "delegations": ["d1", "d2"], "targets": [{"work_id": "W1"}]}
        stop_all = {"action": "stop", "delegations": ["d3"], "scope": "all"}
        self.assertTrue(schema.is_valid({"actions": [targeted, stop_all]}))
        self.assertFalse(schema.is_valid({"actions": [{**targeted, "scope": "all"}]}))
        self.assertFalse(schema.is_valid({"actions": [{**stop_all, "delegations": ["d1", "d2"]}]}))

        async def answer(name, arguments):
            result = await client.call(self.http, name, arguments)
            self.assertFalse(result["isError"])
            return result["content"][0]["text"]

        start = {"actions": [{"action": "start", "delegations": ["d1"], "tasks": [{"brief": "Caller request."}]}]}
        self.assertEqual(await answer("submit_decision", start), TEXTS.refusal("idle"))
        door.bind(place)
        self.assertEqual(await answer("submit_decision", start), "Started W1 with W1.1.")
        malformed = json.loads(await answer("submit_decision", {}))
        self.assertEqual(malformed["status"], "rejected")
        self.assertIn("actions", malformed["error"])
        self.assertEqual(await answer("submit_decision", start), "submit_decision broke: RuntimeError: the IM broke")
        self.assertEqual(len(placed), 2)


class Whose:
    """A tool source whose one tool notes the call it runs for, in its call and in a task the call starts."""

    label = "shop"

    def __init__(self):
        self.seen = []

    def tools(self):
        return [{"type": "function", "name": "whose", "parameters": {"type": "object", "properties": {}}}]

    async def execute(self, call_id, name, arguments):
        self.seen += [CALL.get(), await asyncio.create_task(self.read())]
        return "{}"

    async def read(self):
        return CALL.get()


@contextlib.asynccontextmanager
async def served(door):
    """Serve ``door`` on a real bridge; yield a runtime's client of it and the HTTP client it posts with."""
    bridge = McpBridge(Bridge(bind="127.0.0.1:0"))
    await bridge.start()
    try:
        async with httpx.AsyncClient(timeout=10) as http:
            server = bridge.open(door)
            client = McpClient(server.url, server.token)
            await client.connect(http)
            yield client, http
    finally:
        await bridge.aclose()


class DoorContextTests(unittest.TestCase):
    """A door's calls run in the context of the call its session serves, on each loop: its log lines carry its id."""

    def on_each_loop(self, scenario):
        for name, loop in LOOPS.items():
            with self.subTest(loop=name):
                asyncio.run(scenario(), loop_factory=loop)

    def test_a_doors_calls_run_in_the_context_its_session_was_opened_in(self):
        # The bridge's server runs in a context of its own and serves every call's doors.
        async def scenario():
            source = Whose()
            opened = CALL.set("call B")
            door = WorkerDoor("w1", FakeTaskContext(declared=()), (source,), asyncio.Queue(), tool_timeout_seconds=5)
            CALL.reset(opened)
            async with served(door) as (client, http):
                await client.call(http, "whose", {})
            self.assertEqual(source.seen, ["call B", "call B"])

        self.on_each_loop(scenario)

    def test_a_door_bound_again_in_a_later_call_runs_in_that_calls_context(self):
        # A conductor kept for a later call: its decisions there log under that call's id.
        async def scenario():
            seen = []

            async def place(decision):
                seen.append(CALL.get())
                return "Started W1 with W1.1."

            door = ConductorDoor("c1", vocabulary())
            async with served(door) as (client, http):
                for call in ("call A", "call B"):
                    bound = CALL.set(call)
                    door.bind(place)
                    CALL.reset(bound)
                    await client.call(
                        http,
                        "submit_decision",
                        {
                            "actions": [
                                {"action": "start", "delegations": ["d1"], "tasks": [{"brief": "Caller request."}]}
                            ]
                        },
                    )
            self.assertEqual(seen, ["call A", "call B"])

        self.on_each_loop(scenario)


def ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.bind(("::1", 0))
    except OSError:
        return False
    return True


class BridgeBindTests(unittest.IsolatedAsyncioTestCase):
    async def test_loopback_bridge_accepts_only_the_advertised_authority_in_addition_to_loopback(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            local_port = probe.getsockname()[1]
        authority = "sandbox.example:8000"
        bridge = McpBridge(Bridge(bind=f"127.0.0.1:{local_port}", advertise=f"http://{authority}"))
        self.addAsyncCleanup(bridge.aclose)
        await bridge.start()

        door = WorkerDoor("w1", FakeTaskContext(), (Tools(),), asyncio.Queue(), tool_timeout_seconds=1)
        server = bridge.open(door)
        url = f"http://127.0.0.1:{local_port}/mcp"
        rpc = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        authenticated = McpClient(url, server.token).headers()
        cases = (
            ({**authenticated, "host": authority}, 200),
            ({**authenticated, "host": authority, "origin": f"http://{authority}"}, 200),
            (authenticated, 200),
            ({**authenticated, "host": "sandbox.example:8001"}, 421),
            ({**authenticated, "host": "other.example:8000"}, 421),
            ({"accept": ACCEPT, "host": authority}, 401),
            ({**authenticated, "host": authority, "origin": "http://other.example:8000"}, 403),
        )
        async with httpx.AsyncClient(timeout=2) as http:
            for headers, status in cases:
                with self.subTest(host=headers.get("host"), status=status):
                    response = await http.post(url, headers=headers, json=rpc)
                    self.assertEqual(response.status_code, status)
                    if status == 200:
                        self.assertIn("lookup", [tool["name"] for tool in response.json()["result"]["tools"]])

    async def test_cancelled_start_waiter_leaves_the_next_waiters_waiting_for_the_listener(self):
        bridge = McpBridge(Bridge(bind="127.0.0.1:0"))
        serving, ready = asyncio.Event(), asyncio.Event()
        original_serve = _QuietServer.serve
        starts = 0

        async def delayed_serve(server, sock):
            nonlocal starts
            starts += 1
            serving.set()
            await ready.wait()
            await original_serve(server, sock)

        self.addAsyncCleanup(bridge.aclose)
        with mock.patch.object(_QuietServer, "serve", delayed_serve):
            first = asyncio.create_task(bridge.start())
            try:
                await asyncio.wait_for(serving.wait(), 5)
                first.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await first
                second = asyncio.create_task(bridge.start())
                third = asyncio.create_task(bridge.start())
                await asyncio.sleep(0)
                self.assertFalse(second.done())
                self.assertFalse(third.done())
            finally:
                ready.set()
            await asyncio.wait_for(asyncio.gather(second, third), 5)
        self.assertEqual(starts, 1)

        door = WorkerDoor("w1", FakeTaskContext(), (Tools(),), asyncio.Queue(), tool_timeout_seconds=1)
        server = bridge.open(door)
        async with httpx.AsyncClient(timeout=2) as http:
            client = McpClient(server.url, server.token)
            await client.connect(http)
            self.assertIn("lookup", await client.names(http))

    @unittest.skipUnless(ipv6_loopback(), "this host has no IPv6 loopback")
    async def test_an_ipv6_bind_is_reached_at_its_url_in_brackets(self):
        bridge = McpBridge(Bridge(bind="[::1]:0"))
        await bridge.start()
        self.addAsyncCleanup(bridge.aclose)
        self.assertEqual(bridge.settings.host, "::1")
        self.assertRegex(bridge.url, r"^http://\[::1\]:\d+/mcp$")
        async with httpx.AsyncClient(timeout=10) as http:
            response = await http.post(bridge.url, headers={"accept": ACCEPT}, json={"jsonrpc": "2.0", "id": 1})
        self.assertEqual(response.status_code, 401)

    async def test_a_bind_that_fails_raises_and_closes_its_socket(self):
        taken = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(taken.close)
        in_use, out_of_range = f"127.0.0.1:{taken.getsockname()[1]}", "127.0.0.1:70000"
        for bind, error in ((in_use, OSError), (out_of_range, OverflowError)):
            with self.subTest(bind=bind), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResourceWarning)
                with self.assertRaises(error):
                    await McpBridge(Bridge(bind=bind)).start()
                gc.collect()
                self.assertEqual([str(w.message) for w in caught if issubclass(w.category, ResourceWarning)], [])
