import builtins
import contextlib
import http.client
import json
import multiprocessing
import multiprocessing.connection
import os
import secrets
import socket
import subprocess
import sys
import threading
import typing
import urllib.parse
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterator
from typing import IO
from typing import Any
from typing import Final
from typing import Optional

import numpy as np
from loguru import logger

from . import __version__
from . import _errors
from . import _json
from . import _requests
from . import types


# HttpBackend.list shadows list inside the class, hence builtins.list there.
class HttpBackend:
    # Client's backend for a server: a private one it starts, which exits with
    # this process, or a running osam serve at host. See Client for the
    # arguments.

    _timeout: float | None
    # The private server's Runtime arguments.
    _server_settings: dict[str, Any]
    _lock: threading.Lock
    # host, port and token of the server, swapped whole on a restart, so a
    # request never sends one server's token to another's port.
    _endpoint: tuple[str, int, str | None]
    _https: bool
    _process: "_Process | None"
    # Closing it tells the private server to exit.
    _pipe: IO[bytes] | multiprocessing.connection.Connection | None
    # The last image: its reference, its encoding, and whether the server
    # took it, as a client often sends one image with several prompts.
    _image: tuple[str, str, bool]
    # Whether this client owns its server, set once: _process is briefly
    # None while another request restarts it.
    _private: bool
    _closed: bool

    def __init__(
        self,
        host: str | None = None,
        *,
        device: types.Device | None = None,
        max_loaded_models: int | None = None,
        timeout: float | None = None,
        auto_pull: bool = True,
    ):
        self._timeout = timeout
        # Settings ask for a private server, so they outrank OSAM_HOST, which
        # only picks the server for a caller that sets none.
        private_settings = (device, max_loaded_models, auto_pull) != (None, None, True)
        if not host and not private_settings:
            host = os.environ.get("OSAM_HOST")
        host = host or None
        if host is not None and private_settings:
            raise ValueError(
                "device, max_loaded_models and auto_pull set up a private server; "
                "host has its own"
            )
        if max_loaded_models is not None and max_loaded_models < 1:
            raise ValueError(
                f"max_loaded_models must be 1 or more: {max_loaded_models}"
            )
        self._server_settings = {
            "device": device,
            "max_loaded_models": max_loaded_models or 1,
            "auto_pull": auto_pull,
        }
        self._lock = threading.Lock()
        self._endpoint = ("127.0.0.1", 0, None)
        self._https = False
        self._process = None
        self._pipe = None
        self._image = ("", "", False)
        self._private = host is None
        self._closed = False
        if host is None:
            self._start()
            return
        url = urllib.parse.urlsplit(host if "://" in host else f"http://{host}")
        if url.scheme not in ("http", "https"):
            raise ValueError(f"host must be an http or https URL: {host!r}")
        self._https = url.scheme == "https"
        self._endpoint = (
            url.hostname or "127.0.0.1",
            url.port or (443 if self._https else 11368),
            None,
        )
        server_version: str = self.version()
        if server_version.split(".")[:2] != __version__.split(".")[:2]:
            raise RuntimeError(
                f"osam {__version__} can't use the server at {host}, which runs "
                f"osam {server_version}; their major and minor versions differ"
            )

    def close(self) -> None:
        # Stops the private server, if this backend started one.
        with self._lock:
            self._closed = True
            self._stop()

    def version(self) -> str:
        return self._request(method="GET", path="/api/version")["version"]

    def list(self) -> list[types.ModelInfo]:
        return [
            types.ModelInfo.model_validate(model)
            for model in self._request(method="GET", path="/api/models")["models"]
        ]

    def show(self, *, model: str) -> types.ModelInfo:
        try:
            return types.ModelInfo.model_validate(
                self._request(method="POST", path="/api/show", body={"model": model})
            )
        except _errors.ResponseError as e:
            if e.code != "not_found":
                raise
            return self._find_listed(model=model)

    def _find_listed(self, *, model: str) -> types.ModelInfo:
        name: str = model if ":" in model else f"{model}:latest"
        for info in self.list():
            if info.name == name:
                return info
        raise _errors.NotFoundError(
            f"Model {model!r} not found.", status_code=404, code="model_not_found"
        )

    def ps(self) -> builtins.list[types.RunningModel]:
        return [
            types.RunningModel.model_validate(model)
            for model in self._request(method="GET", path="/api/ps")["models"]
        ]

    def pull(
        self,
        *,
        model: str,
        device: types.Device | None = None,
        progress: Callable[[dict[str, Any]], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        body: dict[str, Any] = {"model": model}
        if device is not None:
            body["device"] = device
        for line in self._stream(path="/api/pull", body=body, cancel=cancel):
            if "error" in line:
                raise _errors.PullError(
                    line["error"], status_code=200, code=line.get("code")
                )
            if progress is not None:
                progress(line)
            if line.get("status") == "success":
                return
        # A cancel ends the stream before its success line.
        if cancel is not None and cancel.is_set():
            raise types.PullCancelledError(f"Pull of {model!r} was cancelled")

    def remove(self, *, model: str) -> None:
        self._request(method="DELETE", path=f"/api/models/{urllib.parse.quote(model)}")

    def load(self, *, request: _requests.LoadRequest) -> types.RunningModel | None:
        body = self._request(method="POST", path="/api/load", body=request.model_dump())
        # None once unloaded, or from an older server, which returns no body.
        return None if body is None else types.RunningModel.model_validate(body)

    def segment(
        self, *, request: _requests.SegmentRequest
    ) -> _requests.SegmentResponse:
        assert not isinstance(request.image, str)
        image: np.ndarray = request.image
        body: dict[str, Any] = request.model_dump(
            mode="json",
            exclude={"image"}
            | (set() if request.include_mask_logits else {"include_mask_logits"}),
            exclude_none=True,
        )

        def post(image_field: str) -> _requests.SegmentResponse:
            response = _requests.SegmentResponse.model_validate(
                self._request(
                    method="POST",
                    path="/api/segment",
                    body=body | {"image": image_field},
                ),
                context={"canvas_size": (image.shape[1], image.shape[0])},
            )
            self._image = (ref, encoded, True)
            return response

        # Hashing takes a fraction of the time PNG encoding does. Read and
        # written whole, so a concurrent call can't mix up two images.
        ref: str = _json.image_ref(image=image)
        cached_ref, encoded, sent = self._image
        if cached_ref != ref:
            encoded = _json.image_ndarray_to_b64data(ndarray=image)
        elif sent:
            # Sent before, so the server likely has its embedding; 412 if not,
            # such as for another model or after a restart.
            try:
                return post(ref)
            except _errors.ResponseError as e:
                missing: _errors.Reported = _errors.REPORTED[_errors.UnknownImageError]
                if e.code != missing.code:
                    raise
        return post(encoded)

    def track(
        self,
        *,
        request: _requests.TrackRequest,
        progress: Callable[[types.TrackProgress], None] | None = None,
    ) -> types.TrackResponse:
        # Every frame by reference first.
        frames: list[np.ndarray] = typing.cast(list[np.ndarray], request.frames)
        refs: list[str] = [_json.image_ref(image=frame) for frame in frames]
        body: dict[str, Any] = request.model_dump(
            mode="json", exclude={"frames"}, exclude_none=True
        )
        callback_failed = False
        canvas_size = (frames[0].shape[1], frames[0].shape[0])

        def post(sent: list[str]) -> types.TrackResponse:
            nonlocal callback_failed
            frames: list[types.TrackFrame] = []
            process = self._process
            with contextlib.closing(
                self._stream(path="/api/track", body=body | {"frames": sent})
            ) as stream:
                for line in stream:
                    if "error" in line:
                        event = types.TrackError.model_validate(line)
                        error = _response_error(
                            status_code=event.status_code,
                            data=json.dumps(line).encode(),
                        )
                        if self._private and event.status_code == 500:
                            stream.close()
                            self._restart(process=process, error=error)
                        raise error
                    if line.get("progress"):
                        if progress is not None:
                            try:
                                progress(types.TrackProgress.model_validate(line))
                            except _errors.ResponseError:
                                callback_failed = True
                                raise
                    elif line.get("done"):
                        return types.TrackResponse(
                            frames=frames, done=types.TrackDone.model_validate(line)
                        )
                    else:
                        frames.append(
                            types.TrackFrame.model_validate(
                                line, context={"canvas_size": canvas_size}
                            )
                        )
            raise RuntimeError("tracking stream ended without a done record")

        # The ones a 412 lists inline, then, if the server lost more, such as
        # in a restart, every one, which can't be missing.
        inline: set[str] = set()
        for attempt in range(3):
            try:
                return post(
                    [
                        _json.image_ndarray_to_b64data(ndarray=frame)
                        if ref in inline
                        else ref
                        for ref, frame in zip(refs, frames)
                    ]
                )
            except _errors.ResponseError as e:
                missing: _errors.Reported = _errors.REPORTED[_errors.UnknownImageError]
                if callback_failed or e.code != missing.code or attempt == 2:
                    raise
                inline |= set(e.images) if attempt == 0 else set(refs)
        raise AssertionError("unreachable")

    def _request(
        self, *, method: str, path: str, body: dict[str, Any] | None = None
    ) -> Any:
        return self._restarting(
            call=lambda: self._send(method=method, path=path, body=body)
        )

    def _restarting(self, *, call: Callable[[], Any]) -> Any:
        process = self._process
        try:
            with self._restart_on_timeout():
                return call()
        except TimeoutError:
            raise  # an OSError, but not one to retry
        except (OSError, http.client.HTTPException) as e:
            if not self._private:
                raise
            error: Exception = e
        except _errors.ResponseError as e:
            if not self._private or e.status_code != _errors.INTERNAL.status_code:
                raise
            error = e
        # The private server crashed, or failed in a way that can leave it
        # broken, such as a CUDA load that keeps its memory: start a new one.
        self._restart(process=process, error=error)
        with self._restart_on_timeout():
            return call()

    @contextlib.contextmanager
    def _restart_on_timeout(self) -> Iterator[None]:
        # Stops a hung private server and re-raises; the request would likely
        # time out again, so it isn't retried.
        process = self._process
        try:
            yield
        except TimeoutError as e:
            if self._private:
                self._restart(process=process, error=e)
            raise

    def _restart(self, *, process: Optional["_Process"], error: Exception) -> None:
        logger.warning("Restarting the osam server after: {error}", error=error)
        with self._lock:
            if self._closed:
                raise RuntimeError("the osam client is closed") from error
            # Unless another request restarted it already.
            if self._process is process:
                self._stop()
                self._start()

    def _send(self, *, method: str, path: str, body: dict[str, Any] | None) -> Any:
        connection = self._connect(method=method, path=path, body=body)
        try:
            response = connection.getresponse()
            data: bytes = response.read()
        finally:
            connection.close()
        if response.status >= 400:
            raise _response_error(status_code=response.status, data=data)
        return json.loads(data) if data else None

    def _stream(
        self,
        *,
        path: str,
        body: dict[str, Any],
        cancel: threading.Event | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        # Retries like _request only until the stream starts; a timeout after
        # that restarts a private server and raises. Setting cancel shuts the
        # connection down, which ends a read waiting on the server, and the
        # stream with it, whatever the read had got to.
        done = threading.Event()
        try:
            try:
                connection, response = self._restarting(
                    call=lambda: self._open_stream(
                        path=path, body=body, cancel=cancel, done=done
                    )
                )
            except _Cancelled:
                return
            try:
                with self._restart_on_timeout():
                    for line in response:
                        yield json.loads(line)
            # ValueError: a line the shutdown cut in half.
            except (OSError, http.client.HTTPException, ValueError):
                if cancel is None or not cancel.is_set():
                    raise
            finally:
                # Closing it early tells the server to stop, as for an
                # unfinished pull. The response holds the socket once the
                # connection lets go of it, as for "Connection: close".
                response.close()
                connection.close()
        finally:
            done.set()

    def _open_stream(
        self,
        *,
        path: str,
        body: dict[str, Any],
        cancel: threading.Event | None = None,
        done: threading.Event | None = None,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        # Raises _Cancelled when a cancel cuts the wait for the headers short.
        connection = self._connect(method="POST", path=path, body=body)
        if cancel is not None:
            assert done is not None
            # Watches the socket before getresponse, which can wait on a
            # stalled server, and which drops it from a connection that will
            # close.
            threading.Thread(
                target=_shut_down_on_cancel,
                kwargs={"sock": connection.sock, "cancel": cancel, "done": done},
                daemon=True,
            ).start()
        try:
            response = connection.getresponse()
            if response.status >= 400:
                raise _response_error(status_code=response.status, data=response.read())
        except BaseException as e:
            connection.close()
            # Not an OSError, so that _restarting doesn't restart the server.
            # A cancel can also cut an error body short.
            if cancel is not None and cancel.is_set() and isinstance(e, Exception):
                raise _Cancelled from e
            raise
        return connection, response

    def _connect(
        self, *, method: str, path: str, body: dict[str, Any] | None
    ) -> http.client.HTTPConnection:
        host, port, token = self._endpoint
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        connection = (
            http.client.HTTPSConnection if self._https else http.client.HTTPConnection
        )(host, port, timeout=self._timeout)
        connection.request(
            method,
            path,
            body=None if body is None else json.dumps(body),
            headers=headers,
        )
        return connection

    def _start(self) -> None:
        token: str = secrets.token_urlsafe(32)
        if getattr(sys, "frozen", False):
            process, pipe, port = _start_frozen(
                token=token, settings=self._server_settings
            )
        else:
            process, pipe, port = _start_subprocess(
                token=token, settings=self._server_settings
            )
        # The endpoint first: a request that sees the new process must also see
        # its endpoint, or it would restart a healthy server.
        self._endpoint = ("127.0.0.1", port, token)
        self._process, self._pipe = process, pipe

    def _stop(self) -> None:
        if self._process is None:
            return
        assert self._pipe is not None
        self._pipe.close()
        if not _wait(process=self._process, timeout=10):
            self._process.kill()
            _wait(process=self._process, timeout=None)
        self._process = self._pipe = None


_Process = subprocess.Popen | multiprocessing.process.BaseProcess


def _start_subprocess(
    *, token: str, settings: dict[str, Any]
) -> tuple[_Process, IO[bytes], int]:
    # A fresh interpreter, unlike multiprocessing, which re-runs the caller's
    # script in the child unless it is guarded by `if __name__ == "__main__"`.
    process = subprocess.Popen(
        [sys.executable, "-c", "from osam._http import _serve_stdio; _serve_stdio()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        process.stdin.write(json.dumps({"token": token, "settings": settings}).encode())
        process.stdin.write(b"\n")
        process.stdin.flush()
        # ponytail: no timeout, the child exits rather than hangs on a failed start.
        line: bytes = process.stdout.readline()
        if not line:
            raise RuntimeError(
                f"osam server exited with code {process.wait()} on start"
            )
        port: int = _started_port(message=json.loads(line))
    except BaseException:
        process.kill()
        process.stdin.close()
        raise
    finally:
        process.stdout.close()  # the child reports only how it started
    return process, process.stdin, port


def _start_frozen(
    *, token: str, settings: dict[str, Any]
) -> tuple[_Process, multiprocessing.connection.Connection, int]:
    # A frozen application has no Python to run, so the server runs from its
    # executable through multiprocessing.freeze_support().
    # Long enough to import onnxruntime from a slow disk.
    START_TIMEOUT: Final = 120

    context = multiprocessing.get_context("spawn")
    conn, child_conn = context.Pipe()
    process = context.Process(
        target=_serve_connection,
        kwargs={"conn": child_conn, "token": token, "settings": settings},
        name="osam-server",
        daemon=True,
    )
    process.start()
    child_conn.close()
    try:
        if not conn.poll(START_TIMEOUT):
            raise RuntimeError("osam server did not start in time")
        port: int = _started_port(message=conn.recv())
    except BaseException as e:
        process.kill()
        conn.close()
        if isinstance(e, EOFError):
            raise RuntimeError(
                f"osam server exited with code {process.exitcode} on start"
            ) from None
        raise
    return process, conn, port


class _Cancelled(Exception):
    # A stream that a cancel cut short before its headers arrived.
    pass


def _shut_down_on_cancel(
    *,
    sock: socket.socket,
    cancel: threading.Event,
    done: threading.Event,
) -> None:
    # ponytail: polls, as a thread can't wait for either of two events; a
    # cancel lands within 0.1 s.
    while not cancel.wait(timeout=0.1):
        if done.is_set():
            return
    if done.is_set():
        return
    with contextlib.suppress(OSError):  # closed meanwhile
        sock.shutdown(socket.SHUT_RDWR)
    if sys.platform == "win32":
        # Windows wakes a blocked recv only on closesocket, which close
        # defers while the response's file holds the socket.
        with contextlib.suppress(OSError, ValueError):
            socket.socket(fileno=sock.detach()).close()


def _wait(*, process: _Process, timeout: float | None) -> bool:
    # True once the process exited.
    if isinstance(process, subprocess.Popen):
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return True
    process.join(timeout=timeout)
    return not process.is_alive()


def _response_error(*, status_code: int, data: bytes) -> _errors.ResponseError:
    code: str | None = None
    images: list[str] | None = None
    result: str | None = None
    device: str | None = None
    try:
        body: dict[str, Any] = json.loads(data)
        message: str = body["error"]
        code = body.get("code")
        images = body.get("images")
        result = body.get("result")
        device = body.get("device")
    except (ValueError, KeyError, TypeError, AttributeError):
        message = data.decode(errors="replace")
    error_type: type[_errors.ResponseError] = _errors.RESPONSE_ERRORS.get(
        status_code, _errors.ResponseError
    )
    return error_type(
        message,
        status_code=status_code,
        code=code,
        images=images,
        result=result,
        device=device,
    )


def _serve_stdio() -> None:
    # The child of _start_subprocess: settings on stdin, how it started on
    # stdout, and stdin closing when the parent exits.
    start: dict[str, Any] = json.loads(sys.stdin.readline())
    # Without a stderr, as under pythonw.exe, stray output goes nowhere.
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    # Keep stray output, native libraries' too, off the start line.
    stdout = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def report(message: dict[str, Any]) -> None:
        stdout.write(json.dumps(message) + "\n")
        stdout.flush()

    _serve(
        token=start["token"],
        settings=start["settings"],
        report=report,
        wait_for_parent=sys.stdin.read,
    )


def _serve_connection(
    *,
    conn: multiprocessing.connection.Connection,
    token: str,
    settings: dict[str, Any],
) -> None:
    def wait_for_parent() -> None:
        try:
            conn.recv()
        except EOFError:
            pass

    _serve(
        token=token,
        settings=settings,
        report=conn.send,
        wait_for_parent=wait_for_parent,
    )


def _serve(
    *,
    token: str,
    settings: dict[str, Any],
    report: Callable[[dict[str, Any]], object],
    wait_for_parent: Callable[[], object],
) -> None:
    # A windowed frozen application, such as a PyInstaller --noconsole build,
    # has no standard streams, and logging to them fails.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    started: bool = False

    def report_port(port: int) -> None:
        nonlocal started
        started = True
        report({"port": port})

    try:
        from . import _runtime
        from . import _server

        _server.run_private(
            token=token,
            runtime=_runtime.Runtime(**settings),
            report_port=report_port,
            wait_for_parent=wait_for_parent,
        )
    except Exception as e:  # e.g. a broken onnxruntime install
        if started:
            raise
        # To the parent, which reports it, rather than a traceback on stderr.
        report({"error": f"{type(e).__name__}: {e}"})
        sys.exit(1)


def _started_port(*, message: dict[str, Any]) -> int:
    if "error" in message:
        raise RuntimeError(f"osam server failed to start: {message['error']}")
    return message["port"]
