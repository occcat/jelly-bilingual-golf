#!/usr/bin/env python3
"""Concurrency-2 Google Colab GPU job runner driven by ego-browser.

Designed for Wave 1 smoke testing and Wave 2 parallel bilingual Jelly training:
  - Enforces a strict maximum of 2 concurrent Colab sessions via fcntl file locks
    on `/Users/huiliu/tmp/.colab_locks/slot_{1,2}.lock`.
  - Serializes short `ego-browser nodejs` RPC rounds via `browser_rpc.lock` so
    Slot 1 and Slot 2 can execute long GPU jobs concurrently inside the shared
    dedicated TaskSpace `"colab-gpu-cluster"` without tab collisions or RPC races.
  - Never touches user-owned TaskSpaces (`ownership === "user"`) and never
    navigates `p1` (always opens a fresh `about:blank` tab via `task.newPage()`
    to bypass the New Tab extension CDP trap).
  - Always disconnects and deletes ONLY the slot's own Colab runtime in a
    `finally` block (even on errors, timeouts, or SIGINT/SIGTERM).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

DEFAULT_LOCK_DIR = Path("/Users/huiliu/tmp/.colab_locks")
TASK_SPACE_NAME = "colab-gpu-cluster"
SCRATCHPAD_URL = "https://colab.research.google.com/notebooks/empty.ipynb"
JSON_BEGIN_MARKER = "===COLAB_JSON_BEGIN==="
JSON_END_MARKER = "===COLAB_JSON_END==="

VALID_SLOTS = (1, 2)
GPU_ARIA_LABELS: dict[str, str] = {
    "H100": "H100 GPU",
    "A100": "A100 GPU",
    "L4": "L4 GPU",
    "T4": "T4 GPU",
    "CPU": "CPU",
}
GPU_RANK: dict[str, int] = {
    "H100": 5,
    "A100": 4,
    "G4": 3,
    "L4": 3,
    "V100": 2,
    "T4": 1,
    "CPU": 0,
}
AUTO_GPU_ORDER = ("A100", "L4", "T4")


class ColabRunnerError(RuntimeError):
    """Base error raised by the Colab GPU runner."""


class SlotBusyError(ColabRunnerError):
    """Raised when the requested Colab concurrency slot is already locked."""


class ColabRPCError(ColabRunnerError):
    """Raised when an ego-browser nodejs RPC round fails."""


class ColabExecutionError(ColabRunnerError):
    """Raised when the remote Colab Python cell fails or times out."""


class ColabOutputParseError(ColabRunnerError):
    """Raised when JSON markers cannot be found or parsed from cell stdout."""


@dataclass
class ColabJobResult:
    """Structured result returned by `run_colab_job`."""

    slot: int
    job_id: str
    gpu_requested: str
    gpu_actual: str
    vram_gb: float
    elapsed_sec: float
    data: Any
    stdout: str
    stderr: str
    execution_status: str
    uploaded_files: list[str] = field(default_factory=list)


class SlotLock:
    """Exclusive fcntl file lock enforcing max concurrency = 2 (slots 1 and 2)."""

    def __init__(
        self,
        slot: int,
        lock_dir: Path = DEFAULT_LOCK_DIR,
        timeout: float = 0.0,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        if slot not in VALID_SLOTS:
            raise ValueError(f"Invalid Colab slot {slot!r}; must be one of {VALID_SLOTS}.")
        self.slot = slot
        self.lock_dir = Path(lock_dir)
        self.lock_path = self.lock_dir / f"slot_{slot}.lock"
        self.timeout = max(0.0, float(timeout))
        self.metadata = metadata or {}
        self._fd: Optional[int] = None

    def acquire(self) -> "SlotLock":
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    holder = _safe_read_text(self.lock_path).strip()
                    os.close(fd)
                    raise SlotBusyError(
                        f"Colab slot {self.slot} ({self.lock_path}) is already in use"
                        + (f": {holder}" if holder else ".")
                    )
                time.sleep(0.25)

        self._fd = fd
        payload = {
            "slot": self.slot,
            "pid": os.getpid(),
            "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **self.metadata,
        }
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, (json.dumps(payload) + "\n").encode("utf-8"))
        os.fsync(fd)
        return self

    def release(self) -> None:
        if self._fd is not None:
            try:
                os.ftruncate(self._fd, 0)
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None

    def __enter__(self) -> "SlotLock":
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class _BrowserRpcLock:
    """Short-lived mutex serializing `ego-browser nodejs` CLI invocations."""

    def __init__(self, lock_dir: Path = DEFAULT_LOCK_DIR, timeout: float = 120.0) -> None:
        self.lock_dir = Path(lock_dir)
        self.lock_path = self.lock_dir / "browser_rpc.lock"
        self.timeout = timeout
        self._fd: Optional[int] = None

    def __enter__(self) -> "_BrowserRpcLock":
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._fd = fd
                return self
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    os.close(fd)
                    raise ColabRPCError(
                        f"Timed out waiting {self.timeout:.0f}s for {self.lock_path}"
                    )
                time.sleep(0.15)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None


def is_other_slot_locked(my_slot: int, lock_dir: Path = DEFAULT_LOCK_DIR) -> bool:
    """Return True if another Colab concurrency slot currently holds its fcntl lock."""
    for slot in VALID_SLOTS:
        if slot == my_slot:
            continue
        lock_path = Path(lock_dir) / f"slot_{slot}.lock"
        if not lock_path.exists():
            continue
        fd = os.open(str(lock_path), os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        except BlockingIOError:
            return True
        finally:
            os.close(fd)
    return False


def _safe_read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def extract_json_block(
    text: str,
    begin_marker: str = JSON_BEGIN_MARKER,
    end_marker: str = JSON_END_MARKER,
) -> Any:
    """Extract and parse the last JSON payload delimited by begin/end markers."""
    pattern = re.compile(
        re.escape(begin_marker) + r"(.*?)" + re.escape(end_marker),
        re.DOTALL,
    )
    matches = pattern.findall(text)
    if not matches:
        tail = text[-1200:] if len(text) > 1200 else text
        raise ColabOutputParseError(
            f"Could not find {begin_marker} ... {end_marker} in Colab stdout.\n"
            f"Stdout tail:\n{tail}"
        )
    raw = matches[-1].strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ColabOutputParseError(
            f"Invalid JSON between {begin_marker} and {end_marker}: {exc}\nRaw:\n{raw[:1200]}"
        ) from exc


def _js_common_helpers() -> str:
    """Reusable JavaScript helpers injected into every `ego-browser nodejs` round."""
    return r"""
const RPC_RESULT_PREFIX = "__COLAB_RPC_RESULT__:";

function emitResult(obj) {
  console.log(RPC_RESULT_PREFIX + JSON.stringify(obj));
}

async function getOrCreateSpace(spaceName, allowCreate = true) {
  const spaces = await listTaskSpaces();
  // STRICT SAFETY: never touch user-owned spaces.
  const entry = spaces.find((s) => s.name === spaceName && s.ownership !== "user");
  if (!entry) {
    if (!allowCreate) return null;
    return await createTaskSpace(spaceName);
  }
  if (entry.ownership === "agentDelegatedToUser") {
    return await takeOverTaskSpace(spaceName);
  }
  return await useTaskSpace(spaceName);
}

async function findSlotPage(task, pageLabel, jobId) {
  const tabs = await task.tabs();
  if (pageLabel) {
    const byLabel = tabs.find((t) => t.label === pageLabel && t.label !== "p1");
    if (byLabel) {
      return task.page(byLabel.label);
    }
  }
  // Fallback: scan non-p1 Colab tabs for matching window.__colabJobId
  for (const t of tabs) {
    if (!t.label || t.label === "p1") continue;
    if (!String(t.url || "").includes("colab.research.google.com")) continue;
    const p = task.page(t.label);
    try {
      const id = await p.evaluate(() => window.__colabJobId || null);
      if (id === jobId) return p;
    } catch {}
  }
  return null;
}

async function clickFirst(page, selectors, timeoutMs = 4000) {
  let lastErr = null;
  for (const sel of selectors) {
    try {
      await page.click(sel, { timeout: timeoutMs });
      return sel;
    } catch (e) {
      lastErr = e;
    }
  }
  throw new Error("None of selectors clickable: " + JSON.stringify(selectors) + " | last=" + String(lastErr));
}

async function gotoColab(page, url, waitMonaco = true) {
  try {
    await page.goto(url, { timeout: 45000 });
  } catch (err) {
    const curUrl = await page.url().catch(() => "");
    if (!String(curUrl).includes("colab.research.google.com")) {
      throw err;
    }
  }
  await page.waitForFunction(
    (needMonaco) => {
      const hasCells = !!window.colab?.global?.notebook?.cells?.length;
      if (!needMonaco) return hasCells;
      return hasCells && !!window.monaco?.editor?.getEditors?.().length;
    },
    waitMonaco,
    { timeout: 45000 }
  );
}

async function dismissAlertDialogs(page) {
  for (let round = 0; round < 3; round++) {
    const clicked = await page.evaluate(() => {
      const dialogs = [...document.querySelectorAll('md-dialog[open], mwc-dialog[open], [role="alertdialog"], [role="dialog"]')];
      if (!dialogs.length) return false;
      const okLabels = new Set(["确定", "OK", "Ok", "Got it", "知道了", "继续", "Continue"]);
      for (const d of dialogs) {
        const btns = [...d.querySelectorAll("button, md-text-button, md-filled-button, mwc-button")];
        for (const b of btns) {
          const txt = (b.textContent || "").trim();
          const aria = (b.getAttribute("aria-label") || "").trim();
          if (okLabels.has(txt) || okLabels.has(aria)) {
            b.click();
            return true;
          }
        }
      }
      return false;
    });
    if (!clicked) break;
    await page.waitForTimeout(400);
  }
}

async function selectGpuAccelerator(page, ariaLabel, highRam) {
  await dismissAlertDialogs(page);
  await clickFirst(page, [
    'role:button[name="代码执行程序"]',
    'role:button[name="Runtime"]',
  ], 5000);
  await page.waitForTimeout(450);
  await clickFirst(page, [
    'role:menuitem[name="更改运行时类型"]',
    'role:menuitem[name="Change runtime type"]',
  ], 5000);
  await page.waitForTimeout(800);

  await page.click(`css:input[aria-label="${ariaLabel}"]`, { timeout: 5000 });
  await page.waitForTimeout(300);

  if (highRam) {
    try {
      const sw = await page.evaluate(() => {
        const el = document.querySelector('input[aria-label="高 RAM"], input[aria-label="High-RAM"]');
        return el ? { exists: true, checked: !!el.checked, disabled: !!el.disabled } : { exists: false };
      });
      if (sw.exists && !sw.checked && !sw.disabled) {
        await clickFirst(page, [
          'css:input[aria-label="高 RAM"]',
          'css:input[aria-label="High-RAM"]',
        ], 2000);
        await page.waitForTimeout(200);
      }
    } catch {}
  }

  await clickFirst(page, [
    'role:button[name="保存"]',
    'role:button[name="Save"]',
  ], 5000);
  await page.waitForTimeout(1000);
  await dismissAlertDialogs(page);
}

async function disconnectCurrentRuntime(page) {
  let method = "unassignCurrentVm";
  try {
    await page.evaluate(async () => {
      const nb = window.colab?.global?.notebook;
      if (nb?.kernel?.unassignCurrentVm) {
        await nb.kernel.unassignCurrentVm({ skipConfirm: true });
      }
    });
    await page.waitForTimeout(2000);
  } catch (e) {
    method = "ui_fallback:" + String(e?.message || e);
  }

  const stateAfterJs = await page.evaluate(() => {
    const nb = window.colab?.global?.notebook;
    return nb?.kernel?.getState?.() || nb?.kernel?.state || null;
  }).catch(() => null);

  if (stateAfterJs && stateAfterJs !== "connect") {
    try {
      await dismissAlertDialogs(page);
      await clickFirst(page, [
        'role:button[name="代码执行程序"]',
        'role:button[name="Runtime"]',
      ], 4000);
      await page.waitForTimeout(400);
      await clickFirst(page, [
        'role:menuitem[name="断开连接并删除运行时"]',
        'role:menuitem[name="Disconnect and delete runtime"]',
      ], 4000);
      await page.waitForTimeout(700);
      await clickFirst(page, [
        'role:button[name="是"]',
        'role:button[name="Yes"]',
      ], 4000);
      await page.waitForTimeout(2500);
    } catch {}
  }

  const finalState = await page.evaluate(() => {
    const nb = window.colab?.global?.notebook;
    return nb?.kernel?.getState?.() || nb?.kernel?.state || null;
  }).catch(() => null);

  return { method, finalState };
}

async function extractCellOutputs(page) {
  return await page.evaluate(() => {
    const nb = window.colab?.global?.notebook;
    const cell = nb?.cells?.[0];
    const model = cell?.model || cell?.model_;
    const json = model?.toJson ? model.toJson() : null;
    const outputs = json?.outputs || [];
    const stdoutParts = [];
    const stderrParts = [];
    let errorInfo = null;
    for (const out of outputs) {
      if (out.output_type === "stream") {
        const txt = Array.isArray(out.text) ? out.text.join("") : String(out.text || "");
        if (out.name === "stderr") stderrParts.push(txt);
        else stdoutParts.push(txt);
      } else if (out.output_type === "execute_result" || out.output_type === "display_data") {
        const plain = out.data?.["text/plain"];
        if (plain) {
          stdoutParts.push(Array.isArray(plain) ? plain.join("") : String(plain));
        }
      } else if (out.output_type === "error") {
        errorInfo = {
          ename: out.ename || "Error",
          evalue: out.evalue || "",
          traceback: Array.isArray(out.traceback) ? out.traceback.join("\n") : String(out.traceback || ""),
        };
      }
    }
    return {
      executionCount: cell?.getExecutionCount?.() ?? null,
      executionStatus: json?.metadata?.executionInfo?.status || null,
      elapsedMs: json?.metadata?.executionInfo?.elapsed ?? null,
      stdout: stdoutParts.join(""),
      stderr: stderrParts.join(""),
      error: errorInfo,
    };
  });
}
"""


def _run_ego_rpc(
    js_body: str,
    payload: dict[str, Any],
    lock_dir: Path = DEFAULT_LOCK_DIR,
    rpc_timeout: float = 120.0,
) -> dict[str, Any]:
    """Execute one serialized `ego-browser nodejs` RPC round and return its parsed JSON."""
    payload_fd, payload_path = tempfile.mkstemp(prefix="colab_rpc_", suffix=".json", dir="/tmp")
    try:
        with os.fdopen(payload_fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

        full_script = (
            'const fs = await import("node:fs/promises");\n'
            f'const PAYLOAD = JSON.parse(await fs.readFile({json.dumps(payload_path)}, "utf8"));\n'
            + _js_common_helpers()
            + "\n"
            + js_body
            + "\n"
        )

        with _BrowserRpcLock(lock_dir=lock_dir):
            proc = subprocess.run(
                ["ego-browser", "nodejs"],
                input=full_script,
                text=True,
                capture_output=True,
                timeout=rpc_timeout,
            )

        prefix = "__COLAB_RPC_RESULT__:"
        result_line: Optional[str] = None
        for line in proc.stdout.splitlines():
            if line.startswith(prefix):
                result_line = line[len(prefix) :]

        if proc.returncode != 0 or result_line is None:
            raise ColabRPCError(
                f"ego-browser nodejs failed (rc={proc.returncode}).\n"
                f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )
        return json.loads(result_line)
    finally:
        try:
            os.unlink(payload_path)
        except OSError:
            pass


def _open_slot_notebook(slot: int, job_id: str, lock_dir: Path) -> str:
    """Open a fresh scratchpad tab via task.newPage() (never navigating p1)."""
    js = r"""
const task = await getOrCreateSpace(PAYLOAD.spaceName, true);
// EXTENSION TRAP FIX: ALWAYS call task.newPage() first, never navigate p1!
const page = await task.newPage();
await gotoColab(page, PAYLOAD.url, true);
await page.evaluate(({ slot, jobId }) => {
  window.__colabSlot = slot;
  window.__colabJobId = jobId;
}, { slot: PAYLOAD.slot, jobId: PAYLOAD.jobId });

emitResult({
  pageLabel: page.label,
  url: await page.url(),
  title: await page.title(),
});
"""
    res = _run_ego_rpc(
        js,
        {
            "spaceName": TASK_SPACE_NAME,
            "url": SCRATCHPAD_URL,
            "slot": slot,
            "jobId": job_id,
        },
        lock_dir=lock_dir,
        rpc_timeout=90.0,
    )
    return str(res["pageLabel"])


def _select_and_start_cell(
    page_label: str,
    job_id: str,
    code: str,
    lock_dir: Path,
    gpu_aria_label: Optional[str] = None,
    high_ram: bool = False,
    disconnect_first: bool = False,
) -> dict[str, Any]:
    """Optionally select GPU, inject Python into cell 0 via Monaco, and trigger execution."""
    js = r"""
const task = await getOrCreateSpace(PAYLOAD.spaceName, false);
if (!task) throw new Error("TaskSpace missing: " + PAYLOAD.spaceName);
const page = await findSlotPage(task, PAYLOAD.pageLabel, PAYLOAD.jobId);
if (!page) throw new Error("Slot page missing: " + PAYLOAD.pageLabel);

if (PAYLOAD.disconnectFirst) {
  await disconnectCurrentRuntime(page);
}

if (PAYLOAD.gpuAriaLabel) {
  await selectGpuAccelerator(page, PAYLOAD.gpuAriaLabel, PAYLOAD.highRam);
}

await dismissAlertDialogs(page);

const prep = await page.evaluate((code) => {
  const nb = window.colab.global.notebook;
  const cell = nb.cells[0];
  const model = cell.model || cell.model_;
  const prevCount = cell.getExecutionCount?.() ?? 0;
  model.removeOutputs();
  const editors = window.monaco.editor.getEditors();
  if (!editors.length) throw new Error("Monaco editor unavailable");
  editors[0].getModel().setValue(code);
  return { prevCount, codeLen: editors[0].getValue().length };
}, PAYLOAD.code);

await page.evaluate(() => {
  window.colab.global.notebook.cells[0].manualExecute();
});

emitResult({
  pageLabel: page.label,
  prevCount: prep.prevCount,
  codeLen: prep.codeLen,
});
"""
    return _run_ego_rpc(
        js,
        {
            "spaceName": TASK_SPACE_NAME,
            "pageLabel": page_label,
            "jobId": job_id,
            "code": code,
            "gpuAriaLabel": gpu_aria_label,
            "highRam": high_ram,
            "disconnectFirst": disconnect_first,
        },
        lock_dir=lock_dir,
        rpc_timeout=60.0,
    )


def _poll_cell(
    page_label: str,
    job_id: str,
    prev_count: int,
    lock_dir: Path,
) -> dict[str, Any]:
    """Quick 1-second RPC poll checking whether cell 0 finished running."""
    js = r"""
const task = await getOrCreateSpace(PAYLOAD.spaceName, false);
if (!task) throw new Error("TaskSpace missing: " + PAYLOAD.spaceName);
const page = await findSlotPage(task, PAYLOAD.pageLabel, PAYLOAD.jobId);
if (!page) throw new Error("Slot page missing: " + PAYLOAD.pageLabel);

await dismissAlertDialogs(page);

const st = await page.evaluate((prevCount) => {
  const nb = window.colab?.global?.notebook;
  const cell = nb?.cells?.[0];
  const kState = nb?.kernel?.getState?.() || nb?.kernel?.state || null;
  const execCount = cell?.getExecutionCount?.() ?? 0;
  const isRunning = !!cell?.isRunning?.();
  const isPending = !!cell?.isPending?.();
  const busy = nb?.busyCellIds?.size ?? 0;
  const done = execCount > prevCount && !isRunning && !isPending && busy === 0;
  // Read small status toast / runtime chip text via shadow-piercing scan
  const toasts = [...document.querySelectorAll('[role="status"], colab-status-bar, colab-connect-button')]
    .map((el) => (el.textContent || "").trim())
    .filter(Boolean)
    .slice(0, 6);
  // Read last 300 chars of live stdout for progress reporting
  let tail = "";
  try {
    const model = cell?.model || cell?.model_;
    const outs = model?.toJson?.()?.outputs || [];
    const txt = outs
      .filter((o) => o.output_type === "stream")
      .map((o) => (Array.isArray(o.text) ? o.text.join("") : String(o.text || "")))
      .join("");
    tail = txt.slice(-300);
  } catch {}
  return { kState, execCount, isRunning, isPending, busy, done, toasts, tail };
}, PAYLOAD.prevCount);

if (st.done) {
  const out = await extractCellOutputs(page);
  emitResult({ ...st, output: out });
} else {
  emitResult(st);
}
"""
    return _run_ego_rpc(
        js,
        {
            "spaceName": TASK_SPACE_NAME,
            "pageLabel": page_label,
            "jobId": job_id,
            "prevCount": prev_count,
        },
        lock_dir=lock_dir,
        rpc_timeout=45.0,
    )


def _upload_files_to_session(
    page_label: str,
    job_id: str,
    files: Sequence[Path],
    lock_dir: Path,
) -> list[dict[str, Any]]:
    """Upload one or more local files to Colab `/content/` via native file chooser."""
    abs_files = [str(Path(f).resolve()) for f in files]
    js = r"""
const task = await getOrCreateSpace(PAYLOAD.spaceName, false);
if (!task) throw new Error("TaskSpace missing: " + PAYLOAD.spaceName);
const page = await findSlotPage(task, PAYLOAD.pageLabel, PAYLOAD.jobId);
if (!page) throw new Error("Slot page missing: " + PAYLOAD.pageLabel);

await dismissAlertDialogs(page);

// Open left Files pane if not already expanded
const filesOpen = await page.evaluate(() => {
  const btn = document.querySelector('button[aria-label="文件"], button[aria-label="Files"]');
  return btn?.getAttribute("aria-pressed") === "true";
});
if (!filesOpen) {
  await clickFirst(page, [
    'css:button[aria-label="文件"]',
    'css:button[aria-label="Files"]',
  ], 5000);
  await page.waitForTimeout(1500);
}

const uploaded = [];
for (const filePath of PAYLOAD.files) {
  await dismissAlertDialogs(page);
  const chooserPromise = page.waitForFileChooser({ timeout: 10000 });
  await clickFirst(page, [
    'css:button[aria-label="上传到会话存储空间"]',
    'css:button[aria-label="Upload to session storage"]',
  ], 5000);
  const chooser = await chooserPromise;
  await chooser.setFiles(filePath);
  await page.waitForTimeout(1000);
  await dismissAlertDialogs(page);
  uploaded.push(filePath);
}

emitResult({ uploaded });
"""
    _run_ego_rpc(
        js,
        {
            "spaceName": TASK_SPACE_NAME,
            "pageLabel": page_label,
            "jobId": job_id,
            "files": abs_files,
        },
        lock_dir=lock_dir,
        rpc_timeout=120.0,
    )

    # Verify every uploaded file has finished flushing with exact byte size in /content/
    expected = {Path(p).name: Path(p).stat().st_size for p in abs_files}
    verify_code = "\n".join(
        [
            "import json, os, time",
            f"expected = {json.dumps(expected)}",
            "deadline = time.time() + 180",
            "while True:",
            "    sizes = {name: (os.path.getsize('/content/' + name) if os.path.exists('/content/' + name) else -1) for name in expected}",
            "    if all(sizes[n] == expected[n] for n in expected):",
            "        break",
            "    if time.time() >= deadline:",
            "        raise TimeoutError(f'Upload incomplete: got={sizes} expected={expected}')",
            "    time.sleep(0.5)",
            f"print({json.dumps(JSON_BEGIN_MARKER)})",
            "print(json.dumps({'verified': sizes}))",
            f"print({json.dumps(JSON_END_MARKER)})",
        ]
    )
    out = _execute_and_wait(
        page_label=page_label,
        job_id=job_id,
        code=verify_code,
        lock_dir=lock_dir,
        timeout=210.0,
        poll_interval=2.0,
        label="upload-verify",
    )
    parsed = extract_json_block(out["stdout"])
    return [{"name": k, "bytes": v} for k, v in parsed["verified"].items()]


def _teardown_slot_tab(
    slot: int,
    page_label: str,
    job_id: str,
    lock_dir: Path,
) -> dict[str, Any]:
    """Disconnect & delete ONLY this slot's VM, close its tab, and finish space if idle."""
    other_busy = is_other_slot_locked(slot, lock_dir=lock_dir)
    js = r"""
const task = await getOrCreateSpace(PAYLOAD.spaceName, false);
if (!task) {
  emitResult({ status: "space_already_closed" });
} else {
  const page = await findSlotPage(task, PAYLOAD.pageLabel, PAYLOAD.jobId);
  let disconnectInfo = { method: "page_not_found", finalState: null };
  if (page) {
    disconnectInfo = await disconnectCurrentRuntime(page);
    try {
      await page.close();
    } catch {}
  }

  let finishedSpace = false;
  if (!PAYLOAD.otherSlotLocked) {
    const remainingTabs = await task.tabs();
    const otherColabTabs = remainingTabs.filter(
      (t) => t.label !== "p1" && String(t.url || "").includes("colab.research.google.com")
    );
    if (otherColabTabs.length === 0) {
      await task.finish({ keep: [] });
      finishedSpace = true;
    }
  }
  emitResult({
    status: "torn_down",
    disconnectInfo,
    finishedSpace,
  });
}
"""
    return _run_ego_rpc(
        js,
        {
            "spaceName": TASK_SPACE_NAME,
            "pageLabel": page_label,
            "jobId": job_id,
            "otherSlotLocked": other_busy,
        },
        lock_dir=lock_dir,
        rpc_timeout=60.0,
    )


def _execute_and_wait(
    page_label: str,
    job_id: str,
    code: str,
    lock_dir: Path,
    timeout: float,
    poll_interval: float,
    gpu_aria_label: Optional[str] = None,
    high_ram: bool = False,
    disconnect_first: bool = False,
    label: str = "job",
    verbose: bool = True,
) -> dict[str, Any]:
    """Inject code into cell 0, run it, and poll until completion."""
    start_res = _select_and_start_cell(
        page_label=page_label,
        job_id=job_id,
        code=code,
        lock_dir=lock_dir,
        gpu_aria_label=gpu_aria_label,
        high_ram=high_ram,
        disconnect_first=disconnect_first,
    )
    prev_count = int(start_res["prevCount"])
    t0 = time.monotonic()
    last_state_str = ""
    last_tail_len = 0

    while True:
        elapsed = time.monotonic() - t0
        if elapsed > timeout:
            raise ColabExecutionError(
                f"Colab {label} timed out after {elapsed:.1f}s (limit={timeout:.0f}s)."
            )
        time.sleep(poll_interval)
        st = _poll_cell(
            page_label=page_label,
            job_id=job_id,
            prev_count=prev_count,
            lock_dir=lock_dir,
        )
        if verbose:
            state_str = f"kernel={st.get('kState')} running={st.get('isRunning')} pending={st.get('isPending')}"
            tail = st.get("tail") or ""
            if state_str != last_state_str or len(tail) != last_tail_len:
                last_line = tail.strip().splitlines()[-1] if tail.strip() else ""
                msg = f"[colab:{label} +{elapsed:.0f}s] {state_str}"
                if last_line:
                    msg += f" | {last_line[:120]}"
                print(msg, file=sys.stderr, flush=True)
                last_state_str = state_str
                last_tail_len = len(tail)

        if st.get("done"):
            out = st["output"]
            if out.get("error"):
                err = out["error"]
                raise ColabExecutionError(
                    f"Colab {label} raised {err['ename']}: {err['evalue']}\n"
                    f"{err.get('traceback', '')}"
                )
            return out


def _probe_gpu_code() -> str:
    return "\n".join(
        [
            "import json, torch",
            "cuda_ok = torch.cuda.is_available()",
            "info = {",
            "  'cuda': cuda_ok,",
            "  'device': torch.cuda.get_device_name(0) if cuda_ok else 'CPU',",
            "  'vram_gb': round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if cuda_ok else 0.0,",
            "  'torch': torch.__version__,",
            "}",
            f"print({json.dumps(JSON_BEGIN_MARKER)})",
            "print(json.dumps(info))",
            f"print({json.dumps(JSON_END_MARKER)})",
        ]
    )


def _gpu_rank(device_name: str) -> int:
    up = device_name.upper()
    for key, rank in GPU_RANK.items():
        if key != "CPU" and key in up:
            return rank
    return 0


def _gpu_matches_target(device_name: str, target: str) -> bool:
    up = device_name.upper()
    if target == "CPU":
        return True
    return target.upper() in up


def check_active_sessions(lock_dir: Path = DEFAULT_LOCK_DIR) -> dict[str, Any]:
    """Inspect Colab Resources panel in a temporary scratchpad tab and report active sessions."""
    any_slot_locked = any(
        is_other_slot_locked(s, lock_dir=lock_dir) for s in VALID_SLOTS
    )
    js = r"""
const task = await getOrCreateSpace(PAYLOAD.spaceName, true);
const page = await task.newPage();
try {
  await gotoColab(page, PAYLOAD.url, false);
  await clickFirst(page, [
    'role:button[name="代码执行程序"]',
    'role:button[name="Runtime"]',
  ], 5000);
  await page.waitForTimeout(450);
  await clickFirst(page, [
    'role:menuitem[name="查看资源"]',
    'role:menuitem[name="View resources"]',
  ], 5000);
  await page.waitForTimeout(1800);

  const parsed = await page.evaluate(() => {
    const chunks = [];
    const walk = (node) => {
      if (!node) return;
      if (node.nodeType === Node.TEXT_NODE) {
        const t = (node.textContent || "").trim();
        if (t) chunks.push(t);
      }
      if (node.shadowRoot) walk(node.shadowRoot);
      for (const c of node.childNodes || []) walk(c);
    };
    walk(document.body);
    const full = chunks.join("\n");
    const sessMatch =
      full.match(/您有\s*(\d+)\s*个有效会话/) ||
      full.match(/You have\s*(\d+)\s*active session/i);
    const unitsMatch =
      full.match(/可用[：:]\s*([\d.]+)\s*个计算单元/) ||
      full.match(/Available[：:]\s*([\d.]+)\s*compute unit/i);
    return {
      active_sessions: sessMatch ? parseInt(sessMatch[1], 10) : null,
      compute_units: unitsMatch ? parseFloat(unitsMatch[1]) : null,
      raw_matches: {
        sessions: sessMatch ? sessMatch[0] : null,
        units: unitsMatch ? unitsMatch[0] : null,
      },
    };
  });

  await page.close();
  if (!PAYLOAD.anySlotLocked) {
    const tabs = await task.tabs();
    const otherColabTabs = tabs.filter(
      (t) => t.label !== "p1" && String(t.url || "").includes("colab.research.google.com")
    );
    if (otherColabTabs.length === 0) {
      await task.finish({ keep: [] });
    }
  }
  emitResult(parsed);
} catch (err) {
  try { await page.close(); } catch {}
  if (!PAYLOAD.anySlotLocked) {
    try {
      const tabs = await task.tabs();
      const otherColabTabs = tabs.filter(
        (t) => t.label !== "p1" && String(t.url || "").includes("colab.research.google.com")
      );
      if (otherColabTabs.length === 0) await task.finish({ keep: [] });
    } catch {}
  }
  throw err;
}
"""
    return _run_ego_rpc(
        js,
        {
            "spaceName": TASK_SPACE_NAME,
            "url": SCRATCHPAD_URL,
            "anySlotLocked": any_slot_locked,
        },
        lock_dir=lock_dir,
        rpc_timeout=90.0,
    )


def run_colab_job(
    slot: int,
    script_path: Path,
    gpu: str = "auto",
    uploads: Sequence[Path] = (),
    out_path: Optional[Path] = None,
    log_out_path: Optional[Path] = None,
    lock_dir: Path = DEFAULT_LOCK_DIR,
    lock_timeout: float = 0.0,
    job_timeout: float = 1800.0,
    poll_interval: float = 5.0,
    high_ram: bool = False,
    allow_fallback: bool = True,
    verbose: bool = True,
) -> ColabJobResult:
    """Acquire slot lock, run `script_path` on a Colab GPU runtime, extract JSON, and tear down."""
    script_path = Path(script_path).resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"Script not found: {script_path}")
    code = script_path.read_text(encoding="utf-8")

    upload_paths = [Path(p).resolve() for p in uploads]
    for up in upload_paths:
        if not up.is_file():
            raise FileNotFoundError(f"Upload file not found: {up}")

    gpu_norm = gpu.upper() if gpu.lower() != "auto" else "auto"
    if gpu_norm != "auto" and gpu_norm not in GPU_ARIA_LABELS:
        raise ValueError(f"Unsupported --gpu {gpu!r}; expected auto or one of {list(GPU_ARIA_LABELS)}")

    job_id = f"slot{slot}-{uuid.uuid4().hex[:10]}"
    t_job_start = time.monotonic()

    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_sigterm(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}; tearing down Colab runtime")

    signal.signal(signal.SIGTERM, _handle_sigterm)

    page_label: Optional[str] = None
    try:
        with SlotLock(
            slot=slot,
            lock_dir=lock_dir,
            timeout=lock_timeout,
            metadata={"job_id": job_id, "script": str(script_path), "gpu": gpu_norm},
        ):
            try:
                if verbose:
                    print(
                        f"[colab:slot-{slot}] Acquired lock; opening scratchpad tab (gpu={gpu_norm})...",
                        file=sys.stderr,
                        flush=True,
                    )
                page_label = _open_slot_notebook(slot=slot, job_id=job_id, lock_dir=lock_dir)

                # Step 1: Select & connect GPU runtime (with A100 -> L4 -> T4 fallback in auto mode)
                gpu_candidates = list(AUTO_GPU_ORDER) if gpu_norm == "auto" else [gpu_norm]
                actual_gpu = "unknown"
                vram_gb = 0.0
                connected_ok = False

                for idx, candidate in enumerate(gpu_candidates):
                    aria_label = GPU_ARIA_LABELS[candidate]
                    if verbose:
                        print(
                            f"[colab:slot-{slot}] Requesting accelerator: {aria_label}...",
                            file=sys.stderr,
                            flush=True,
                        )
                    probe_out = _execute_and_wait(
                        page_label=page_label,
                        job_id=job_id,
                        code=_probe_gpu_code(),
                        lock_dir=lock_dir,
                        timeout=240.0,
                        poll_interval=3.0,
                        gpu_aria_label=aria_label,
                        high_ram=high_ram,
                        disconnect_first=(idx > 0),
                        label=f"slot-{slot}-probe-{candidate}",
                        verbose=verbose,
                    )
                    probe = extract_json_block(probe_out["stdout"])
                    actual_gpu = str(probe.get("device", "unknown"))
                    vram_gb = float(probe.get("vram_gb", 0.0))

                    if candidate != "CPU" and not probe.get("cuda"):
                        if idx + 1 < len(gpu_candidates) and allow_fallback:
                            continue
                        raise ColabExecutionError(
                            f"Requested GPU {aria_label} but CUDA is unavailable (device={actual_gpu})."
                        )

                    if _gpu_matches_target(actual_gpu, candidate):
                        connected_ok = True
                        break

                    # Colab fell back (e.g. A100 unavailable -> gave L4 or T4).
                    # Only retry next preferred GPU if the actual fallback GPU is strictly slower!
                    has_better_next = (
                        gpu_norm == "auto"
                        and allow_fallback
                        and idx + 1 < len(gpu_candidates)
                        and _gpu_rank(actual_gpu) < GPU_RANK.get(gpu_candidates[idx + 1], 0)
                    )
                    if has_better_next:
                        if verbose:
                            print(
                                f"[colab:slot-{slot}] {candidate} fell back to {actual_gpu}; "
                                f"retrying next preferred GPU ({gpu_candidates[idx + 1]})...",
                                file=sys.stderr,
                                flush=True,
                            )
                        continue

                    connected_ok = True
                    break

                if not connected_ok:
                    raise ColabExecutionError("Failed to allocate any usable Colab GPU runtime.")

                if verbose:
                    print(
                        f"[colab:slot-{slot}] Connected GPU: {actual_gpu} ({vram_gb:.2f} GB VRAM)",
                        file=sys.stderr,
                        flush=True,
                    )

                # Step 2: Upload optional payload files (.npz, helper modules, etc.)
                uploaded_names: list[str] = []
                if upload_paths:
                    if verbose:
                        print(
                            f"[colab:slot-{slot}] Uploading {len(upload_paths)} file(s) to /content/...",
                            file=sys.stderr,
                            flush=True,
                        )
                    verified = _upload_files_to_session(
                        page_label=page_label,
                        job_id=job_id,
                        files=upload_paths,
                        lock_dir=lock_dir,
                    )
                    uploaded_names = [f["name"] for f in verified]
                    if verbose:
                        print(
                            f"[colab:slot-{slot}] Verified uploads: {verified}",
                            file=sys.stderr,
                            flush=True,
                        )

                # Step 3: Inject and execute user training script
                if verbose:
                    print(
                        f"[colab:slot-{slot}] Executing {script_path.name} ({len(code)} chars)...",
                        file=sys.stderr,
                        flush=True,
                    )
                cell_out = _execute_and_wait(
                    page_label=page_label,
                    job_id=job_id,
                    code=code,
                    lock_dir=lock_dir,
                    timeout=job_timeout,
                    poll_interval=poll_interval,
                    label=f"slot-{slot}-run",
                    verbose=verbose,
                )

                stdout = cell_out.get("stdout", "")
                stderr = cell_out.get("stderr", "")
                if log_out_path is not None:
                    lp = Path(log_out_path)
                    lp.parent.mkdir(parents=True, exist_ok=True)
                    lp.write_text(
                        f"=== STDOUT ===\n{stdout}\n=== STDERR ===\n{stderr}\n",
                        encoding="utf-8",
                    )

                parsed_json = extract_json_block(stdout)
                if out_path is not None:
                    op = Path(out_path)
                    op.parent.mkdir(parents=True, exist_ok=True)
                    tmp_out = op.with_suffix(op.suffix + ".tmp")
                    tmp_out.write_text(
                        json.dumps(parsed_json, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    tmp_out.replace(op)

                return ColabJobResult(
                    slot=slot,
                    job_id=job_id,
                    gpu_requested=gpu_norm,
                    gpu_actual=actual_gpu,
                    vram_gb=vram_gb,
                    elapsed_sec=round(time.monotonic() - t_job_start, 2),
                    data=parsed_json,
                    stdout=stdout,
                    stderr=stderr,
                    execution_status=str(cell_out.get("executionStatus") or "ok"),
                    uploaded_files=uploaded_names,
                )
            finally:
                if page_label is not None:
                    try:
                        if verbose:
                            print(
                                f"[colab:slot-{slot}] Disconnecting & deleting runtime on {page_label}...",
                                file=sys.stderr,
                                flush=True,
                            )
                        td = _teardown_slot_tab(
                            slot=slot,
                            page_label=page_label,
                            job_id=job_id,
                            lock_dir=lock_dir,
                        )
                        if verbose:
                            print(
                                f"[colab:slot-{slot}] Teardown complete: {json.dumps(td)}",
                                file=sys.stderr,
                                flush=True,
                            )
                    except Exception as td_exc:
                        print(
                            f"[colab:slot-{slot}] WARNING: teardown encountered error: {td_exc}",
                            file=sys.stderr,
                            flush=True,
                        )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a Python GPU job on Google Colab via ego-browser (max concurrency = 2)."
    )
    parser.add_argument(
        "--slot",
        type=int,
        choices=VALID_SLOTS,
        help="Colab concurrency slot (1 or 2). Enforced via fcntl lock.",
    )
    parser.add_argument(
        "--script",
        type=Path,
        help="Path to the Python script to execute on Colab.",
    )
    parser.add_argument(
        "--upload",
        action="append",
        default=[],
        type=Path,
        help="Optional local file(s) to upload to /content/ before execution (repeatable).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSON file for payload between ===COLAB_JSON_BEGIN=== and ===COLAB_JSON_END===.",
    )
    parser.add_argument(
        "--log-out",
        type=Path,
        default=None,
        help="Optional file to save full raw stdout/stderr from Colab.",
    )
    parser.add_argument(
        "--gpu",
        default="auto",
        choices=["A100", "L4", "T4", "H100", "CPU", "auto"],
        help="Target Colab GPU accelerator (default: auto = A100 -> L4 -> T4).",
    )
    parser.add_argument(
        "--high-ram",
        action="store_true",
        help="Enable High-RAM toggle if available.",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Disable automatic L4 fallback when A100 is unavailable.",
    )
    parser.add_argument(
        "--lock-dir",
        type=Path,
        default=DEFAULT_LOCK_DIR,
        help=f"Lock directory (default: {DEFAULT_LOCK_DIR}).",
    )
    parser.add_argument(
        "--lock-timeout",
        type=float,
        default=0.0,
        help="Seconds to wait for slot lock before failing (default: 0 = fail immediately).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=1800.0,
        help="Maximum job execution timeout in seconds (default: 1800).",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Status poll interval in seconds (default: 5).",
    )
    parser.add_argument(
        "--check-sessions",
        action="store_true",
        help="Inspect active Colab sessions & compute units, then exit.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress logs on stderr.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.check_sessions:
        info = check_active_sessions(lock_dir=args.lock_dir)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    if args.slot is None or args.script is None:
        parser.error("--slot and --script are required unless --check-sessions is set.")

    try:
        res = run_colab_job(
            slot=args.slot,
            script_path=args.script,
            gpu=args.gpu,
            uploads=args.upload,
            out_path=args.out,
            log_out_path=args.log_out,
            lock_dir=args.lock_dir,
            lock_timeout=args.lock_timeout,
            job_timeout=args.timeout,
            poll_interval=args.poll_interval,
            high_ram=args.high_ram,
            allow_fallback=not args.no_fallback,
            verbose=not args.quiet,
        )
    except SlotBusyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except ColabRunnerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    summary = {
        "slot": res.slot,
        "gpu_requested": res.gpu_requested,
        "gpu_actual": res.gpu_actual,
        "vram_gb": res.vram_gb,
        "elapsed_sec": res.elapsed_sec,
        "uploaded_files": res.uploaded_files,
        "out_path": str(args.out) if args.out else None,
        "data": res.data,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
