"""CutPulse AI 免費通道與保活監控管理器（專為 Google Colab 免費 T4 GPU + iPhone 設計）。

解決實測發現的兩大問題：
1. `trycloudflare.com` 近期權威 DNS (`1.1.1.1` / `8.8.8.8`) 常回傳 `NXDOMAIN`，
   且舊版腳本未做 DNS 與 HTTPS 端到端驗證就直接印出壞網址。
2. 舊版單純阻塞在 `server_proc.wait()` 且無通道保活與自動重連，亦未提供 Google Colab 官方內建 Proxy 選項。

本模組改採「免綁卡、免註冊、先驗證再顯示」的多通道容錯設計：
- 主通道：`Pinggy`（OpenSSH over TCP 443，不限速、2 秒完成 DNS 解析，免費 60 分鐘到期自動續連）
- 備援通道：`localhost.run`（純 OpenSSH，無首次確認頁，但免費版大檔傳輸會限速）
- 選配通道：`cloudflared`（強制 `--protocol http2 --edge-ip-version 4`，同樣須通過 DNS + HTTPS 200 才放行）
- 官方免外部代理選項：搭配 Google Colab 內建 `output.serve_kernel_port_as_window(port)`（同瀏覽器零外部通道）
"""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

PID_DIR = Path("/tmp/cutpulse_runtime")
SERVER_LOG_PATH = PID_DIR / "server.log"
TUNNEL_LOG_PATH = PID_DIR / "tunnel.log"
SERVER_PID_PATH = PID_DIR / "server.pid"
TUNNEL_PID_PATH = PID_DIR / "tunnel.pid"

IPHONE_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1"
)


@dataclass
class TunnelSession:
    provider: str
    public_url: str
    proc: subprocess.Popen
    dns_ips: list[str] = field(default_factory=list)
    doh_summary: str = ""
    health_status: int = 0
    frontend_status: int = 0
    has_interstitial: bool = False
    started_at: float = field(default_factory=time.time)
    logs: list[str] = field(default_factory=list)


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _stop_pid_file(pid_path: Path) -> None:
    if not pid_path.is_file():
        return
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        if pid > 1:
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            except Exception:
                os.kill(pid, signal.SIGTERM)
            time.sleep(0.6)
    except Exception:
        pass
    pid_path.unlink(missing_ok=True)


def stop_existing_services() -> None:
    """清除前一次殘留的後端與通道行程，避免重複啟動造成多組網址或埠號衝突。"""
    _stop_pid_file(TUNNEL_PID_PATH)
    _stop_pid_file(SERVER_PID_PATH)


def check_local_health(port: int, timeout: float = 3.0) -> tuple[bool, dict]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", "ignore"))
            return resp.status == 200 and bool(body.get("ok")), body
    except Exception as exc:
        return False, {"error": str(exc)}


def start_backend(
    project_dir: Path,
    port: int = 8000,
    data_dir: str = "/content/cutpulse_data",
    gemini_api_key: str = "",
    python_bin: str | None = None,
    wait_timeout: int = 60,
) -> subprocess.Popen:
    """啟動 CutPulse AI 後端並等到 /api/health 回傳 HTTP 200。"""
    PID_DIR.mkdir(parents=True, exist_ok=True)
    _stop_pid_file(SERVER_PID_PATH)

    env = os.environ.copy()
    env["CUTPULSE_PORT"] = str(port)
    env["CUTPULSE_DATA_DIR"] = data_dir
    if gemini_api_key.strip():
        env["GEMINI_API_KEY"] = gemini_api_key.strip()

    py = python_bin or sys.executable or "python3"
    with SERVER_LOG_PATH.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            [py, str(project_dir / "backend" / "run_server.py")],
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    SERVER_PID_PATH.write_text(str(proc.pid), encoding="utf-8")

    deadline = time.time() + wait_timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        ok, _ = check_local_health(port, timeout=2.0)
        if ok:
            return proc
        time.sleep(0.8)

    tail = ""
    if SERVER_LOG_PATH.is_file():
        tail = SERVER_LOG_PATH.read_text(encoding="utf-8", errors="ignore")[-2000:]
    raise RuntimeError(f"後端未能在 {wait_timeout} 秒內通過健康檢查。\n最近日誌：\n{tail}")


def check_public_doh(hostname: str) -> tuple[bool, str]:
    """透過 1.1.1.1 與 8.8.8.8 DoH 查詢公開權威 DNS（提前抓出 trycloudflare 類型的 NXDOMAIN）。"""
    parts: list[str] = []
    any_ok = False
    for label, url in [
        ("1.1.1.1", f"https://cloudflare-dns.com/dns-query?name={hostname}&type=A"),
        ("8.8.8.8", f"https://dns.google/resolve?name={hostname}&type=A"),
    ]:
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/dns-json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8", "ignore"))
                status = data.get("Status")
                answers = [a.get("data") for a in (data.get("Answer") or []) if a.get("type") in (1, 5, 28)]
                if status == 0 and answers:
                    any_ok = True
                    parts.append(f"{label}=OK({answers[0]})")
                else:
                    parts.append(f"{label}=Status{status}")
        except Exception as exc:
            parts.append(f"{label}=ERR({type(exc).__name__})")
    return any_ok, ", ".join(parts)


def verify_public_url(url: str, timeout_sec: int = 35) -> tuple[bool, dict]:
    """三階段真實端到端驗證：本地＋公開 DoH DNS 解析 → HTTPS /api/health 200 → HTTPS / 200。"""
    host = urllib.parse.urlparse(url).hostname or ""
    if not host:
        return False, {"error": "無效網址"}

    deadline = time.time() + timeout_sec
    last_info: dict = {"url": url, "dns_ips": [], "doh": "", "health_status": 0, "frontend_status": 0}

    while time.time() < deadline:
        # 1. 本地 DNS 解析
        try:
            ips = sorted({row[4][0] for row in socket.getaddrinfo(host, 443)})
        except Exception:
            ips = []
        last_info["dns_ips"] = ips

        doh_ok, doh_summary = check_public_doh(host)
        last_info["doh"] = doh_summary

        if not ips and not doh_ok:
            time.sleep(2.0)
            continue

        # 2. HTTPS /api/health 真實請求驗證
        try:
            req_h = urllib.request.Request(
                f"{url}/api/health",
                headers={"User-Agent": "CutPulseHealthCheck/1.0", "X-Pinggy-No-Screen": "1"},
            )
            with urllib.request.urlopen(req_h, timeout=10) as resp:
                h_body = json.loads(resp.read().decode("utf-8", "ignore"))
                last_info["health_status"] = resp.status
                if resp.status != 200 or not h_body.get("ok"):
                    time.sleep(2.0)
                    continue
        except Exception as exc:
            last_info["health_error"] = str(exc)
            time.sleep(2.0)
            continue

        # 3. HTTPS / 前端首頁驗證（模擬 iPhone Safari UA）
        try:
            req_root = urllib.request.Request(f"{url}/", headers={"User-Agent": IPHONE_UA})
            with urllib.request.urlopen(req_root, timeout=10) as resp_r:
                html = resp_r.read().decode("utf-8", "ignore")
                last_info["frontend_status"] = resp_r.status
                has_app = ("CutPulse" in html) or ("精剪" in html)
                has_interstitial = (not has_app) and ("pinggy" in html.lower() or "continue" in html.lower())
                last_info["has_app_html"] = has_app
                last_info["has_interstitial"] = has_interstitial
                if resp_r.status == 200 and (has_app or has_interstitial):
                    return True, last_info
        except Exception as exc:
            last_info["frontend_error"] = str(exc)
            time.sleep(2.0)
            continue

        time.sleep(2.0)

    return False, last_info


def _provider_spec(provider: str, port: int, cloudflared_bin: str = "cloudflared") -> tuple[list[str], str, str | None]:
    ssh_common = [
        "ssh",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "TCPKeepAlive=yes",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ConnectTimeout=15",
        "-T",
    ]
    if provider == "localhost_run":
        cmd = ssh_common + ["-R", f"80:127.0.0.1:{port}", "nokey@localhost.run"]
        regex = r"https://[a-zA-Z0-9.-]+\.lhr\.life"
        return cmd, regex, None
    if provider == "pinggy":
        cmd = ssh_common + ["-p", "443", f"-R0:127.0.0.1:{port}", "a.pinggy.io"]
        regex = r"https://[a-zA-Z0-9.-]+\.(?:free\.pinggy\.net|pinggy-free\.link|a\.free\.pinggy\.link|pinggy\.link)"
        return cmd, regex, None
    if provider == "cloudflared":
        cmd = [
            cloudflared_bin,
            "tunnel",
            "--url",
            f"http://127.0.0.1:{port}",
            "--protocol",
            "http2",
            "--edge-ip-version",
            "4",
            "--no-autoupdate",
        ]
        regex = r"https://[a-zA-Z0-9-]+\.trycloudflare\.com"
        return cmd, regex, "Registered tunnel connection"
    raise ValueError(f"不支援的通道供應商：{provider}")


def _launch_single_provider(
    provider: str,
    port: int,
    cloudflared_bin: str = "cloudflared",
    url_wait_sec: int = 22,
    verify_sec: int = 30,
) -> TunnelSession | None:
    cmd, regex, ready_marker = _provider_spec(provider, port, cloudflared_bin=cloudflared_bin)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    _stop_pid_file(TUNNEL_PID_PATH)

    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
    except FileNotFoundError:
        print(f"[{_ts()}] ⚠️ 找不到執行檔：{cmd[0]}，跳過 {provider}")
        return None

    TUNNEL_PID_PATH.write_text(str(proc.pid), encoding="utf-8")

    url_ev = threading.Event()
    ready_ev = threading.Event()
    if ready_marker is None:
        ready_ev.set()

    urls: list[str] = []
    logs: list[str] = []

    def _reader() -> None:
        with TUNNEL_LOG_PATH.open("w", encoding="utf-8") as lf:
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                clean = line.rstrip()
                if len(logs) < 80:
                    logs.append(clean)
                if ready_marker and ready_marker in line:
                    ready_ev.set()
                for m in re.finditer(regex, line):
                    u = m.group(0).rstrip("/.,)")
                    if "api.trycloudflare.com" in u:
                        continue
                    if u not in urls:
                        urls.append(u)
                        url_ev.set()

    threading.Thread(target=_reader, daemon=True).start()

    if not url_ev.wait(timeout=url_wait_sec) or not urls:
        print(f"[{_ts()}] ⚠️ {provider} 在 {url_wait_sec} 秒內未取得公開網址，切換下一個備援...")
        _stop_pid_file(TUNNEL_PID_PATH)
        return None

    if not ready_ev.wait(timeout=15):
        print(f"[{_ts()}] ⚠️ {provider} 未完成通道註冊 ({ready_marker})，切換下一個備援...")
        _stop_pid_file(TUNNEL_PID_PATH)
        return None

    # 逐一驗證候選網址（必須真正過 DNS + HTTPS /api/health 200 才採用！）
    for candidate in list(urls):
        print(f"[{_ts()}] 🔎 正在驗證 {provider} 通道：{candidate} ...")
        ok, info = verify_public_url(candidate, timeout_sec=verify_sec)
        if ok:
            print(
                f"[{_ts()}] ✅ {provider} 驗證通過！DNS={info['dns_ips'][:2]} | "
                f"DoH=[{info['doh']}] | /api/health={info['health_status']} | /={info['frontend_status']}"
            )
            return TunnelSession(
                provider=provider,
                public_url=candidate,
                proc=proc,
                dns_ips=info.get("dns_ips", []),
                doh_summary=info.get("doh", ""),
                health_status=info.get("health_status", 200),
                frontend_status=info.get("frontend_status", 200),
                has_interstitial=bool(info.get("has_interstitial")),
                logs=logs,
            )
        print(
            f"[{_ts()}] ❌ {provider} 網址未通過連線驗證（DoH=[{info.get('doh')}], "
            f"health={info.get('health_status')}, err={info.get('health_error') or info.get('frontend_error') or 'DNS不可達'}）"
        )

    _stop_pid_file(TUNNEL_PID_PATH)
    return None


def start_verified_tunnel(
    port: int = 8000,
    provider: str = "auto",
    cloudflared_bin: str = "cloudflared",
) -> TunnelSession:
    """依序嘗試免費免綁卡通道並執行 DNS＋HTTPS 端到端實測，保證只回傳真正打得開的網址。"""
    if provider == "auto":
        # 實測 Pinggy (TCP 443) 傳輸不限速 (265KB JS 210ms / Range 206 132ms)，優先使用；
        # localhost.run 免費版無確認頁但大檔會限速，列為第二備援。
        order = ["pinggy", "localhost_run"]
    else:
        order = [provider]

    for prov in order:
        for attempt in range(1, 3):
            print(f"[{_ts()}] 🚀 啟動免費通道：{prov}（第 {attempt} 次嘗試）...")
            sess = _launch_single_provider(prov, port=port, cloudflared_bin=cloudflared_bin)
            if sess is not None:
                return sess
            time.sleep(1.5)

    raise RuntimeError(
        "所有免費公開通道均未能通過 DNS＋HTTPS 驗證。"
        "若你正在 iPhone 上直接看 Colab，請改點上方「Colab 官方內建視窗」直接開啟（不需外部通道）。"
    )


def probe_tunnel_alive(session: TunnelSession) -> tuple[bool, int, str]:
    """輕量檢查公開通道是否仍存活且能連通後端 /api/health。"""
    if session.proc.poll() is not None:
        return False, 0, f"tunnel process exited ({session.proc.returncode})"
    try:
        req = urllib.request.Request(
            f"{session.public_url}/api/health",
            headers={"User-Agent": "CutPulseWatchdog/1.0", "X-Pinggy-No-Screen": "1"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8", "ignore"))
            return resp.status == 200 and bool(body.get("ok")), resp.status, "ok"
    except Exception as exc:
        return False, 0, str(exc)


def run_keepalive_watchdog(
    project_dir: Path,
    port: int,
    session: TunnelSession,
    data_dir: str = "/content/cutpulse_data",
    gemini_api_key: str = "",
    provider_mode: str = "auto",
    interval_sec: int = 25,
    max_seconds: int | None = None,
    on_reconnect=None,
) -> dict:
    """持續保活監控迴圈：定時檢查本地後端＋公開通道，斷線自動重連並回報存活統計。"""
    start_ts = time.time()
    checks = 0
    ok_checks = 0
    reconnects = 0
    consecutive_fails = 0
    current = session

    try:
        while True:
            if max_seconds is not None and (time.time() - start_ts) >= max_seconds:
                break
            time.sleep(interval_sec)
            checks += 1
            elapsed = int(time.time() - start_ts)
            mins, secs = divmod(elapsed, 60)

            local_ok, _ = check_local_health(port, timeout=3.0)
            if not local_ok:
                print(f"[{_ts()}] ⚠️ 本地後端無回應，正在自動重啟...", flush=True)
                start_backend(project_dir, port=port, data_dir=data_dir, gemini_api_key=gemini_api_key)
                local_ok, _ = check_local_health(port, timeout=3.0)

            pub_ok, status_code, detail = probe_tunnel_alive(current)
            if local_ok and pub_ok:
                ok_checks += 1
                consecutive_fails = 0
                print(
                    f"[{_ts()}] 💓 存活 {mins}m{secs:02d}s | 本地 HTTP 200 | "
                    f"公開通道 ({current.provider}) HTTP {status_code} | {current.public_url}",
                    flush=True,
                )
            else:
                consecutive_fails += 1
                print(
                    f"[{_ts()}] ⚠️ 第 {consecutive_fails} 次公開探測異常 ({detail})，檢查中...",
                    flush=True,
                )
                if consecutive_fails >= 2:
                    print(f"[{_ts()}] 🔄 自動重建免費公開通道...", flush=True)
                    current = start_verified_tunnel(port=port, provider=provider_mode)
                    reconnects += 1
                    consecutive_fails = 0
                    if on_reconnect:
                        on_reconnect(current)
    except KeyboardInterrupt:
        print(f"\n[{_ts()}] 🛑 已停止保活監控（後端與通道可依需要於下格重啟或停止）。", flush=True)

    return {
        "elapsed_sec": round(time.time() - start_ts, 1),
        "checks": checks,
        "ok_checks": ok_checks,
        "reconnects": reconnects,
        "final_provider": current.provider,
        "final_url": current.public_url,
    }
